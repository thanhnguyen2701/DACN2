"""Independent geometry and albedo encoders with a shared identity embedding."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .losses import arcface_logits, validate_arcface_parameters

ARCHITECTURE_VERSION = "dual_branch_feature_fusion_v1"


class GlobalMeanPool2d(nn.Module):
    """Use the explicit spatial-mean path for parameter-free 1x1 pooling.

    AdaptiveAvgPool2d(1) also dispatches to a mean fast path in PyTorch; spelling
    out the reduction avoids depending on that dispatch under strict determinism.
    """
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.mean(dim=(-2, -1), keepdim=True)


FR_MODELS = frozenset({"fr_w600k_r50"})


class FRBranch(nn.Module):
    """Pretrained InsightFace ArcFace ResNet-50 (w600k_r50 ONNX rebuilt in torch) as one branch.

    Inputs follow preprocess_variant arcface112_v1: unit normals in [-1, 1] (fed as they are, as in
    notebook 14) or gray albedo / p99 in [0, 1] (mapped to the FR range [-1, 1]). Returns the raw
    512-d FR embedding (before L2 normalization); BatchNorm keeps the pretrained running statistics.
    """
    def __init__(self, onnx_path: str, branch: str):
        super().__init__()
        from .fr_finetune import OnnxFaceNet
        self.branch = branch
        self.net = OnnxFaceNet(onnx_path, update_bn_stats=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.branch == "albedo":
            inputs = 2.0 * inputs.clamp(0.0, 1.0) - 1.0
        return self.net(inputs)


def _make_backbone(name: str, pretrained: bool, branch: str = "", fr_onnx_path: str | None = None) -> tuple[nn.Module, int]:
    if name in FR_MODELS:
        # The ONNX file holds both the graph and the pretrained weights; a checkpoint overwrites them.
        if not fr_onnx_path:
            raise ValueError(f"{name} needs fr_onnx_path (w600k_r50.onnx)")
        return FRBranch(str(fr_onnx_path), branch), 512
    if name == "tiny_conv":
        if pretrained:
            raise ValueError("tiny_conv has no pretrained weights; set pretrained=false")
        # Only for CPU pipeline checks, not an accuracy baseline.
        return nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            GlobalMeanPool2d(), nn.Flatten(1)), 64
    from torchvision import models
    if name in {"convnext_tiny", "convnext_small"}:
        weights = (models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if name == "convnext_tiny"
                   else models.ConvNeXt_Small_Weights.IMAGENET1K_V1)
        base = getattr(models, name)(weights=weights if pretrained else None)
        return nn.Sequential(base.features, GlobalMeanPool2d(), base.classifier[0], nn.Flatten(1)), 768
    if name == "swin_t":
        base = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        return nn.Sequential(base.features, base.norm, base.permute, GlobalMeanPool2d(), nn.Flatten(1)), 768
    raise ValueError(f"Unsupported model: {name}")


class GradientReversal(torch.autograd.Function):
    """Identity forward; the backward pass multiplies the gradient by -coefficient."""

    @staticmethod
    def forward(ctx, inputs, coefficient: float):
        ctx.coefficient = float(coefficient)
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.coefficient * grad, None


class AttributeAdversary(nn.Module):
    """Session-attribute heads behind gradient reversal (domain-adversarial training).

    Each head learns to read its attribute from the embedding, while the reversed gradient trains the encoder to
    remove that information. Only the training objective uses it; embed() and every evaluation ignore it.
    """

    def __init__(self, embedding_dim: int, attributes, hidden: int):
        super().__init__()
        self.attributes = list(attributes)
        self.heads = nn.ModuleDict({attribute: nn.Sequential(nn.Linear(embedding_dim, hidden), nn.ReLU(),
                                                             nn.Linear(hidden, 2))
                                    for attribute in self.attributes})

    def forward(self, embeddings: torch.Tensor, coefficient: float) -> dict[str, torch.Tensor]:
        reversed_embeddings = GradientReversal.apply(embeddings.float(), coefficient)
        return {attribute: head(reversed_embeddings) for attribute, head in self.heads.items()}


ATTRIBUTE_HEAD_MODES = ("shared", "disentangle")
ADVERSARY_LOSSES = ("reverse", "confusion")


class DeterministicAdaptivePool2d(nn.Module):
    """AdaptiveAvgPool2d / AdaptiveMaxPool2d with PyTorch's bin edges (floor(i*H/s), ceil((i+1)*H/s)), built from
    a mean / amax per bin.

    adaptive_{avg,max}_pool2d_backward_cuda have no deterministic kernel, so they raise under
    torch.use_deterministic_algorithms(True). mean and amax have elementwise backwards (amax ties share the gradient
    equally, where the CUDA kernel picks one element); the forward values match the built-in pools.
    """

    def __init__(self, mode: str, size: int):
        super().__init__()
        if mode not in ("avg", "max"):
            raise ValueError("pool mode must be 'avg' or 'max'")
        self.mode, self.size = mode, int(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s, (h, w) = self.size, x.shape[-2:]
        rows = [(i * h // s, -(-(i + 1) * h // s)) for i in range(s)]
        cols = [(j * w // s, -(-(j + 1) * w // s)) for j in range(s)]
        reduce = torch.amax if self.mode == "max" else torch.mean
        return torch.stack([torch.stack([reduce(x[..., r0:r1, c0:c1], dim=(-2, -1)) for c0, c1 in cols], dim=-1)
                            for r0, r1 in rows], dim=-2)


class SpatialPyramidPool(nn.Module):
    """Concatenated adaptive pools (1, 2, 3) as an N x (C * 14) x 1 x 1 descriptor (reference thesis, eq. 3.3)."""

    def __init__(self, mode: str, sizes=(1, 2, 3)):
        super().__init__()
        self.pools = nn.ModuleList([DeterministicAdaptivePool2d(mode, size) for size in sizes])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([p(x).flatten(1) for p in self.pools], dim=1)
        return pooled[:, :, None, None]


class AttributeAttention(nn.Module):
    """Attribute feature extractor: channel + spatial attention (CBAM, Woo et al. 2018) on spatial-pyramid pooled
    descriptors (SPP, He et al. 2015).

    Channel attention from avg+max spatial-pyramid descriptors and spatial attention from channel max/mean (7x7
    conv); F_attr = 0.5 (F * M_channel + F * M_spatial). Returns (F - F_attr, F_attr): the remainder goes on to the
    identity path, F_attr feeds the attribute classifier.
    """

    def __init__(self, channels: int, reduction: int = 16, sizes=(1, 2, 3)):
        super().__init__()
        self.avg_spp, self.max_spp = SpatialPyramidPool("avg", sizes), SpatialPyramidPool("max", sizes)
        width = channels * sum(s * s for s in sizes)
        self.channel = nn.Sequential(nn.Conv2d(width, width // reduction, 1, bias=False), nn.ReLU(inplace=True),
                                     nn.Conv2d(width // reduction, channels, 1, bias=False), nn.BatchNorm2d(channels),
                                     nn.Sigmoid())
        self.spatial = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        channel = self.channel(self.avg_spp(x) + self.max_spp(x))
        spatial = self.spatial(torch.cat([x.amax(dim=1, keepdim=True), x.mean(dim=1, keepdim=True)], dim=1))
        attribute = 0.5 * (x * channel + x * spatial)
        return x - attribute, attribute


class AttributeHeads(nn.Module):
    """Auxiliary attribute classification (multi-task learning; positive heads, no gradient reversal).

    shared: hard parameter sharing. Each attribute has an MLP on the concatenated pooled backbone features; the
        identity projection is unchanged, so the tasks share only the backbones.
    disentangle: the reference thesis' cascaded removal. On each branch's feature map, one AttributeAttention per
        attribute (in order) splits off that attribute's feature; the identity path keeps the remainder. Each
        attribute is classified from its pooled, batch-normalized features of all branches (concatenated).
    adversarial (disentangle only): the reference thesis' domain-adversarial heads. After attribute k is split off,
        the remainder passes a gradient reversal layer (fixed coefficient, 1.0 as in the reference code) into a head
        that predicts attribute k; the reversed gradient pushes attribute k out of what goes on to identity. After the
        last attribute the remainder is the identity feature map itself. Logits under "<attribute>:adversary".
        adversary_loss "confusion" (bounded variant, after notebook 38 collapsed with "reverse"): only the
        `adversary_attributes` get an adversary; each adversary head is trained by cross-entropy on the DETACHED,
        parameter-free-normalized pooled remainder ("<a>:adversary", the head learns, the features do not), and the
        same head with DETACHED weights scores the live remainder ("<a>:confusion"); the training loop pushes those
        predictions towards uniform (loss >= ln 2, cannot blow up), so only the features learn from it. No GRL, no
        uncertainty task for adversaries (their weight is a schedule in the training loop).
    """

    def __init__(self, mode: str, attributes, branch_widths: dict, hidden: int, uncertainty: bool = False,
                 adversarial: bool = False, grl_coefficient: float = 1.0, adversary_attributes=None,
                 adversary_loss: str = "reverse"):
        super().__init__()
        if mode not in ATTRIBUTE_HEAD_MODES:
            raise ValueError(f"attribute head mode must be one of {ATTRIBUTE_HEAD_MODES}")
        self.mode, self.attributes, self.branches = mode, list(attributes), list(branch_widths)
        total = sum(branch_widths.values())
        if mode == "shared":
            self.heads = nn.ModuleDict({a: nn.Sequential(nn.Linear(total, hidden), nn.ReLU(), nn.Linear(hidden, 2))
                                        for a in self.attributes})
        else:
            self.attention = nn.ModuleDict({b: nn.ModuleList([AttributeAttention(w) for _ in self.attributes])
                                            for b, w in branch_widths.items()})
            self.attribute_norm = nn.ModuleDict({b: nn.ModuleList([nn.BatchNorm2d(w) for _ in self.attributes])
                                                 for b, w in branch_widths.items()})
            self.heads = nn.ModuleDict({a: nn.Linear(total, 2) for a in self.attributes})
        if adversarial and mode != "disentangle":
            raise ValueError("adversarial attribute heads need mode 'disentangle'")
        if adversary_loss not in ADVERSARY_LOSSES:
            raise ValueError(f"adversary_loss must be one of {ADVERSARY_LOSSES}")
        if not adversarial and adversary_attributes:
            raise ValueError("adversary_attributes need adversarial=True")
        self.adversarial, self.grl_coefficient = bool(adversarial), float(grl_coefficient)
        self.adversary_loss = adversary_loss
        self.adversary_attributes = (list(self.attributes) if adversary_attributes is None else list(adversary_attributes)
                                     ) if self.adversarial else []
        if self.adversarial and (not self.adversary_attributes or len(set(self.adversary_attributes)) != len(
                self.adversary_attributes) or not set(self.adversary_attributes) <= set(self.attributes)):
            raise ValueError("adversary_attributes must be distinct attributes of this head")
        reverse = self.adversarial and adversary_loss == "reverse"
        # Homoscedastic uncertainty (Kendall et al. 2018; reference thesis eq. 3.13): s_k = log sigma_k^2 per task.
        # With reversed adversary heads there is one task per attribute head and per adversary head (positive first).
        tasks = len(self.attributes) + (len(self.adversary_attributes) if reverse else 0)
        self.log_vars = nn.Parameter(torch.zeros(tasks)) if uncertainty else None
        if self.adversarial:  # created last: every other module keeps the initialization of the non-adversarial run
            if reverse:
                self.adversary_norm = nn.ModuleDict({b: nn.ModuleList([nn.BatchNorm2d(w) for _ in self.adversary_attributes])
                                                     for b, w in branch_widths.items()})
            self.adversary_heads = nn.ModuleDict({a: nn.Linear(total, 2) for a in self.adversary_attributes})

    @property
    def task_names(self) -> list[str]:
        """Task order of weighted_loss / log_vars: attribute heads, then adversary heads."""
        reverse = self.adversarial and self.adversary_loss == "reverse"
        return self.attributes + ([f"{a}:adversary" for a in self.adversary_attributes] if reverse else [])

    @property
    def report_names(self) -> list[str]:
        """Heads to evaluate: attribute heads, then every adversary head (either adversary loss)."""
        return self.attributes + [f"{a}:adversary" for a in self.adversary_attributes]

    def weighted_loss(self, losses: torch.Tensor) -> torch.Tensor:
        """sum_k 0.5 exp(-s_k) L_k + 0.5 s_k with learned s_k, or the plain mean of the task losses."""
        if self.log_vars is None:
            return losses.mean()
        return (0.5 * torch.exp(-self.log_vars) * losses + 0.5 * self.log_vars).sum()

    def disentangle(self, branch: str, feature_map: torch.Tensor
                    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """(identity remainder, pooled attribute features, pooled reversed remainders; empty without adversary)."""
        pooled, remainders = [], []
        for k, (attention, norm) in enumerate(zip(self.attention[branch], self.attribute_norm[branch])):
            feature_map, attribute = attention(feature_map)
            pooled.append(norm(attribute).mean(dim=(-2, -1)))
            if self.adversarial and self.attributes[k] in self.adversary_attributes:
                if self.adversary_loss == "reverse":
                    j = self.adversary_attributes.index(self.attributes[k])
                    reversed_map = GradientReversal.apply(feature_map, self.grl_coefficient)
                    remainders.append(self.adversary_norm[branch][j](reversed_map).mean(dim=(-2, -1)))
                else:  # confusion: live pooled remainder; detaching happens in classify
                    remainders.append(feature_map.float().mean(dim=(-2, -1)))
        return feature_map, pooled, remainders

    def classify(self, features: torch.Tensor | list[torch.Tensor],
                 remainders: list[list[torch.Tensor]] | None = None) -> dict[str, torch.Tensor]:
        if self.mode == "shared":
            return {a: head(features.float()) for a, head in self.heads.items()}
        # features: one [N x C_b] list per branch, attribute-major after zip.
        logits = {a: head(torch.cat([branch[i] for branch in features], dim=1).float())
                  for i, (a, head) in enumerate(self.heads.items())}
        if self.adversarial and self.adversary_loss == "reverse":
            logits.update({f"{a}:adversary": head(torch.cat([branch[i] for branch in remainders], dim=1).float())
                           for i, (a, head) in enumerate(self.adversary_heads.items())})
        elif self.adversarial:
            for i, (a, head) in enumerate(self.adversary_heads.items()):
                x = torch.cat([branch[i] for branch in remainders], dim=1).float()
                x = F.layer_norm(x, x.shape[-1:])
                logits[f"{a}:adversary"] = head(x.detach())  # trains the head only
                logits[f"{a}:confusion"] = F.linear(x, head.weight.detach(), head.bias.detach())  # trains the features only
        return logits


def _adversary_arguments(adversarial) -> dict:
    """AttributeHeads keywords for the attribute_heads.adversarial config value: false, true (reverse, every
    attribute) or {"attributes", "loss": "confusion", "weight"}."""
    if isinstance(adversarial, dict):
        return {"adversarial": True, "adversary_attributes": adversarial["attributes"], "adversary_loss": adversarial["loss"]}
    return {"adversarial": bool(adversarial)}


def _split_at_pool(backbone: nn.Module) -> tuple[nn.Sequential, nn.Sequential]:
    """(feature-map stem, pooling tail) of a Sequential backbone that pools with GlobalMeanPool2d."""
    if not isinstance(backbone, nn.Sequential):
        raise ValueError("attribute disentangling needs a Sequential ConvNeXt/Swin/tiny_conv backbone")
    index = next((i for i, m in enumerate(backbone) if isinstance(m, GlobalMeanPool2d)), None)
    if index is None:
        raise ValueError("backbone has no GlobalMeanPool2d")
    return backbone[:index], backbone[index:]


class FaceEncoder(nn.Module):
    def __init__(self, model: str, modality: str, embedding_dim: int,
                 num_classes: int, pretrained: bool, loss_type: str = "cross_entropy",
                 arcface_scale: float = 64.0, arcface_margin: float = 0.5, fr_onnx_path: str | None = None,
                 attribute_adversary: dict | None = None, attribute_heads: dict | None = None):
        super().__init__()
        if modality not in {"normal", "albedo", "normal_albedo"}:
            raise ValueError(f"Unsupported modality: {modality}")
        if embedding_dim < 2 or num_classes < 2:
            raise ValueError("embedding_dim and num_classes must be at least 2")
        if loss_type not in {"cross_entropy", "arcface", "triplet", "supcon", "arcface_triplet", "arcface_supcon", "contrastive"}:
            raise ValueError(f"Unsupported loss_type: {loss_type}")
        self.model_name, self.modality = model, modality
        self.embedding_dim, self.num_classes = embedding_dim, num_classes
        self.loss_type = loss_type
        self.arcface_scale, self.arcface_margin = validate_arcface_parameters(arcface_scale, arcface_margin)
        branches = ["normal", "albedo"] if modality == "normal_albedo" else [modality]
        self.backbones = nn.ModuleDict()
        feature_dim, widths = 0, {}
        for branch in branches:
            backbone, width = _make_backbone(model, pretrained, branch, fr_onnx_path)
            self.backbones[branch] = backbone
            feature_dim += width
            widths[branch] = width
        self.projection = nn.Sequential(nn.Linear(feature_dim, embedding_dim),
                                        nn.LayerNorm(embedding_dim))
        # Classes are defined solely by the training identities.
        self.classifier = nn.Linear(embedding_dim, num_classes, bias=loss_type == "cross_entropy")
        if loss_type in {"triplet", "supcon", "contrastive"}:
            # Consume the same initialization draws as the ArcFace control, then
            # remove the unused head. Embeddings and training RNG start matched.
            self.classifier = nn.Identity()
        # Created last so every other module keeps the initialization of the run without an adversary.
        self.attribute_adversary = (AttributeAdversary(embedding_dim, attribute_adversary["attributes"],
                                                       attribute_adversary["hidden"])
                                    if attribute_adversary else None)
        # Also created after every other module: a multi-task run starts with the same backbone/projection weights.
        self.attribute_heads = (AttributeHeads(attribute_heads["mode"], attribute_heads["attributes"], widths,
                                               attribute_heads["hidden"], attribute_heads["balancing"] == "uncertainty",
                                               **_adversary_arguments(attribute_heads.get("adversarial", False)))
                                if attribute_heads else None)
        if self.attribute_heads is not None and self.attribute_heads.mode == "disentangle" and model in FR_MODELS:
            raise ValueError("attribute disentangling needs a ConvNeXt/Swin/tiny_conv backbone")

    def _branch_inputs(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        expected = 6 if self.modality == "normal_albedo" else 3
        if inputs.ndim != 4 or inputs.shape[1] != expected:
            raise ValueError(f"Expected N x {expected} x H x W input")
        if self.modality == "normal_albedo":
            return {"normal": inputs[:, :3], "albedo": inputs[:, 3:]}
        return {self.modality: inputs}

    def _unit(self, projected: torch.Tensor) -> torch.Tensor:
        if self.loss_type != "cross_entropy":
            with torch.amp.autocast(device_type=projected.device.type, enabled=False):
                return F.normalize(projected.float(), p=2, dim=1, eps=1e-8)
        return F.normalize(projected, p=2, dim=1, eps=1e-8)

    def embed_with_attributes(self, inputs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Identity embedding and, with attribute heads, the attribute logits of the same forward pass."""
        heads = self.attribute_heads
        if heads is not None and heads.mode == "disentangle":
            identity, attribute_features, reversed_remainders = [], [], []
            for branch, x in self._branch_inputs(inputs).items():
                stem, tail = _split_at_pool(self.backbones[branch])
                remainder, pooled, remainders = heads.disentangle(branch, stem(x))
                identity.append(tail(remainder))
                attribute_features.append(pooled)
                reversed_remainders.append(remainders)
            features = torch.cat(identity, dim=1)
            return self._unit(self.projection(features)), heads.classify(attribute_features, reversed_remainders)
        features = torch.cat([self.backbones[b](x) for b, x in self._branch_inputs(inputs).items()], dim=1)
        logits = heads.classify(features) if heads is not None else None
        return self._unit(self.projection(features)), logits

    def embed(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.embed_with_attributes(inputs)[0]

    def predict_attributes(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.attribute_heads is None:
            raise ValueError("This model has no attribute heads")
        return self.embed_with_attributes(inputs)[1]

    def classification_logits(self, embeddings: torch.Tensor,
                              targets: torch.Tensor | None = None) -> torch.Tensor:
        """Classify shared embeddings; omit labels for margin-free accuracy."""
        if self.loss_type == "cross_entropy":
            return self.classifier(embeddings)
        if self.loss_type in {"triplet", "supcon", "contrastive"}:
            raise ValueError("Metric objectives have no trained identity classifier; use embed()")
        with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
            embeddings = F.normalize(embeddings.float(), p=2, dim=1, eps=1e-8)
            weights = F.normalize(self.classifier.weight.float(), p=2, dim=1, eps=1e-8)
            cosine = F.linear(embeddings, weights).clamp(-1.0, 1.0)
            if targets is None:
                return cosine * self.arcface_scale
            return arcface_logits(cosine, targets, self.arcface_scale, self.arcface_margin)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        if self.loss_type in {"triplet", "supcon", "contrastive"}:
            return self.embed(inputs)
        return self.classification_logits(self.embed(inputs), targets)

    def freeze_backbones(self, frozen: bool):
        for parameter in self.backbones.parameters():
            parameter.requires_grad_(not frozen)
        if frozen:
            self.backbones.eval()


BACKBONE_INIT_FORMAT = "faceid_backbone_init_v1"


def load_backbone_init(model: FaceEncoder, path: str, branches) -> dict:
    """Copy one pretrained backbone (faceid.digiface export) into the named branches; returns its metadata.

    Only the backbones change: projection and classifier keep their fresh initialization, so a run started from
    this init differs from its ImageNet counterpart in the backbone weights alone.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != BACKBONE_INIT_FORMAT:
        raise ValueError(f"{path} is not a {BACKBONE_INIT_FORMAT} export")
    if payload["model"] != model.model_name:
        raise ValueError(f"Backbone init is {payload['model']}, the run uses {model.model_name}")
    branches = list(branches)
    if not branches or len(set(branches)) != len(branches) or not set(branches) <= set(model.backbones):
        raise ValueError(f"backbone_init_branches must name distinct branches of {sorted(model.backbones)}")
    for branch in branches:
        model.backbones[branch].load_state_dict(payload["backbone_state"], strict=True)
    return payload.get("meta", {})


def build_model(config: dict, num_classes: int, *, reload_weights: bool = False) -> FaceEncoder:
    # A checkpoint carries every weight; inference/resume never downloads them.
    return FaceEncoder(config["model"], config["modality"], int(config["embedding_dim"]),
                       num_classes, bool(config["pretrained"]) and not reload_weights,
                       loss_type=config.get("loss_type", "cross_entropy"),
                       arcface_scale=config.get("arcface_scale", 64.0),
                       arcface_margin=config.get("arcface_margin", 0.5),
                       fr_onnx_path=config.get("fr_onnx_path"),
                       attribute_adversary=config.get("attribute_adversary"),
                       attribute_heads=config.get("attribute_heads"))
