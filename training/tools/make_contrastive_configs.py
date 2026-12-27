"""Write the contrastive C1-C4 configs (triplet + SupCon, optional FR teacher) and their catalog."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "training/configs/final/F2_small_arcface_aug_ema_s30_align_seedA.json"
OUTPUT = ROOT / "training/configs/contrastive"
TEACHER = "../../../artifacts/final_selection/fr_teacher_train_w600k_r50.npz"
PRESENTATIONS_PER_EPOCH = 4744  # matches the M/F sample-presentation budget per epoch

CONTRASTIVE = {"pk_identities": 8, "pk_slots": 4, "prefer_cross_day": True,
               "triplet_weight": 1.0, "triplet_margin": 0.2,
               "supcon_weight": 1.0, "supcon_temperature": 0.1,
               "memory_size": 2048, "memory_start_epoch": 3}
TEACHER_GUIDANCE = {"hard_identity_fraction": 0.5, "teacher_neighbors": 10,
                    "distill_weight": 1.0, "distill_temperature": 0.1}
SPECS = [
    ("C1", "small_contrastive_align", "convnext_small", False,
     "ConvNeXt Small: triplet batch-hard + SupCon, P8xK4 two-view batches, XBM 2048"),
    ("C2", "small_contrastive_frguided_align", "convnext_small", True,
     "C1 + FR-guided hard-negative identities + relational distillation from w600k_r50"),
    ("C3", "swin_t_contrastive_align", "swin_t", False, "Swin-T (Transformer) with the C1 objective"),
    ("C4", "swin_t_contrastive_frguided_align", "swin_t", True, "Swin-T with the C2 objective"),
    ("C5", "small_contrastive_frdistill512_align", "convnext_small", "embed",
     "C2 + direct embedding distillation onto w600k_r50 (512-d student embedding)"),
    ("C6", "swin_t_contrastive_frdistill512_align", "swin_t", "embed", "Swin-T with the C5 objective"),
    ("C1B", "small_contrastive_align_seedB", "convnext_small", False, "C1 with seed 20261023 (stability check)"),
    ("C1A", "small_contrastive_align_albedo_only", "convnext_small", False, "C1 ablation: albedo branch only"),
    ("C1N", "small_contrastive_align_normal_only", "convnext_small", False, "C1 ablation: normal branch only"),
    ("C7", "small_contrastive_align_occl_albnorm", "convnext_small", False,
     "C1 + eye/mouth occlusion augmentation + per-image albedo brightness normalization"),
    ("C7B", "small_contrastive_align_occl_albnorm_seedB", "convnext_small", False, "C7 with seed 20261023"),
    ("E1", "small_contrastive_align_exprpos_moddrop", "convnext_small", False,
     "C1 + expression-diverse positives + modality dropout"),
    ("E1B", "small_contrastive_align_exprpos_moddrop_seedB", "convnext_small", False, "E1 with seed 20261023"),
    ("E2", "small_contrastive_align_occl_albnorm_exprpos_moddrop", "convnext_small", False,
     "C7 + expression-diverse positives + modality dropout"),
    ("E2B", "small_contrastive_align_occl_albnorm_exprpos_moddrop_seedB", "convnext_small", False, "E2 with seed 20261023"),
    ("C1O", "small_contrastive_align_singles_negative", "convnext_small", False,
     "C1 with single-session identities used only as negatives (6x4 + 8 negative images per batch)"),
    ("C1T", "small_contrastive_align_singles_negative_triplet_only", "convnext_small", False, "C1O ablation: triplet only (no SupCon)"),
    ("C1S", "small_contrastive_align_singles_negative_supcon_only", "convnext_small", False, "C1O ablation: SupCon only (no triplet)"),
    ("C1P", "small_contrastive_align_singles_negative_pairwise_only", "convnext_small", False,
     "C1O ablation: pairwise contrastive loss replaces triplet + SupCon"),
    ("FRC", "fr_r50_dualbranch_contrastive_arcface112", "fr_w600k_r50", False,
     "C1 recipe with two pretrained FR w600k_r50 branches (normal + albedo), ArcFace 112 input"),
    # C1T/C1S/C1P with C1's single-session rule (augmented views as positives); the C1O analogue is C1 itself.
    ("C1TD", "small_contrastive_align_triplet_only", "convnext_small", False,
     "C1 ablation: triplet only (no SupCon); single-session identities as augmented-view positives as in C1"),
    ("C1SD", "small_contrastive_align_supcon_only", "convnext_small", False,
     "C1 ablation: SupCon only (no triplet); single-session identities as augmented-view positives as in C1"),
    ("C1PD", "small_contrastive_align_pairwise_only", "convnext_small", False,
     "C1 ablation: pairwise contrastive loss replaces triplet + SupCon; singles as augmented-view positives as in C1"),
    # Step A of face pretraining: the C1 recipe started from a ConvNeXt Small pretrained on DigiFace-1M gray faces
    # (faceid.digiface, notebook 25) instead of ImageNet. Only the backbone initialization differs from C1.
    ("C1P2D", "small_contrastive_align_digiface_init", "convnext_small", False,
     "C1 with both backbones initialized from the DigiFace-1M face-pretrained ConvNeXt Small (2D gray)"),
    ("C1P2DA", "small_contrastive_align_digiface_init_albedo", "convnext_small", False,
     "C1 with only the albedo backbone initialized from DigiFace-1M; normal backbone stays ImageNet"),
    # Advisor direction 2026-12-03 (protocol v4, val100): no test; the old test joins training and validation grows
    # from 35 to 100 IDs (35 old + 65 from the old train/test pool, most probes). C1 unchanged, retrained on the v4 train split.
    ("C1V4", "small_contrastive_align_protocol_v4", "convnext_small", False,
     "C1 retrained on protocol v4 (validation 100 IDs, train 320 IDs, no test); recipe, seed and epoch budget unchanged"),
    # 2026-12-02: C1 embeddings still encode expression (76% balanced accuracy on unseen people, v2) and 3 of C1's 4
    # cross-day errors pair a probe and gallery of different expression. C1V4E adds an Emotion head behind gradient
    # reversal (DANN); everything else is C1V4, so C1V4 is its baseline on the same protocol.
    ("C1V4E", "small_contrastive_align_protocol_v4_emotion_adversary", "convnext_small", False,
     "C1V4 + adversarial Emotion head through gradient reversal (weight 1.0, GRL coefficient ramped to 0.5)"),
    # 2026-12-03 error analysis of C1V4 (validation v4): cross-day errors are driven by the two capture periods
    # (12/2007-6/2008 vs 6/2009-2/2010: 25% wrong across periods vs 9% within), whose albedo differs in brightness,
    # source resolution and sharpness; 44/63 errors are rank 2-3 near misses. Settings fixed before running.
    ("C1V4R1", "small_contrastive_align_protocol_v4_capture_shift", "convnext_small", False,
     "C1V4 + face-median albedo normalization + face-mean normal frame + capture-shift augmentation "
     "(wider albedo gain/gamma, downscale, blur, normal relief scaling, normal-map angular noise)"),
    ("C1V4R2", "small_contrastive_align_protocol_v4_capture_shift_cross_period", "convnext_small", False,
     "C1V4R1 + capture-period-aware P x K sampling (slots alternate periods, two-period identities twice per cycle)"),
    ("C1V4R2B", "small_contrastive_align_protocol_v4_capture_shift_cross_period_seedB", "convnext_small", False,
     "C1V4R2 with seed 20261023 (second member of the two-seed ensemble R3)"),
    # 2026-12-04: R2 and R2B (same config, two seeds) differ by 12/511 cross-day probes, more than R1/R2 gain over C1V4.
    # C1V4B is C1V4 with R2B's seed so the baseline also has two seeds: {C1V4, C1V4B} vs {C1V4R2, C1V4R2B}.
    ("C1V4B", "small_contrastive_align_protocol_v4_seedB", "convnext_small", False,
     "C1V4 with seed 20261023 (second baseline seed, paired with C1V4R2B)"),
    # 2026-12-05: on protocol v2 the DigiFace-initialized C1P2D cut C1's validation-2 errors by ~65% (strict 192 -> 67),
    # the largest gain seen; R2 adds only ~2 points on v4. Port the same init (notebook 25 backbone_init.pt, unchanged)
    # to protocol v4: C1V4P2D isolates the init (vs C1V4), C1V4R2P2D combines it with the capture-shift recipe (vs C1V4R2).
    ("C1V4P2D", "small_contrastive_align_protocol_v4_digiface_init", "convnext_small", False,
     "C1V4 with both backbones initialized from the DigiFace-1M face-pretrained ConvNeXt Small (as C1P2D)"),
    ("C1V4R2P2D", "small_contrastive_align_protocol_v4_capture_shift_cross_period_digiface_init", "convnext_small", False,
     "C1V4R2 with both backbones initialized from the DigiFace-1M face-pretrained ConvNeXt Small (as C1P2D)"),
    # Advisor direction 2026-12-09 (protocol v5): train/test exactly as the reference split (train 352 IDs, test
    # 68 IDs = the v2 test, no validation) for a direct comparison; the v4 directions are retrained on it.
    # Without a validation split, each run reports its pre-fixed last epoch (25); best.pt (best Rank-1 over the 288
    # test probes) is reported as optimistic only.
    ("C1V5", "small_contrastive_align_protocol_v5", "convnext_small", False,
     "C1 retrained on protocol v5 (reference split: train 352 IDs / 2621 sessions, test 68 IDs / 288 probes)"),
    ("C1V5R2", "small_contrastive_align_protocol_v5_capture_shift_cross_period", "convnext_small", False,
     "C1V5 + capture-shift recipe R2 (normalization, capture-shift augmentation, cross-period sampler) as C1V4R2"),
    ("C1V5P2D", "small_contrastive_align_protocol_v5_digiface_init", "convnext_small", False,
     "C1V5 with both backbones initialized from the DigiFace-1M face-pretrained ConvNeXt Small (as C1V4P2D)"),
    ("C1V5R2P2D", "small_contrastive_align_protocol_v5_capture_shift_cross_period_digiface_init", "convnext_small", False,
     "C1V5R2 with the DigiFace init (as C1V4R2P2D, the best v4 recipe)"),
    # Multi-task learning: positive heads for spectacles and emotion (binary labels of encoded_metadata.csv),
    # class-balanced cross-entropy, homoscedastic-uncertainty task weights; identity loss unchanged. No gradient
    # reversal (C1V4E: an adversarial emotion head cost 30 probes on v4).
    ("C1V5MT", "small_contrastive_align_protocol_v5_r2p2d_mtl_shared", "convnext_small", False,
     "C1V5R2P2D + spectacles/emotion heads on the shared backbone features (hard parameter sharing)"),
    ("C1V5MTD", "small_contrastive_align_protocol_v5_r2p2d_mtl_disentangle", "convnext_small", False,
     "C1V5R2P2D + the reference thesis' cascaded attention removal: spectacles then emotion features are split off "
     "each branch's feature map and classified; the identity path keeps the remainder"),
    # From-scratch runs (2026-12-13): no ImageNet / DigiFace weights at all, to see what multi-task learning gives
    # without any pretraining. A frozen random backbone is meaningless, so no freeze/warmup, and the backbone
    # trains at the head LR (3e-4) instead of the fine-tuning LR (3e-5); everything else is C1V5.
    ("C1V5S", "small_contrastive_align_protocol_v5_scratch", "convnext_small", False,
     "C1V5 trained from scratch (random-init backbones, no freeze, backbone LR 3e-4): reference for C1V5MTS"),
    ("C1V5MTS", "small_contrastive_align_protocol_v5_scratch_mtl_shared", "convnext_small", False,
     "C1V5S + spectacles/emotion heads on the shared embedding (as C1V5MT, without R2 and without any pretraining)"),
    # Reference-thesis multi-task (2026-12-20), ImageNet init (no DigiFace): the five metadata attributes split off in the
    # reference order (spectacles, facial hair, emotion, pose, gender) by cascaded attention, each classified, and after
    # each split a gradient-reversed head (coefficient 1) predicting that attribute from the remainder. Tests whether
    # multi-task learning helps without the face-pretrained init, and how much of C1V5R2P2D is the DigiFace data.
    ("C1V5R2MTR", "small_contrastive_align_protocol_v5_capture_shift_cross_period_mtl_reference", "convnext_small", False,
     "C1V5R2 (ImageNet init) + the reference thesis' multi-task scheme: five attribute heads by cascaded attention "
     "and five gradient-reversed heads on the remainders"),
    ("C1V5MTR", "small_contrastive_align_protocol_v5_mtl_reference", "convnext_small", False,
     "C1V5 (ImageNet init, no R2) + the same reference multi-task scheme as C1V5R2MTR"),
    # Notebook 39 (2026-12-21): C1V5R2MTR collapsed once the backbone was unfrozen (reversed cross-entropy of five
    # adversaries at GRL coefficient 1 on the identity path). Same five attribute heads, but a bounded adversary only
    # for the attributes that change between a person's sessions (spectacles, emotion, pose): heads learn on detached
    # remainders, features are pushed towards uniform predictions (>= ln 2) with a weight ramped up after unfreezing.
    ("C1V5R2MTC", "small_contrastive_align_protocol_v5_capture_shift_cross_period_mtl_confusion", "convnext_small", False,
     "C1V5R2 (ImageNet init) + five attribute heads by cascaded attention + bounded confusion adversaries "
     "(spectacles, emotion, pose) ramped in after unfreezing"),
]
SCRATCH = {eid: {"pretrained": False, "freeze_epochs": 0, "unfreeze_warmup_epochs": 0, "backbone_lr": 3e-4}
           for eid in ("C1V5S", "C1V5MTS")}
ATTRIBUTE_LABELS = "../../../artifacts/final_selection/attribute_labels.csv"
ADVERSARY = {"C1V4E": {"attributes": ["Emotion"], "weight": 1.0, "grl_max": 0.5, "hidden": 128}}
DIGIFACE_INIT = "../../../artifacts/final_selection/digiface_pretrain/backbone_init.pt"
BACKBONE_INIT = {"C1P2D": ["normal", "albedo"], "C1P2DA": ["albedo"],
                 "C1V4P2D": ["normal", "albedo"], "C1V4R2P2D": ["normal", "albedo"],
                 **{eid: ["normal", "albedo"] for eid in ("C1V5P2D", "C1V5R2P2D", "C1V5MT", "C1V5MTD")}}
EXPRESSION_SCORES = "../../../artifacts/final_selection/expression_scores.csv"
OVERNIGHT = {"E1": "C1", "E1B": "C1", "E2": "C7", "E2B": "C7"}  # base recipe of each overnight run
OCCLUSION = {"eye_occlusion_p": 0.3, "mouth_occlusion_p": 0.3}
EXTRAS = {eid: {"albedo_normalization": "face_median"} for eid in ("C7", "C7B")}
MODALITIES = {"C1A": "albedo", "C1N": "normal"}
SINGLES_NEGATIVE = {"pk_identities": 6, "pk_slots": 4, "negative_only_slots": 8}  # 32 images per batch, as C1
LOSSES = {"C1O": SINGLES_NEGATIVE, "C1T": {**SINGLES_NEGATIVE, "supcon_weight": 0.0},
          "C1S": {**SINGLES_NEGATIVE, "triplet_weight": 0.0},
          "C1P": {**SINGLES_NEGATIVE, "triplet_weight": 0.0, "supcon_weight": 0.0,
                  "pairwise_weight": 1.0, "pairwise_margin": 0.5},
          # Same losses with C1's batches (P8 x K4, singles repeated as augmented views): only the loss differs from C1.
          "C1TD": {"supcon_weight": 0.0}, "C1SD": {"triplet_weight": 0.0},
          "C1PD": {"triplet_weight": 0.0, "supcon_weight": 0.0, "pairwise_weight": 1.0, "pairwise_margin": 0.5}}
FR_ONNX = "../../../artifacts/final_selection/fr_models/w600k_r50.onnx"
# FR runs: the backbone's native input (ArcFace five-point template, 112 px). translate_px is in pixels,
# so C1's 8 px at 224 becomes 4 px at 112 (same fraction of the face); everything else is C1.
FR_RUNS = {"FRC": {"image_size": 112, "preprocess_variant": "arcface112_v1", "fr_onnx_path": FR_ONNX}}
PROTOCOL_V4 = "../../../artifacts/experiments/protocol_v4_val100"
PROTOCOLS = {"C1V4": {**{f"{split}_manifest": f"{PROTOCOL_V4}/{split}.csv" for split in
                         ("train", "validation_gallery", "validation_probe")},
                      "test_gallery_manifest": None, "test_probe_manifest": None,  # protocol v4 has no test split
                      "train_group": "TRAIN320_V4_CONTRASTIVE"}}
PROTOCOLS["C1V4E"] = PROTOCOLS["C1V4B"] = PROTOCOLS["C1V4P2D"] = PROTOCOLS["C1V4"]
CAPTURE_RUNS = ("C1V4R1", "C1V4R2", "C1V4R2B", "C1V4R2P2D")
for _eid in CAPTURE_RUNS:
    PROTOCOLS[_eid] = PROTOCOLS["C1V4"]
PROTOCOL_V5 = "../../../artifacts/experiments/protocol_v5"
V5_RUNS = ("C1V5", "C1V5R2", "C1V5P2D", "C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5S", "C1V5MTS", "C1V5R2MTR", "C1V5MTR",
           "C1V5R2MTC")
for _eid in V5_RUNS:  # validation_* of protocol v5 are byte copies of its test manifests (no validation split)
    PROTOCOLS[_eid] = {**{f"{split}_manifest": f"{PROTOCOL_V5}/{split}.csv" for split in
                          ("train", "validation_gallery", "validation_probe")},
                       "test_gallery_manifest": None, "test_probe_manifest": None,
                       "train_group": "TRAIN352_V5_CONTRASTIVE", "selection_metric": "validation.closed_set.rank1"}
CAPTURE_RUNS += ("C1V5R2", "C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5R2MTR", "C1V5R2MTC")
V5_LABELS = f"{PROTOCOL_V5}/attribute_labels.csv"
HEADS = {eid: {"attributes": ["Spectacles", "Emotion"], "mode": mode, "hidden": 128, "balancing": "uncertainty",
               "weight": 1.0} for eid, mode in (("C1V5MT", "shared"), ("C1V5MTD", "disentangle"),
                                                                       ("C1V5MTS", "shared"))}
REFERENCE_ATTRIBUTES = ["Spectacles", "Facial_Hair", "Emotion", "Pose", "Gender"]  # cascade order of the reference code
HEADS.update({eid: {"attributes": REFERENCE_ATTRIBUTES, "mode": "disentangle", "hidden": 128, "balancing": "uncertainty",
                    "weight": 1.0, "adversarial": True} for eid in ("C1V5R2MTR", "C1V5MTR")})
SESSION_ATTRIBUTES = ["Spectacles", "Emotion", "Pose"]  # change between a person's sessions; gender/facial hair do not
HEADS["C1V5R2MTC"] = {"attributes": REFERENCE_ATTRIBUTES, "mode": "disentangle", "hidden": 128, "balancing": "uncertainty",
                      "weight": 1.0, "adversarial": {"attributes": SESSION_ATTRIBUTES, "loss": "confusion", "weight": 0.3}}
# R1: brightness is normalized per image and every normal map is rotated so its face-box mean normal points along
# the depth axis (train and evaluation alike; the two periods' mean normals differ by 29.3 deg before, 0.7 deg after).
# The train-only augmentation then covers what normalization cannot: contrast (gamma), source resolution, sharpness,
# relief depth (period 2 normals tilt ~0.71x as far from the depth axis as period 1) and normal-map noise.
CAPTURE_SHIFT = {"albedo_gain": [0.6, 1.6], "albedo_gamma": [0.7, 1.4],
                 "downscale_p": 0.25, "downscale_factor": [0.5, 0.9],
                 "blur_p": 0.25, "blur_sigma_px": [0.5, 1.5],
                 "normal_relief_p": 0.5, "normal_relief_scale": [0.7, 1.4],
                 "normal_noise_p": 0.25, "normal_noise_deg": [1.0, 3.0]}
CROSS_PERIOD = {"cross_period_boundary": "2008-09-01", "prefer_cross_period": True, "cross_period_repeat": 2}
SEEDS = {"C1B": 20261023, "C7B": 20261023, "E1B": 20261023, "E2B": 20261023, "C1V4R2B": 20261023, "C1V4B": 20261023}


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def build() -> dict:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    for key in ("arcface_scale", "arcface_margin", "coverage_batch_size", "pair_identities",
                "metric_cross_day_only", "metric_loss_weight", "mixed_prefer_cross_day"):
        base.pop(key, None)
    base.update(loss_type="contrastive", sampler_type="contrastive_pk", seed=20261022, epochs=25,
                batch_size=CONTRASTIVE["pk_identities"] * CONTRASTIVE["pk_slots"],
                batches_per_epoch=math.ceil(PRESENTATIONS_PER_EPOCH / 32), workers=2,
                train_group="FULL317_V2_CONTRASTIVE", monitor_test=False,
                selection_metric="validation.cross_day_closed_set.rank1")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    catalog = {"version": 1, "series": "contrastive", "client_date": "2026-10-22",
               "protocol": "paired-identity-protocol-v2",
               "selection_metric": "validation.cross_day_closed_set.rank1",
               "target_metric": "validation.cross_day_closed_set.rank1", "target_value": 0.95,
               "test_policy": "October evaluation is validation-only; test stays sealed (monitor_test=false).",
               "base_config": BASE.relative_to(ROOT).as_posix(), "base_config_sha256": digest(BASE.read_bytes()),
               "experiments": []}
    for eid, suffix, model, guided, purpose in SPECS:
        config = copy.deepcopy(base)
        contrastive = dict(CONTRASTIVE, **(TEACHER_GUIDANCE if guided else {}), **LOSSES.get(eid, {}))
        if guided == "embed":
            contrastive["embedding_distill_weight"] = 1.0
            config["embedding_dim"] = 512
        stem = f"{eid}_{suffix}"
        if guided:
            config["contrastive_teacher_path"] = TEACHER
        if eid in SEEDS:
            config["seed"] = SEEDS[eid]
        if eid in MODALITIES:
            config["modality"] = MODALITIES[eid]
        if eid in EXTRAS or OVERNIGHT.get(eid) == "C7":
            config.update(albedo_normalization="face_median")
            config["augmentation"] = {**config["augmentation"], **OCCLUSION}
        if eid in FR_RUNS:
            config.update(FR_RUNS[eid])
            config["augmentation"] = {**config["augmentation"], "translate_px": config["augmentation"]["translate_px"] / 2}
        if eid in BACKBONE_INIT:
            config.update(backbone_init_path=DIGIFACE_INIT, backbone_init_branches=BACKBONE_INIT[eid])
        if eid in PROTOCOLS:
            config.update(PROTOCOLS[eid])
        if eid in ADVERSARY:
            config.update(attribute_adversary=ADVERSARY[eid], attribute_labels_path=ATTRIBUTE_LABELS)
        if eid in HEADS:
            config.update(attribute_heads=HEADS[eid], attribute_labels_path=V5_LABELS)
        if eid in SCRATCH:
            config.update(SCRATCH[eid])
        if eid in CAPTURE_RUNS:
            config.update(albedo_normalization="face_median", normal_normalization="face_mean_frame")
            config["augmentation"] = {**config["augmentation"], **CAPTURE_SHIFT}
            if eid != "C1V4R1":
                contrastive.update(CROSS_PERIOD)
        if eid in OVERNIGHT:
            config["expression_scores_path"] = EXPRESSION_SCORES
            config["augmentation"] = {**config["augmentation"], "modality_dropout_p": 0.15}
            contrastive["expression_spread_p"] = 1.0
        config.update(model=model, contrastive=contrastive, experiment_id=eid,
                      output_dir=f"../../../artifacts/final_selection/runs/{stem}")
        path = OUTPUT / f"{stem}.json"
        payload = (json.dumps(config, indent=2) + "\n").encode()
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Create a new variant instead of changing a locked config: {path}")
        path.write_bytes(payload)
        catalog["experiments"].append({"experiment_id": eid, "model": model, "loss_type": "contrastive",
            "fr_guided": bool(guided), "embedding_distillation": guided == "embed", "purpose": purpose, "config": path.name, "config_sha256": digest(payload),
            "run_dir": stem, "batch_size": config["batch_size"], "batches_per_epoch": config["batches_per_epoch"],
            "epochs": config["epochs"], "comparison_id": {"C2": "C1", "C3": "C1", "C4": "C3", "C5": "C2", "C6": "C4", "C1B": "C1", "C1A": "C1", "C1N": "C1", "C7": "C1", "C7B": "C7", "E1": "C1", "E1B": "C1B", "E2": "C7", "E2B": "C7B", "C1O": "C1", "C1T": "C1O", "C1S": "C1O", "C1P": "C1O", "FRC": "C1", "C1TD": "C1", "C1SD": "C1", "C1PD": "C1", "C1P2D": "C1", "C1P2DA": "C1", "C1V4": "C1", "C1V4E": "C1V4", "C1V4R1": "C1V4", "C1V4R2": "C1V4", "C1V4R2B": "C1V4R2", "C1V4B": "C1V4", "C1V4P2D": "C1V4", "C1V4R2P2D": "C1V4R2", "C1V5": "C1V4", "C1V5R2": "C1V5", "C1V5P2D": "C1V5", "C1V5R2P2D": "C1V5R2", "C1V5MT": "C1V5R2P2D", "C1V5MTD": "C1V5R2P2D", "C1V5S": "C1V5", "C1V5MTS": "C1V5S", "C1V5R2MTR": "C1V5R2", "C1V5MTR": "C1V5", "C1V5R2MTC": "C1V5R2"}.get(eid, "F2A")})
    (OUTPUT / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return catalog


if __name__ == "__main__":
    print(json.dumps([entry["config"] for entry in build()["experiments"]], indent=2))
