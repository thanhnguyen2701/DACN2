"""Build six controlled Colab runs and a CPU-compatible comparison notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import nbformat

from tools.build_notebook import make_notebook

PROJECT = Path(__file__).resolve().parents[2]
TRAINING = PROJECT / "training"
CONFIGS = TRAINING / "configs/experiments"
NOTEBOOKS = TRAINING / "notebooks/experiments"
EXPERIMENTS = [
    ("A1", "tiny_arcface_full", "FULL317", "convnext_tiny", "arcface", "B0"),
    ("A2", "tiny_arcface_multi", "MULTI173", "convnext_tiny", "arcface", None),
    ("A3", "tiny_triplet_multi", "MULTI173", "convnext_tiny", "triplet", "A2"),
    ("A4", "tiny_supcon_multi", "MULTI173", "convnext_tiny", "supcon", "A2"),
    ("B1", "small_arcface_full", "FULL317", "convnext_small", "arcface", "A1"),
    ("B2", "swin_t_arcface_full", "FULL317", "swin_t", "arcface", "A1"),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_assets():
    source = PROJECT / "artifacts/experiments/planning_2026-10-12"
    provenance = json.loads((source / "train_support_summary.json").read_text(encoding="utf-8"))
    if digest(PROJECT / provenance["source"]["path"]) != provenance["source"]["sha256_before"]:
        raise ValueError("Original training manifest changed since the controlled plan")
    if digest(source / "train_multisession.csv") != provenance["output_sha256"]["train_multisession.csv"]:
        raise ValueError("Multi-session planning manifest changed")
    destination = PROJECT / "artifacts/experiments/protocol"
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "train_multisession.csv", destination / "train_multisession.csv")
    provenance["artifact_status"] = "prepared_for_experiment_configs"
    provenance["activated_in_trainer"] = False
    provenance["training_performed"] = False
    provenance["activation_note"] = "Configs are runnable; a training invocation is still required."
    (destination / "multisession_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    baseline_source = PROJECT / "Báo cáo hằng tuần/Tuan_3_Dataset/assets"
    baseline = PROJECT / "artifacts/experiments/baselines"
    baseline.mkdir(parents=True, exist_ok=True)
    for original, target in (("training_run1_epochs.csv", "B0_ce_epochs.csv"),
                             ("training_run1_summary.json", "B0_ce_summary.json")):
        shutil.copyfile(baseline_source / original, baseline / target)


def build_catalog():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    base = json.loads((TRAINING / "configs/fusion_convnext_tiny.json").read_text(encoding="utf-8"))
    catalog = {"version": 1, "date": "2026-10-12", "max_new_screening_configs": 6,
               "selection_metric": "validation.closed_set.rank1", "initial_seed": base["seed"],
               "baseline": {"experiment_id": "B0", "group": "FULL317", "model": "convnext_tiny",
                            "loss_type": "cross_entropy", "seed": base["seed"],
                            "epochs_csv": "../../../artifacts/experiments/baselines/B0_ce_epochs.csv",
                            "summary_json": "../../../artifacts/experiments/baselines/B0_ce_summary.json"},
               "experiments": []}
    for experiment_id, suffix, group, model, objective, reference in EXPERIMENTS:
        multi = group == "MULTI173"
        stem = f"{experiment_id}_{suffix}"
        config = {**base, "experiment_id": experiment_id, "train_group": group,
                  "model": model, "loss_type": objective, "sampler_type": "pk" if multi else "shuffle",
                  "pk_identities": 4, "pk_sessions": 2, "batches_per_epoch": 244 if multi else None,
                  "batch_size": 8 if multi else 4, "triplet_margin": .2,
                  "triplet_distance": "squared_euclidean", "triplet_mining": "batch_hard",
                  "supcon_temperature": .07, "output_dir": f"../../../artifacts/experiments/runs/{stem}",
                  "data_root": "../../../datasets/Photometric_DB_Full"}
        for key in ("train_manifest", "validation_gallery_manifest", "validation_probe_manifest",
                    "test_gallery_manifest", "test_probe_manifest"):
            config[key] = "../" + base[key]
        if multi:
            config["train_manifest"] = "../../../artifacts/experiments/protocol/train_multisession.csv"
        path = CONFIGS / f"{stem}.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        catalog["experiments"].append({"experiment_id": experiment_id, "group": group, "model": model,
                                       "loss_type": objective, "comparison_id": reference,
                                       "config": path.name, "config_sha256": digest(path),
                                       "run_dir": stem, "notebook": f"{stem}_Colab.ipynb",
                                       "train_id_count": 173 if multi else 317,
                                       "train_session_count": 1952 if multi else 2096,
                                       "priority": "optional_last" if experiment_id == "B2" else "normal"})
    (CONFIGS / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return catalog


EXPERIMENT_BUNDLE_VALIDATION = '''def validate_experiment_bundle(archive, experiment_id=None):
    update_hint = (
        "Upload cả faceid_october_code.zip và bundle_inventory.json của bộ thực nghiệm mới "
        "vào CLOUD_FILES, rồi chạy lại cell nạp mã. Giữ nguyên các ZIP dữ liệu đã có."
    )
    catalog_member = "training/configs/experiments/catalog.json"
    required_members = {
        catalog_member, "training/faceid/train.py", "training/faceid/models.py",
        "training/faceid/losses.py", "training/faceid/sampling.py", "training/tools/profile_gpu.py",
    }
    with zipfile.ZipFile(archive) as code_bundle:
        members = set(code_bundle.namelist())
        missing = sorted(required_members - members)
        if missing:
            raise FileNotFoundError("Gói mã thiếu tệp thực nghiệm: " + ", ".join(missing) + ". " + update_hint)
        bundle_catalog = json.loads(code_bundle.read(catalog_member))
        entries = bundle_catalog.get("experiments", [])
        if not isinstance(entries, list) or not entries:
            raise ValueError("Catalog thực nghiệm không hợp lệ. " + update_hint)
        if experiment_id is None:
            selected_entries = entries
            required_members.update({"training/tools/compare_experiments.py",
                                     "artifacts/experiments/baselines/B0_ce_epochs.csv",
                                     "artifacts/experiments/baselines/B0_ce_summary.json"})
        else:
            selected_entries = [entry for entry in entries if entry.get("experiment_id") == experiment_id]
            if len(selected_entries) != 1:
                raise ValueError(f"Catalog không có đúng một cấu hình {experiment_id}. " + update_hint)
        for entry in selected_entries:
            name = entry.get("config", "")
            if (not name or name in (".", "..") or "/" in name or "\\\\" in name or ":" in name
                    or not name.endswith(".json")):
                raise ValueError("Tên cấu hình trong catalog không hợp lệ. " + update_hint)
            member = "training/configs/experiments/" + name
            required_members.add(member)
            if member in members:
                actual = hashlib.sha256(code_bundle.read(member)).hexdigest()
                if actual != entry.get("config_sha256"):
                    raise ValueError(f"Config/hash trong gói mã không khớp: {name}. " + update_hint)
            if entry.get("group") == "MULTI173":
                required_members.update({"artifacts/experiments/protocol/train_multisession.csv",
                                         "artifacts/experiments/protocol/multisession_provenance.json"})
        missing = sorted(required_members - members)
        if missing:
            raise FileNotFoundError("Gói mã thiếu tệp thực nghiệm: " + ", ".join(missing) + ". " + update_hint)
    print("Đã kiểm tra gói mã thực nghiệm:", experiment_id or "comparison", archive.name)
    return bundle_catalog

checked_experiment_bundle = validate_experiment_bundle(archive, globals().get("EXPERIMENT_ID"))
'''


def experiment_bootstrap_source(bootstrap: str) -> str:
    """Reject an older code/inventory pair before touching runtime code or data."""
    anchor = "extract_checked(archive, PROJECT_ROOT)"
    if bootstrap.count(anchor) != 1:
        raise ValueError("Expected one code extraction call in the bootstrap cell")
    return bootstrap.replace(anchor, EXPERIMENT_BUNDLE_VALIDATION + "\n" + anchor)


def embedded_bootstrap_source(runtime_bundle: dict, *, comparison: bool = False) -> str:
    """Bind a notebook to its runtime sources instead of the code ZIP on Drive."""
    template = make_notebook()
    bootstrap = next(cell.source for cell in template.cells
                     if cell.cell_type == "code" and "def extract_checked" in cell.source)
    helpers = bootstrap.split('inventory_path = CLOUD_FILES / "bundle_inventory.json"', 1)[0]
    payload = runtime_bundle["payload_b64"]
    payload_lines = "\n".join(repr(payload[offset:offset + 100]) for offset in range(0, len(payload), 100))
    setup = '''import base64, importlib
RUNTIME_BUNDLE_SHA256 = {sha!r}
# Payload generated from the same source files as this notebook.
RUNTIME_BUNDLE_B64 = (
{payload_lines}
)
runtime_bytes = base64.b64decode(RUNTIME_BUNDLE_B64, validate=True)
if hashlib.sha256(runtime_bytes).hexdigest() != RUNTIME_BUNDLE_SHA256:
    raise ValueError("Mã nhúng trong notebook sai SHA256; mở lại bản notebook đã đồng bộ.")
inventory = {inventory!r}
if inventory["code"]["sha256"] != RUNTIME_BUNDLE_SHA256:
    raise ValueError("Metadata và mã nhúng trong notebook không cùng phiên bản.")
RUNTIME_ROOT = PROJECT_ROOT / "runtime" / ("faceid_" + RUNTIME_BUNDLE_SHA256[:16])
RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
archive = RUNTIME_ROOT / inventory["code"]["path"]
if not archive.is_file() or sha256(archive) != RUNTIME_BUNDLE_SHA256:
    temporary = archive.with_suffix(".zip.partial")
    temporary.write_bytes(runtime_bytes)
    temporary.replace(archive)
del runtime_bytes, RUNTIME_BUNDLE_B64
'''.format(sha=runtime_bundle["sha256"], payload_lines=payload_lines, inventory=runtime_bundle["inventory"])
    finish = '''extract_checked(archive, RUNTIME_ROOT)
TRAINING_ROOT = RUNTIME_ROOT / "training"
PROTOCOL_ROOT = RUNTIME_ROOT / "artifacts/week1/protocol"
# Discard bytecode only inside this generated code directory.
for cached in TRAINING_ROOT.rglob("*.pyc"):
    if cached.is_symlink() or not cached.resolve().is_relative_to(TRAINING_ROOT.resolve()):
        raise ValueError(f"Unsafe runtime cache path: {cached}")
    cached.unlink()
os.chdir(TRAINING_ROOT)
sys.path[:] = [str(TRAINING_ROOT)] + [item for item in sys.path if item != str(TRAINING_ROOT)]
for module_name in list(sys.modules):
    if module_name in {"faceid", "tools"} or module_name.startswith(("faceid.", "tools.")):
        sys.modules.pop(module_name, None)
importlib.invalidate_caches()
from faceid.runtime import run_logged, data_signature
import faceid.runtime as active_runtime
if not Path(active_runtime.__file__).resolve().is_relative_to(TRAINING_ROOT.resolve()):
    raise RuntimeError("Python đang nạp faceid từ thư mục mã khác.")
(RUNTIME_ROOT / "runtime_source.json").write_text(json.dumps({
    "runtime_sha256": RUNTIME_BUNDLE_SHA256, "training_root": str(TRAINING_ROOT),
    "protocol_summary_sha256": inventory["protocol_summary_sha256"],
}, indent=2))
print("Mã notebook đã đồng bộ:", RUNTIME_BUNDLE_SHA256)
print("Code extracted:", TRAINING_ROOT)
'''
    validation = EXPERIMENT_BUNDLE_VALIDATION
    if comparison:
        validation = validation.replace('globals().get("EXPERIMENT_ID")', "None")
    source = helpers + setup + validation + "\n" + finish
    compile(source, "embedded_runtime_bootstrap", "exec")
    return source


RUNTIME_CONFIG = '''CATALOG_PATH = TRAINING_ROOT / "configs/experiments/catalog.json"
if not CATALOG_PATH.is_file():
    raise FileNotFoundError(
        f"Thiếu {CATALOG_PATH}. Upload faceid_october_code.zip và bundle_inventory.json mới vào CLOUD_FILES, "
        "rồi chạy lại cell nạp mã trước cell cấu hình. Giữ nguyên ZIP dữ liệu."
    )
catalog = json.loads(CATALOG_PATH.read_text())
entries = [item for item in catalog["experiments"] if item["experiment_id"] == EXPERIMENT_ID]
if len(entries) != 1:
    raise ValueError(f"Catalog không có đúng một cấu hình {EXPERIMENT_ID}; kiểm tra gói mã thực nghiệm.")
experiment = entries[0]
source_config = CATALOG_PATH.parent / experiment["config"]
if not source_config.is_file():
    raise FileNotFoundError(f"Thiếu {source_config}; upload code ZIP + inventory mới và chạy lại cell nạp mã.")
if sha256(source_config) != experiment["config_sha256"]:
    raise ValueError("Experiment config changed: rebuild the catalog deliberately before running")
config = json.loads(source_config.read_text())
config.update({"data_root": str(DATA_ROOT), "output_dir": str(RUN_ROOT), "epochs": TRAIN_EPOCHS,
               "batch_size": BATCH_SIZE, "workers": NUM_WORKERS, "device": "cuda",
               "pk_identities": PK_IDENTITIES, "pk_sessions": PK_SESSIONS,
               "batches_per_epoch": BATCHES_PER_EPOCH, "monitor_test": MONITOR_TEST})
for field, name in [("validation_gallery_manifest", "validation_gallery.csv"),
                    ("validation_probe_manifest", "validation_probe.csv"),
                    ("test_gallery_manifest", "test_gallery.csv"), ("test_probe_manifest", "test_probe.csv")]:
    config[field] = str(PROTOCOL_ROOT / name)
if experiment["group"] == "MULTI173":
    support_root = PROTOCOL_ROOT.parents[1] / "experiments/protocol"
    provenance = json.loads((support_root / "multisession_provenance.json").read_text())
    if sha256(PROTOCOL_ROOT / "train.csv") != provenance["source"]["sha256_before"]:
        raise ValueError("MULTI173 source training manifest changed")
    train_manifest = support_root / "train_multisession.csv"
    if sha256(train_manifest) != provenance["output_sha256"]["train_multisession.csv"]:
        raise ValueError("MULTI173 derived training manifest changed")
else:
    train_manifest = PROTOCOL_ROOT / "train.csv"
config["train_manifest"] = str(train_manifest)
with train_manifest.open(encoding="utf-8-sig", newline="") as stream:
    train_rows = list(csv.DictReader(stream))
if len(train_rows) != experiment["train_session_count"] or len({row["id"] for row in train_rows}) != experiment["train_id_count"]:
    raise ValueError("Experiment training counts differ from the locked protocol")
RUN_ROOT.mkdir(parents=True, exist_ok=True)
if (RUN_ROOT / "last.pt").exists() and RESUME_CHECKPOINT is None:
    raise ValueError("Run has last.pt: select RESUME_CHECKPOINT=RUN_ROOT/'last.pt' or a new RUN_ROOT")
if RESUME_CHECKPOINT is not None:
    resume_path = Path(RESUME_CHECKPOINT)
    if not resume_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint resume: {resume_path}. Nếu đây là lần chạy đầu của {EXPERIMENT_ID}, "
            "đặt RESUME_CHECKPOINT=None và STOP_AFTER_EPOCHS=1. Nếu đã huấn luyện, trỏ tới last.pt của đúng run."
        )
    if not resume_path.with_name("best.pt").is_file():
        raise FileNotFoundError(f"Resume cần best.pt bên cạnh {resume_path} để giữ model tốt nhất trên validation.")
CONFIG_PATH = RUN_ROOT / "runtime_config.json"
CONFIG_PATH.write_text(json.dumps(config, indent=2))
print(json.dumps(config, indent=2))
'''

PLOTS = '''import matplotlib.pyplot as plt
from tools.compare_experiments import read_history
history, history_notes = read_history(RUN_ROOT / "metrics.jsonl")
if not history:
    raise FileNotFoundError("Chưa có epoch hoàn tất trong metrics.jsonl; kiểm tra logs/train.log.")
for note in history_notes:
    print("History:", note)
print("Ba epoch đầu đã hoàn tất:")
for row in history[:3]:
    print({"epoch": row["epoch"], "train_loss": row.get("train_loss"),
           "train_accuracy": row.get("train_accuracy"),
           "validation_rank1": row["validation"]["closed_set"]["rank1"],
           "test_rank1": (row.get("test") or {}).get("closed_set", {}).get("rank1"),
           "amp_skipped_steps": row.get("amp_skipped_steps"),
           "optimizer_steps": row.get("optimizer_steps"),
           "objective_diagnostics": row.get("objective_diagnostics")})
epochs = [row["epoch"] for row in history]
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
axes[0, 0].plot(epochs, [row["train_loss"] for row in history], label=config["loss_type"])
axes[0, 0].set_title("Training objective loss")
for split in ("validation", "test"):
    points = [row for row in history if row.get(split)]
    if not points:
        continue
    x = [row["epoch"] for row in points]
    axes[0, 1].plot(x, [row[split].get("loss") for row in points], label=split)
    for rank, style in (("rank1", "-"), ("rank5", "--")):
        axes[0, 2].plot(x, [row[split]["closed_set"].get(rank) for row in points], style, label=f"{split} {rank}")
    axes[1, 0].plot(x, [row[split]["cross_day_closed_set"]["rank1"] for row in points], label=split)
axes[0, 1].set_title("Gallery ArcFace diagnostic loss")
axes[0, 2].set_title("Cosine retrieval Rank-1 / Rank-5")
axes[1, 0].set_title("Cross-day Rank-1")
axes[1, 1].plot(epochs, [row.get("train_samples_per_second") for row in history], label="samples / s")
axes[1, 1].set_title("Training throughput, including loading")
axes[1, 2].plot(epochs, [row.get("epoch_wall_seconds") for row in history], label="train + validation + test")
axes[1, 2].set_title("Epoch seconds, excluding checkpoint writes")
for axis in axes.flat:
    axis.set_xlabel("Epoch")
    axis.grid(alpha=.3)
    if axis.lines:
        axis.legend()
fig.suptitle(f"{EXPERIMENT_ID}: {config['model']} / {config['loss_type']} / {experiment['group']}")
fig.tight_layout()
fig.savefig(RUN_ROOT / "learning_curves.png", dpi=150, bbox_inches="tight")
fig.savefig(RUN_ROOT / "learning_curves.pdf", bbox_inches="tight")
plt.show()
best = max(history, key=lambda row: row["validation"]["closed_set"]["rank1"])
print("Best epoch selected by validation:", best["epoch"], "test at SAME epoch:", best.get("test"))
print("Objective diagnostics:", history[-1].get("objective_diagnostics"))
print("Profile:", json.loads((RUN_ROOT / "gpu_profile.json").read_text()))
'''


END_EVALUATION = '''for split in ("validation", "test"):
    output = RUN_ROOT / f"{split}_metrics.json"
    run_logged([sys.executable, "-u", "-m", "faceid.evaluate", "--checkpoint", str(RUN_ROOT / "best.pt"),
                "--split", split, "--gallery", str(PROTOCOL_ROOT / f"{split}_gallery.csv"),
                "--probe", str(PROTOCOL_ROOT / f"{split}_probe.csv"), "--data-root", str(DATA_ROOT),
                "--device", "cuda", "--output", str(output)],
               RUN_ROOT / f"logs/{split}.log", cwd=TRAINING_ROOT)
    report = json.loads(output.read_text())
    ranking, cross_day = report["closed_set"], report["cross_day_closed_set"]
    print({"split": split, "loss": report["loss"], "loss_type": report["loss_type"],
           "cross_day_loss": report.get("cross_day_loss"),
           "rank1": ranking["rank1"], "rank5": ranking["rank5"],
           "cross_day_rank1": cross_day["rank1"], "cross_day_rank5": cross_day["rank5"],
           "probe_count": ranking["probe_count"], "cross_day_probe_count": cross_day["probe_count"]})
'''


def make_experiment_notebook(entry, runtime_bundle=None):
    if runtime_bundle is None:
        from tools.runtime_bundle import build_runtime_bundle
        runtime_bundle = build_runtime_bundle()
    config = json.loads((CONFIGS / entry["config"]).read_text(encoding="utf-8"))
    notebook = make_notebook({"RUN_ROOT": f"/content/drive/MyDrive/DATN/runs/experiments/{entry['run_dir']}",
                              "BATCH_SIZE": config["batch_size"], "LOSS_TYPE": config["loss_type"]})
    notebook.cells[0].source = f'''# {entry['experiment_id']} — {entry['model']} + {entry['loss_type']} ({entry['group']})

Thực nghiệm trong ngân sách **6 cấu hình mới**, seed 20261005, 20 epoch. Cross-entropy đã chạy là B0, được giữ làm mốc lịch sử. Đối chứng của run này: **{entry['comparison_id'] or 'mốc riêng cho A3/A4'}**.

Cross-entropy, ArcFace và Triplet là các loss cụ thể; contrastive learning là hướng học, ở đây dùng **SupCon có nhãn** với positives là phiên khác nhau của cùng người. Không thêm augmentation/projection head/queue trong vòng này.

Notebook đã nhúng **mã huấn luyện, cấu hình và protocol cùng phiên bản**. Cell 3 kiểm tra SHA256 và tự nạp mã vào thư mục theo phiên bản; không phụ thuộc code ZIP/inventory cũ trên Drive. `CLOUD_FILES` là nơi chứa **6 ZIP dữ liệu** đã có. Dùng **42 ZIP gốc** bằng cách đặt `ORIGINAL_ARCHIVES_ROOT` tới thư mục Drive chứa chúng, giữ nguyên tên ZIP. Notebook chỉ lấy **5.954 NPY (~12,81 GB)** theo manifest. Nếu đã có NPY, dùng `EXISTING_DATA_ROOT`.

Dữ liệu stage vào `/content`; checkpoint, config, log và biểu đồ lưu trên Drive. Run có checkpoint phải chọn resume rõ ràng. Mặc định thử 1 epoch rồi resume tới 20; không đổi loss/backbone/sampler trong khi resume.

A2/A3/A4 dùng cùng MULTI173, PK sampler và ngân sách batch. Mặc định P4K2/batch8/244 batches mỗi epoch; nếu profile không đủ VRAM, đổi **cả ba** sang P2K2/batch4/488 batches trước khi chạy. FULL317 giữ batch4/shuffle cho A1/B1/B2.

Chọn `best.pt` chỉ bằng **Rank-1 validation**. Test được theo dõi mỗi epoch theo yêu cầu, không dùng chọn cấu hình/checkpoint. Train objective loss và gallery diagnostic loss khác định nghĩa; không trừ chúng để kết luận overfit. Một seed là sàng lọc; chưa kết luận ưu thế từ gain nhỏ.

Nguồn: [ArcFace](https://arxiv.org/abs/1801.07698), [FaceNet](https://arxiv.org/abs/1503.03832), [SupCon](https://arxiv.org/abs/2004.11362).
'''
    notebook.cells[1].source = f'''from pathlib import Path
import json, os, sys, subprocess, hashlib, zipfile, stat, time, csv
from google.colab import drive
drive.mount('/content/drive')

EXPERIMENT_ID = {entry['experiment_id']!r}
CLOUD_FILES = Path('/content/drive/MyDrive/cloud')
PROJECT_ROOT = Path('/content/faceid_october')
RUN_ROOT = Path('/content/drive/MyDrive/DATN/runs/experiments/{entry['run_dir']}')
EXISTING_DATA_ROOT = None
ORIGINAL_ARCHIVES_ROOT = None
RESUME_CHECKPOINT = None
TRAIN_EPOCHS = 20
BATCH_SIZE = {config['batch_size']}
PK_IDENTITIES = 4
PK_SESSIONS = 2
BATCHES_PER_EPOCH = {config['batches_per_epoch']!r}
NUM_WORKERS = 0
STOP_AFTER_EPOCHS = 1
VERIFY_SAMPLE_HASHES = True
MONITOR_TEST = True
# Dùng ZIP gốc: ORIGINAL_ARCHIVES_ROOT=Path('/content/drive/MyDrive/Photometric_DB_Full_zips').
# Sau 1 epoch thành công: RESUME_CHECKPOINT=RUN_ROOT/'last.pt', STOP_AFTER_EPOCHS=None.
# Fallback A2/A3/A4 cùng nhau: BATCH_SIZE=4, PK_IDENTITIES=2, BATCHES_PER_EPOCH=488.
'''
    for cell in notebook.cells:
        if cell.cell_type == "code" and "def extract_checked" in cell.source:
            cell.source = embedded_bootstrap_source(runtime_bundle)
            cell.metadata["cellView"] = "form"
            cell.source = "#@title Nạp mã và cấu hình đã đồng bộ\n" + cell.source
        elif cell.cell_type == "code" and 'config = json.loads((TRAINING_ROOT / "configs/fusion_convnext_tiny.json")' in cell.source:
            cell.source = RUNTIME_CONFIG
        elif cell.cell_type == "code" and "import matplotlib.pyplot as plt" in cell.source:
            cell.source = PLOTS
        elif cell.cell_type == "code" and '"-m", "faceid.evaluate"' in cell.source:
            cell.source = END_EVALUATION
        elif cell.cell_type == "markdown" and "Loss train dùng classifier" in cell.source:
            cell.source = """## Đánh giá và biểu đồ

Train loss dùng objective của run: classifier CE/ArcFace hoặc metric Triplet/SupCon. Validation/test đều dùng cùng cosine retrieval và **gallery ArcFace diagnostic loss** với s=64,m=0.5; đây không phải training loss trên các danh tính mới. Biểu đồ tách train objective khỏi gallery loss. Không báo classifier accuracy cho Triplet/SupCon.

Cell dưới đánh giá best.pt trên cả validation và test; bảng tổng hợp sẽ lấy test tại đúng epoch được validation chọn. Learning curves và profile giúp theo dõi chất lượng cùng chi phí."""
        elif cell.cell_type == "markdown" and "Đo full fine-tune" in cell.source:
            cell.source = """## Profile và huấn luyện

Profiler dùng đúng objective và sampler trên model tạm, full fine-tune; không lưu weights profile. Ghi VRAM/thời gian nhưng estimate compute không gồm toàn bộ I/O/evaluation/checkpoint. Chạy profile trước run chính; đọc loss diagnostics của Triplet/SupCon để kiểm tra batch hợp lệ."""
        elif cell.cell_type == "markdown" and "## Tiếp tục huấn luyện" in cell.source:
            cell.source = """## Tiếp tục cùng thực nghiệm

Giữ cùng config, seed, ngân sách 20 epoch, sampler và manifest. Sau kiểm tra một epoch, đặt `RESUME_CHECKPOINT=RUN_ROOT/'last.pt'`, `STOP_AFTER_EPOCHS=None`, chạy lại cell cấu hình và train. Giữ cả last.pt và best.pt, xem traceback ở logs/train.log. Run lỗi chưa tạo kết quả chất lượng.

Mở `00_Compare_Experiments.ipynb` để tổng hợp các run trên Drive. Không xếp hạng chung FULL317 và MULTI173 như thể chỉ thay loss."""
    notebook.metadata["colab"]["name"] = entry["notebook"]
    notebook.metadata["experiment_id"] = entry["experiment_id"]
    notebook.metadata["faceid_runtime_sha256"] = runtime_bundle["sha256"]
    validate_notebook(notebook)
    return notebook


def make_comparison_notebook(runtime_bundle=None):
    if runtime_bundle is None:
        from tools.runtime_bundle import build_runtime_bundle
        runtime_bundle = build_runtime_bundle()
    template = make_notebook()
    bootstrap = next(cell.source for cell in template.cells if cell.cell_type == "code" and "def extract_checked" in cell.source)
    bootstrap = embedded_bootstrap_source(runtime_bundle, comparison=True)
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell("""# Theo dõi sáu thực nghiệm và baseline cross-entropy

Notebook này **không huấn luyện**, không cần GPU hoặc giải nén data shards. Đọc log từ Drive, giữ số chưa đo ở trạng thái pending, chọn epoch bằng validation Rank-1 và báo test tại cùng epoch. FULL317 và MULTI173 có bảng/đồ thị riêng. Xuất CSV/JSON/Markdown và PNG/PDF vào SUMMARY_ROOT. B0 là dữ liệu lịch sử, không thêm lượt CE thứ bảy.

Thứ tự: A1 → A2 → A3 → A4 → B1 → B2 (ưu tiên cuối). Sau mỗi run, chạy lại notebook này. Không so trị số train loss giữa các objectives, không chọn theo test."""),
        nbformat.v4.new_code_cell("""from pathlib import Path
import json, os, sys, subprocess, hashlib, zipfile, stat, csv
from google.colab import drive
drive.mount('/content/drive')
CLOUD_FILES = Path('/content/drive/MyDrive/cloud')
PROJECT_ROOT = Path('/content/faceid_experiment_summary')
RUNS_ROOT = Path('/content/drive/MyDrive/DATN/runs/experiments')
SUMMARY_ROOT = Path('/content/drive/MyDrive/DATN/experiment_summary')
"""),
        nbformat.v4.new_code_cell(bootstrap),
        nbformat.v4.new_code_cell("""CATALOG_PATH = TRAINING_ROOT / 'configs/experiments/catalog.json'
run_logged([sys.executable, '-u', '-m', 'tools.compare_experiments', '--catalog', str(CATALOG_PATH),
            '--runs-root', str(RUNS_ROOT), '--output', str(SUMMARY_ROOT)],
           SUMMARY_ROOT / 'logs/comparison.log', cwd=TRAINING_ROOT)
"""),
        nbformat.v4.new_code_cell("""import pandas as pd
from IPython.display import display, Markdown, Image
table = pd.read_csv(SUMMARY_ROOT / 'comparison.csv')
for group in ('FULL317', 'MULTI173'):
    display(Markdown(f'### {group}'))
    display(table[table['group'] == group])
display(Markdown((SUMMARY_ROOT / 'comparison.md').read_text()))
for path in sorted(SUMMARY_ROOT.glob('*.png')):
    display(Image(filename=str(path)))
print('Exported comparison:', SUMMARY_ROOT)
"""),
    ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "colab": {"name": "00_Compare_Experiments.ipynb", "provenance": []}})
    notebook.metadata["faceid_runtime_sha256"] = runtime_bundle["sha256"]
    notebook.cells[2].metadata["cellView"] = "form"
    notebook.cells[2].source = "#@title Nạp mã tổng hợp đã đồng bộ\n" + notebook.cells[2].source
    validate_notebook(notebook)
    return notebook


def validate_notebook(notebook):
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"experiment_cell_{index}", "exec")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite-generated", action="store_true", help="Explicitly regenerate clean experiment notebooks")
    args = parser.parse_args()
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    notebook_paths = [NOTEBOOKS / f"{identity}_{suffix}_Colab.ipynb" for identity, suffix, *_ in EXPERIMENTS]
    notebook_paths.append(NOTEBOOKS / "00_Compare_Experiments.ipynb")
    if not args.overwrite_generated and any(path.exists() for path in notebook_paths):
        raise FileExistsError("Experiment notebooks exist; use --overwrite-generated only for deliberate regeneration")
    for path in notebook_paths:
        if path.exists():
            current = nbformat.read(path, as_version=4)
            if any(cell.get("outputs") or cell.get("execution_count") is not None for cell in current.cells if cell.cell_type == "code"):
                raise ValueError(f"Preserve executed notebook evidence; refuse overwrite: {path}")
    prepare_assets()
    catalog = build_catalog()
    from tools.runtime_bundle import build_runtime_bundle
    runtime_bundle = build_runtime_bundle()
    for entry in catalog["experiments"]:
        nbformat.write(make_experiment_notebook(entry, runtime_bundle), NOTEBOOKS / entry["notebook"])
    nbformat.write(make_comparison_notebook(runtime_bundle), NOTEBOOKS / "00_Compare_Experiments.ipynb")
    print(json.dumps({"catalog": str(CONFIGS / "catalog.json"), "new_training_notebooks": 6,
                      "comparison_notebooks": 1, "training_performed": False}, indent=2))


if __name__ == "__main__":
    main()
