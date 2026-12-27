"""Generate the Colab notebook while preserving literal user configuration."""
from __future__ import annotations
import ast
from pathlib import Path, PurePosixPath
import nbformat

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/Train_2D_3D_ArcFace_Colab.ipynb"
DEFAULTS = {
    "CLOUD_FILES": "/content/drive/MyDrive/cloud",
    "PROJECT_ROOT": "/content/faceid_october",
    "RUN_ROOT": "/content/drive/MyDrive/DATN/runs/fusion_convnext_tiny_arcface",
    "EXISTING_DATA_ROOT": None, "ORIGINAL_ARCHIVES_ROOT": None, "RESUME_CHECKPOINT": None,
    "TRAIN_EPOCHS": 20, "BATCH_SIZE": 4, "NUM_WORKERS": 0,
    "STOP_AFTER_EPOCHS": 1, "VERIFY_SAMPLE_HASHES": True,
    "LOSS_TYPE": "arcface", "ARCFACE_SCALE": 64.0, "ARCFACE_MARGIN": 0.5,
    "MONITOR_TEST": True,
}

def _literal(node, values):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Path" and len(node.args) == 1 and not node.keywords:
        return str(_literal(node.args[0], values))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return str(PurePosixPath(_literal(node.left, values)) / _literal(node.right, values))
    if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq):
        condition = _literal(node.test.left, values) == _literal(node.test.comparators[0], values)
        return _literal(node.body if condition else node.orelse, values)
    raise ValueError("Configuration is not a supported literal expression")

def read_settings(notebook):
    values = {**DEFAULTS, "PLATFORM": "colab"}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        try:
            body = ast.parse(cell.source).body
        except SyntaxError:
            continue
        for node in body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                continue
            key = node.targets[0].id
            if key not in values:
                continue
            try:
                values[key] = _literal(node.value, values)
            except ValueError:
                continue
    return {key: values[key] for key in DEFAULTS}

def make_notebook(settings=None, metadata=None):
    settings = {**DEFAULTS, **(settings or {})}
    lines = ["from pathlib import Path", "import json, os, sys, subprocess, hashlib, zipfile, stat, time, csv",
             "from google.colab import drive", "drive.mount('/content/drive')", "",
             "# Giữ đường dẫn Drive nơi đã upload bundle."]
    for key, value in settings.items():
        expression = f"Path({value!r})" if key.endswith("ROOT") or key in {"CLOUD_FILES", "RESUME_CHECKPOINT"} else repr(value)
        if value is None:
            expression = "None"
        lines.append(f"{key} = {expression}")
    lines += ["", "# Dùng 42 ZIP gốc: ORIGINAL_ARCHIVES_ROOT=Path('/content/drive/MyDrive/Photometric_DB_Full_zips').",
              "# Thư mục NPY đã có: EXISTING_DATA_ROOT=Path('.../Photometric_DB_Full'); giữ ORIGINAL_ARCHIVES_ROOT=None.",
              "# STOP_AFTER_EPOCHS=1 kiểm tra sửa lỗi; None chạy tới hết lịch 20 epoch.",
              "# Sau lượt kiểm tra: RESUME_CHECKPOINT=RUN_ROOT/'last.pt', STOP_AFTER_EPOCHS=None.",
              "print('Colab', CLOUD_FILES, RUN_ROOT)"]
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [
        md("""# Nhận diện kết hợp albedo 2D + normal map 3D — ArcFace trên Colab

Hai nhánh ConvNeXt Tiny → nối feature → embedding 256 → ArcFace (scale 64, margin 0,5 radian). Validation và test chứa người mới; nhận diện bằng cosine với gallery.

Đặt `faceid_october_code.zip` và `bundle_inventory.json` trong `CLOUD_FILES` trên Drive. Có thể upload **42 ZIP gốc, giữ nguyên tên** vào một thư mục Drive và đặt `ORIGINAL_ARCHIVES_ROOT` trỏ tới thư mục đó; không cần sáu data shard trong chế độ này. Notebook chỉ lấy **5.954 NPY (~12,81 GB)** theo manifest vào `/content`, kiểm tra CRC/SHA256 và dùng lại tệp đã kiểm tra khi chạy lại. Không chép 84,68 GB ZIP vào ổ runtime.

Nếu đã upload sáu data shard, giữ `ORIGINAL_ARCHIVES_ROOT=None` để dùng như trước. Nếu đã có thư mục NPY trên Colab, đặt `EXISTING_DATA_ROOT`; không giải nén lại. Checkpoint và log lưu trên Drive.

Đây là run ArcFace mới, mặc định lưu ở `fusion_convnext_tiny_arcface`, khởi tạo backbone ImageNet; không resume checkpoint cross-entropy. Notebook `Train_2D_3D_Colab.ipynb` và kết quả cross-entropy cũ được giữ làm bằng chứng đối chiếu.

Mặc định kiểm tra một epoch bằng `STOP_AFTER_EPOCHS=1`, vẫn giữ lịch 20 epoch. Khi thành công, đặt `RESUME_CHECKPOINT=RUN_ROOT/'last.pt'`, `STOP_AFTER_EPOCHS=None` rồi chạy lại từ cell cấu hình huấn luyện. Log stdout/stderr đầy đủ được lưu ở `RUN_ROOT/logs`.

`MONITOR_TEST=True` ghi loss và Rank-1/Rank-5 của validation/test mỗi epoch. `best.pt` vẫn chỉ được chọn bằng Rank-1 validation. Test được theo dõi nên không còn là tập kiểm chứng mù; cần tập kiểm chứng độc lập nếu tiếp tục điều chỉnh theo kết quả test.

Nguồn: [Colab FAQ](https://research.google.com/colaboratory/faq.html), [ConvNeXt Tiny](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html), [PyTorch AMP](https://docs.pytorch.org/docs/2.11/notes/amp_examples.html)."""),
        code("\n".join(lines) + "\n"),
        code('''def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def extract_checked(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            name = item.filename
            target = (destination / name).resolve()
            if "\\\\" in name or ":" in name or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Unsafe ZIP member: {name}")
            if not target.is_relative_to(destination) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"Unsafe ZIP member: {name}")
        bundle.extractall(destination)

inventory_path = CLOUD_FILES / "bundle_inventory.json"
inventory = json.loads(inventory_path.read_text())
archive = CLOUD_FILES / inventory["code"]["path"]
if sha256(archive) != inventory["code"]["sha256"]:
    raise ValueError("Code archive hash mismatch: cần upload code ZIP và inventory cùng phiên bản")
extract_checked(archive, PROJECT_ROOT)
TRAINING_ROOT = PROJECT_ROOT / "training"
PROTOCOL_ROOT = PROJECT_ROOT / "artifacts/week1/protocol"
os.chdir(TRAINING_ROOT)
sys.path.insert(0, str(TRAINING_ROOT))
from faceid.runtime import run_logged, data_signature
print("Code extracted:", TRAINING_ROOT)
'''),
        code('''import torch, torchvision, numpy, PIL
if not torch.cuda.is_available():
    raise RuntimeError("Chọn Runtime > Change runtime type > GPU rồi chạy lại notebook")
from torchvision.models import convnext_tiny
print({"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
       "GPU": torch.cuda.get_device_name(0), "VRAM_GiB": torch.cuda.get_device_properties(0).total_memory / 1024**3})
'''),
        code('''marker = None
data_digest = data_signature(inventory)
if EXISTING_DATA_ROOT is not None and ORIGINAL_ARCHIVES_ROOT is not None:
    raise ValueError("Chỉ chọn EXISTING_DATA_ROOT hoặc ORIGINAL_ARCHIVES_ROOT")
if EXISTING_DATA_ROOT is not None:
    DATA_ROOT = Path(EXISTING_DATA_ROOT).resolve()
elif ORIGINAL_ARCHIVES_ROOT is not None:
    summary_path = PROTOCOL_ROOT / "summary.json"
    if sha256(summary_path) != inventory["protocol_summary_sha256"]:
        raise ValueError("Protocol summary hash mismatch")
    locked_protocol = json.loads(summary_path.read_text())
    for name, expected in locked_protocol["manifest_sha256"].items():
        if sha256(PROTOCOL_ROOT / name) != expected:
            raise ValueError(f"Manifest changed: {name}")
    from faceid.original_archives import stage_protocol_inputs
    staging_report = stage_protocol_inputs(
        ORIGINAL_ARCHIVES_ROOT, PROJECT_ROOT / "datasets",
        [PROTOCOL_ROOT / name for name in ("train.csv", "validation_gallery.csv", "validation_probe.csv",
                                          "test_gallery.csv", "test_probe.csv")],
    )
    DATA_ROOT = Path(staging_report["data_root"])
    (PROJECT_ROOT / "original_zip_staging_report.json").write_text(json.dumps(staging_report, indent=2))
    print(json.dumps(staging_report, indent=2))
else:
    shards = inventory.get("data", {}).get("shards", [])
    if not shards:
        raise ValueError("Cần data shards, ORIGINAL_ARCHIVES_ROOT hoặc EXISTING_DATA_ROOT")
    data_destination = PROJECT_ROOT / "datasets"
    DATA_ROOT = data_destination / "Photometric_DB_Full"
    marker = data_destination / "bundle_extracted.sha256"
    expected_paths = set()
    for name in ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv"):
        with (PROTOCOL_ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                expected_paths.update(row[field] for field in ("normal_path", "albedo_path"))
    staged_complete = DATA_ROOT.is_dir() and all((DATA_ROOT / relative).is_file() for relative in expected_paths)
    if not staged_complete:
        for item in shards:
            shard = CLOUD_FILES / item["path"]
            if sha256(shard) != item["sha256"]:
                raise ValueError(f"Hash mismatch: {shard}")
            extract_checked(shard, data_destination)
            print("Extracted", shard.name, flush=True)
    else:
        print("Đã có đủ tệp NPY; kiểm tra hash ở cell tiếp, không giải nén lại khi chỉ đổi code.")
if not DATA_ROOT.is_dir():
    raise FileNotFoundError(DATA_ROOT)
print("Dataset:", DATA_ROOT)
'''),
        code('''summary_path = PROTOCOL_ROOT / "summary.json"
if sha256(summary_path) != inventory["protocol_summary_sha256"]:
    raise ValueError("Protocol summary hash mismatch")
protocol_summary = json.loads(summary_path.read_text())
seen_paths = set()
input_manifests = {"train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv"}
for name, expected in protocol_summary["manifest_sha256"].items():
    path = PROTOCOL_ROOT / name
    if sha256(path) != expected:
        raise ValueError(f"Manifest changed: {name}")
    if name not in input_manifests:
        continue
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for field in ("normal", "albedo"):
                relative = row[field + "_path"]
                if relative in seen_paths:
                    continue
                seen_paths.add(relative)
                sample = (DATA_ROOT / relative).resolve()
                if not sample.is_relative_to(DATA_ROOT.resolve()) or not sample.is_file():
                    raise FileNotFoundError(sample)
                if VERIFY_SAMPLE_HASHES and sha256(sample) != row[field + "_sha256"]:
                    raise ValueError(f"Input changed: {relative}. Kiểm tra tệp NPY và nguồn ZIP trước khi chạy.")
if marker is not None and VERIFY_SAMPLE_HASHES:
    marker.write_text(data_digest)
print("Protocol:", protocol_summary["partition_counts"])
print("Verified input files:", len(seen_paths))
'''),
        code('''config = json.loads((TRAINING_ROOT / "configs/fusion_convnext_tiny.json").read_text())
config.update({"data_root": str(DATA_ROOT), "output_dir": str(RUN_ROOT), "epochs": TRAIN_EPOCHS,
               "batch_size": BATCH_SIZE, "workers": NUM_WORKERS, "device": "cuda",
               "loss_type": LOSS_TYPE, "arcface_scale": ARCFACE_SCALE,
               "arcface_margin": ARCFACE_MARGIN, "monitor_test": MONITOR_TEST})
for field, name in [("train_manifest", "train.csv"), ("validation_gallery_manifest", "validation_gallery.csv"),
                    ("validation_probe_manifest", "validation_probe.csv"),
                    ("test_gallery_manifest", "test_gallery.csv"), ("test_probe_manifest", "test_probe.csv")]:
    config[field] = str(PROTOCOL_ROOT / name)
RUN_ROOT.mkdir(parents=True, exist_ok=True)
if (RUN_ROOT / "last.pt").exists() and RESUME_CHECKPOINT is None:
    raise ValueError("Run đã có last.pt. Đặt RESUME_CHECKPOINT=RUN_ROOT/'last.pt' để tiếp tục, hoặc dùng RUN_ROOT mới.")
if RESUME_CHECKPOINT is not None and not Path(RESUME_CHECKPOINT).is_file():
    raise FileNotFoundError(f"Checkpoint không tồn tại: {RESUME_CHECKPOINT}")
if RESUME_CHECKPOINT is not None and not Path(RESUME_CHECKPOINT).with_name("best.pt").is_file():
    raise FileNotFoundError("Cần best.pt bên cạnh last.pt để bảo toàn model được chọn trên validation")
CONFIG_PATH = TRAINING_ROOT / "configs/runtime_fusion.json"
CONFIG_PATH.write_text(json.dumps(config, indent=2))
print(json.dumps(config, indent=2))
'''),
        md("""## Đo GPU và chạy thử

Đo full fine-tune trên model dùng một lần với logits ArcFace có nhãn; ước lượng chưa gồm I/O, validation/test và ghi checkpoint. Pretrained cần Internet hoặc cache. `NUM_WORKERS=0` giúp traceback nạp dữ liệu xuất trực tiếp khi kiểm tra Colab.

AMP dùng GradScaler bỏ bước overflow và giảm scale để phục hồi; mã vẫn dừng nếu loss không hữu hạn hoặc cả epoch không có bước cập nhật. Log và số bước bỏ qua được ghi rõ."""),
        code('''run_logged([sys.executable, "-u", "-m", "tools.profile_gpu", "--config", str(CONFIG_PATH),
            "--steps", "5", "--output", str(RUN_ROOT / "gpu_profile.json")],
           RUN_ROOT / "logs/profile.log", cwd=TRAINING_ROOT)
print(json.loads((RUN_ROOT / "gpu_profile.json").read_text()))
'''),
        code('''command = [sys.executable, "-u", "-m", "faceid.train", "--config", str(CONFIG_PATH)]
if RESUME_CHECKPOINT is not None:
    command += ["--resume", str(RESUME_CHECKPOINT)]
if STOP_AFTER_EPOCHS is not None:
    command += ["--stop-after-epochs", str(STOP_AFTER_EPOCHS)]
run_logged(command, RUN_ROOT / "logs/train.log", cwd=TRAINING_ROOT)
print("Kết quả:", RUN_ROOT)
print(json.loads((RUN_ROOT / "run_report.json").read_text()))
'''),
        md("""## Loss và đánh giá checkpoint tốt nhất

Loss train dùng classifier ArcFace của 317 danh tính train. Loss validation/test dùng các danh tính gallery riêng của mỗi tập làm lớp: lấy cosine lớn nhất trên các template của mỗi ID rồi áp dụng ArcFace cho lớp đúng. Gallery không được học/cập nhật. Đây là loss chẩn đoán cho người chưa thấy, không phải loss từ classifier train; không so sánh trực tiếp trị số train với validation/test vì khác lớp và số ứng viên (35/68).

Cell dưới đánh giá `best.pt` trên cả validation và test, sau đó vẽ đường loss qua từng epoch. Không dùng loss test để chọn checkpoint."""),
        code('''for split in ("validation", "test"):
    output = RUN_ROOT / f"{split}_metrics.json"
    run_logged([sys.executable, "-u", "-m", "faceid.evaluate", "--checkpoint", str(RUN_ROOT / "best.pt"),
                "--split", split, "--gallery", str(PROTOCOL_ROOT / f"{split}_gallery.csv"),
                "--probe", str(PROTOCOL_ROOT / f"{split}_probe.csv"), "--data-root", str(DATA_ROOT),
                "--device", "cuda", "--output", str(output)],
               RUN_ROOT / f"logs/{split}.log", cwd=TRAINING_ROOT)
    report = json.loads(output.read_text())
    ranking = report["closed_set"]
    print({"split": split, "loss": report["loss"], "loss_type": report["loss_type"],
           "rank1": ranking["rank1"], "rank5": ranking["rank5"]})
'''),
        code('''import matplotlib.pyplot as plt

history = [json.loads(line) for line in (RUN_ROOT / "metrics.jsonl").read_text().splitlines() if line.strip()]
epochs = [row["epoch"] for row in history]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train classifier ArcFace")
axes[0].set_title("Train: classifier identities")
for split in ("validation", "test"):
    points = [(row["epoch"], row[f"{split}_loss"]) for row in history if row.get(f"{split}_loss") is not None]
    if points:
        axes[1].plot([epoch for epoch, _ in points], [loss for _, loss in points],
                     label=f"{split.title()} gallery ArcFace")
axes[1].set_title("Validation/test: unseen gallery identities")
for axis in axes:
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss (cross-entropy of ArcFace logits)")
    axis.grid(alpha=0.3)
    if axis.lines:
        axis.legend()
fig.suptitle("Train and gallery losses use different class sets; values are not directly comparable")
fig.tight_layout()
plt.show()
'''),
        md("""## Tiếp tục huấn luyện và đọc lỗi

Sau một epoch thành công, giữ `TRAIN_EPOCHS=20`, `BATCH_SIZE`, `LOSS_TYPE`, `ARCFACE_SCALE`, `ARCFACE_MARGIN`, `MONITOR_TEST` và các siêu tham số; đặt `RESUME_CHECKPOINT=RUN_ROOT/'last.pt'`, `STOP_AFTER_EPOCHS=None`, chạy lại cell cấu hình và train. Chỉ resume trong cùng run ArcFace; không đổi số epoch vì sẽ đổi lịch learning rate.

Khi lỗi, traceback xuất ngay trong cell và ở `RUN_ROOT/logs/train.log` trên Drive. Có log tiến độ trong `training_events.jsonl`. Giữ `last.pt` và `best.pt`; không xóa checkpoint để chạy lại. Nếu kernel bị ngắt, mount Drive và staging dữ liệu lại, rồi tiếp tục từ checkpoint của epoch đã hoàn thành.

Test được theo dõi mỗi epoch; model được chọn bằng Rank-1 validation. Albedo đang là ảnh phản xạ; normal mask chỉ mô tả vector hợp lệ, chưa phải segmentation hay calibration camera."""),
    ]
    notebook.metadata = metadata or {"colab": {"provenance": []}, "accelerator": "GPU"}
    notebook.metadata.setdefault("kernelspec", {"display_name": "Python 3", "language": "python", "name": "python3"})
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook_cell_{index}", "exec")
    return notebook

def main():
    source = nbformat.read(NOTEBOOK, as_version=4) if NOTEBOOK.exists() else None
    notebook = make_notebook(read_settings(source) if source else None, dict(source.metadata) if source else None)
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, NOTEBOOK)
    print(NOTEBOOK)

if __name__ == "__main__":
    main()
