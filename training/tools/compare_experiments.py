"""Summarize measured runs; select by validation and compare matched controls."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

CONTROL_KEYS = ("modality", "image_size", "embedding_dim", "pretrained", "seed", "epochs",
                "freeze_epochs", "backbone_lr", "head_lr", "weight_decay", "batch_size",
                "sampler_type", "pk_identities", "pk_sessions", "batches_per_epoch", "amp",
                "monitor_test", "arcface_scale", "arcface_margin", "selection_metric",
                "identity_balance_capture_dates", "pk_prefer_cross_day", "coverage_batch_size",
                "pair_identities", "mixed_prefer_cross_day", "metric_loss_weight", "metric_cross_day_only")
MANIFEST_KEYS = ("train_manifest", "validation_gallery_manifest", "validation_probe_manifest")
TEST_MANIFEST_KEYS = ("test_gallery_manifest", "test_probe_manifest")
CONTROL_DEFAULTS = {"monitor_test": False, "arcface_scale": 64.0, "arcface_margin": 0.5,
                    "selection_metric": "validation.closed_set.rank1",
                    "identity_balance_capture_dates": False, "pk_prefer_cross_day": False,
                    "coverage_batch_size": 2, "pair_identities": 1, "mixed_prefer_cross_day": True,
                    "metric_loss_weight": .1, "metric_cross_day_only": True}


def selected_metric_score(record, metric="validation.closed_set.rank1"):
    """Read an explicit validation metric without importing the GPU training stack."""
    allowed = {f"validation.{kind}.{score}" for kind in ("closed_set", "cross_day_closed_set")
               for score in ("rank1", "macro_rank1")}
    if metric not in allowed:
        raise ValueError(f"Unsupported validation selection_metric: {metric}")
    value = record
    for part in metric.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    if not _finite_number(value) or not 0 <= value <= 1:
        raise ValueError(f"Missing or invalid {metric} in epoch {record.get('epoch')}")
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def read_history(path):
    if not path.is_file():
        return [], []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    history, notes = [], []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"Corrupt completed metric record in {path}, line {index + 1}")
            notes.append("Ignored incomplete final JSON line; run may have been interrupted")
            break
        rank1 = row["validation"]["closed_set"]["rank1"]
        if isinstance(rank1, bool) or not isinstance(rank1, (int, float)) or not math.isfinite(rank1) or not 0 <= rank1 <= 1:
            raise ValueError(f"Invalid validation Rank-1 in {path}")
        if row.get("raw_epoch_record_available") is False:
            notes.append(f"Epoch {row['epoch']} reconstructed from available evidence; raw epoch record unavailable; missing measurements remain unknown")
        history.append(row)
    epochs = [row["epoch"] for row in history]
    if epochs != list(range(1, len(history) + 1)):
        raise ValueError(f"Incomplete or duplicated epoch history in {path}; resume with committed checkpoint history")
    return history, notes


def _finite_values(history, key):
    return [row[key] for row in history if _finite_number(row.get(key))]


def _finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _measurement_total(history, key, report, report_keys=()):
    """Distinguish a measured total from the subtotal of available epoch fields."""
    values = _finite_values(history, key)
    subtotal = sum(values) if values else None
    if history and len(values) == len(history):
        return subtotal, subtotal, len(values), "epoch_records"
    # A stale report from an earlier invocation cannot describe a longer log.
    if history and report.get("epochs_completed") == len(history):
        for report_key in report_keys:
            if _finite_number(report.get(report_key)):
                return report[report_key], subtotal, len(values), "run_report"
    return None, subtotal, len(values), None


def _rank(report, kind, metric):
    return (report or {}).get(kind, {}).get(metric)


def summarize_run(entry, runs_root):
    root = runs_root / entry["run_dir"]
    config = read_json(root / "resolved_config.json") or read_json(root / "runtime_config.json")
    report = read_json(root / "run_report.json")
    profile = read_json(root / "gpu_profile.json")
    history, notes = read_history(root / "metrics.jsonl")
    # Report may be from an earlier invocation while a resume is running; live
    # log history decides status, and completion requires the configured budget.
    complete = bool(history) and len(history) == config.get("epochs")
    status = "complete" if complete else "partial" if history else "profile_only" if profile else "pending"
    pipeline_only = config.get("model") == "tiny_conv" or report.get("pipeline_only", False)
    if pipeline_only:
        status = "pipeline_check"
    mismatch = [key for key in ("model", "loss_type") if config and config.get(key) != entry[key]]
    if config and config.get("train_group") != entry["group"]:
        mismatch.append("train_group")
    if mismatch:
        notes.append("Catalog configuration differs: " + ", ".join(mismatch))
    reconstructed = [record["epoch"] for record in history if record.get("raw_epoch_record_available") is False]
    optimizer = _measurement_total(history, "optimizer_steps", report, ("optimizer_steps_total",))
    skipped = _measurement_total(history, "amp_skipped_steps", report, ("amp_skipped_steps_total",))
    samples = _measurement_total(history, "train_samples", report,
                                 ("train_sample_presentations_total", "train_samples_total"))
    epoch_times = _measurement_total(history, "epoch_wall_seconds", report, ("epoch_wall_seconds_total",))
    train_times = _measurement_total(history, "train_wall_seconds", report, ("train_wall_seconds_total",))
    row = {"experiment_id": entry["experiment_id"], "group": entry["group"],
           "model": config.get("model", entry["model"]), "loss_type": config.get("loss_type", entry["loss_type"]),
           "run_status": status, "epochs_completed": len(history), "comparison_id": entry["comparison_id"],
           "best_epoch": None, "val_rank1": None, "val_cross_day_rank1": None, "val_rank5": None,
           "selection_metric": config.get("selection_metric", "validation.closed_set.rank1"),
           "selection_score": None, "val_macro_rank1": None, "val_cross_day_macro_rank1": None,
           "test_macro_rank1": None, "test_cross_day_macro_rank1": None,
           "val_cross_day_rank5": None, "test_rank1": None, "test_cross_day_rank1": None, "test_rank5": None,
           "train_objective_loss": None, "val_gallery_arcface_loss": None, "test_gallery_arcface_loss": None,
           "seed": config.get("seed"), "batch_size": config.get("batch_size"),
           "sampler_type": config.get("sampler_type"), "batches_per_epoch": config.get("batches_per_epoch"),
           "monitor_test": config.get("monitor_test", False),
           "optimizer_steps_total": optimizer[0], "optimizer_steps_known_subtotal": optimizer[1],
           "optimizer_steps_recorded_epochs": optimizer[2], "optimizer_steps_total_source": optimizer[3],
           "amp_skipped_steps_total": skipped[0], "amp_skipped_steps_known_subtotal": skipped[1],
           "amp_skipped_steps_recorded_epochs": skipped[2], "amp_skipped_steps_total_source": skipped[3],
           "train_sample_presentations_total": samples[0], "train_sample_presentations_known_subtotal": samples[1],
           "train_sample_presentations_recorded_epochs": samples[2], "train_sample_presentations_total_source": samples[3],
           "total_epoch_wall_seconds": epoch_times[0], "epoch_wall_seconds_known_subtotal": epoch_times[1],
           "epoch_wall_seconds_recorded_epochs": epoch_times[2], "epoch_wall_seconds_total_source": epoch_times[3],
           "total_train_wall_seconds": train_times[0], "train_wall_seconds_known_subtotal": train_times[1],
           "train_wall_seconds_recorded_epochs": train_times[2], "train_wall_seconds_total_source": train_times[3],
           "reconstructed_epochs": reconstructed, "reported_epochs_completed": report.get("epochs_completed"),
           "measurement_provenance": "partially_reconstructed" if reconstructed else "epoch_records" if history else "unmeasured",
           "mean_train_samples_per_second": None,
           "peak_cuda_allocated_bytes": report.get("peak_cuda_allocated_bytes", profile.get("peak_gpu_allocated_bytes")),
           "parameters": report.get("parameters", profile.get("parameters")),
           "gpu_name": profile.get("device_name"), "run_dir": str(root),
           "catalog_variant": bool(mismatch), "pipeline_only": pipeline_only, "notes": "; ".join(notes)}
    if history:
        best = max(history, key=lambda item: selected_metric_score(item, row["selection_metric"]))
        row.update(best_epoch=best["epoch"], val_rank1=_rank(best["validation"], "closed_set", "rank1"),
                   selection_score=selected_metric_score(best, row["selection_metric"]),
                   val_macro_rank1=_rank(best["validation"], "closed_set", "macro_rank1"),
                   val_cross_day_macro_rank1=_rank(best["validation"], "cross_day_closed_set", "macro_rank1"),
                   test_macro_rank1=_rank(best.get("test"), "closed_set", "macro_rank1"),
                   test_cross_day_macro_rank1=_rank(best.get("test"), "cross_day_closed_set", "macro_rank1"),
                   val_rank5=_rank(best["validation"], "closed_set", "rank5"),
                   val_cross_day_rank1=_rank(best["validation"], "cross_day_closed_set", "rank1"),
                   val_cross_day_rank5=_rank(best["validation"], "cross_day_closed_set", "rank5"),
                   test_rank1=_rank(best.get("test"), "closed_set", "rank1"),
                   test_rank5=_rank(best.get("test"), "closed_set", "rank5"),
                   test_cross_day_rank1=_rank(best.get("test"), "cross_day_closed_set", "rank1"),
                   train_objective_loss=best.get("train_loss"), val_gallery_arcface_loss=best.get("validation_loss"),
                   test_gallery_arcface_loss=best.get("test_loss"))
        if samples[0] is not None and train_times[0] is not None and train_times[0] > 0:
            row["mean_train_samples_per_second"] = samples[0] / train_times[0]
        peaks = _finite_values(history, "peak_cuda_allocated_bytes")
        if peaks:
            if _finite_number(row["peak_cuda_allocated_bytes"]):
                peaks.append(row["peak_cuda_allocated_bytes"])
            row["peak_cuda_allocated_bytes"] = max(peaks)
        if row["batches_per_epoch"] is None:
            row["batches_per_epoch"] = history[-1].get("batches_per_epoch")
    return {"row": row, "config": config, "history": history, "report": report}


def historical_baseline(baseline, catalog_root):
    summary = read_json((catalog_root / baseline["summary_json"]).resolve())
    with (catalog_root / baseline["epochs_csv"]).resolve().open(encoding="utf-8-sig", newline="") as stream:
        epochs = list(csv.DictReader(stream))
    history = []
    for item in epochs:
        def number(key):
            return float(item[key]) if item.get(key) else None
        history.append({"epoch": int(item["epoch"]), "train_loss": number("train_loss"),
                        "validation": {"closed_set": {"rank1": number("validation_rank1"), "rank5": number("validation_rank5")},
                                       "cross_day_closed_set": {"rank1": number("cross_day_rank1"), "rank5": number("cross_day_rank5")}}})
    best = summary["best_validation"]
    row = {"experiment_id": "B0", "group": baseline["group"], "model": baseline["model"],
           "loss_type": "cross_entropy", "run_status": "historical_complete", "epochs_completed": summary["epochs_completed"],
           "best_epoch": summary["best_epoch"], "val_rank1": best["rank1"], "val_rank5": best["rank5"],
           "val_cross_day_rank1": best["cross_day_rank1"], "val_cross_day_rank5": best["cross_day_rank5"],
           "seed": baseline["seed"], "pipeline_only": False, "catalog_variant": False, "comparison_id": None,
           "monitor_test": False, "test_rank1": None, "test_rank5": None, "test_cross_day_rank1": None,
           "val_gallery_arcface_loss": None, "test_gallery_arcface_loss": None,
           "notes": "Historical CE; epoch 1 partially reconstructed; test and gallery diagnostic loss unavailable; timers have legacy scopes",
           "peak_cuda_allocated_bytes": summary.get("hardware", {}).get("train_peak_cuda_allocated_bytes"),
           "parameters": summary.get("gpu_profile", {}).get("parameters"),
           "gpu_name": summary.get("gpu_profile", {}).get("device_name"),
           "run_dir": str((catalog_root / baseline["summary_json"]).resolve())}
    config = summary.get("training_report", {}).get("config", {})
    config = {"sampler_type": "shuffle", "pk_identities": 4, "pk_sessions": 2, "batches_per_epoch": None,
              **CONTROL_DEFAULTS, **config}
    row["batch_size"], row["sampler_type"] = config.get("batch_size"), "shuffle"
    hashes = summary["protocol"]["manifest_sha256"]
    report = {"manifest_sha256": {key: hashes[name] for key, name in zip(MANIFEST_KEYS,
              ("train.csv", "validation_gallery.csv", "validation_probe.csv"))}}
    return {"row": row, "history": history, "config": config, "report": report}


def compare_controls(run, reference):
    left, right = run["row"], reference["row"]
    if left["group"] != right["group"]:
        return "controls_mismatch", ["Different training groups"]
    if left["pipeline_only"] or right["pipeline_only"] or left["catalog_variant"] or right["catalog_variant"]:
        return "controls_mismatch", ["Pipeline check or different catalog model/objective/group"]
    issues, annotations = [], []
    historical = right["experiment_id"] == "B0"
    for key in CONTROL_KEYS:
        current = run["config"].get(key, CONTROL_DEFAULTS.get(key))
        control = reference["config"].get(key, CONTROL_DEFAULTS.get(key))
        if current != control:
            if historical and key == "monitor_test":
                annotations.append("Historical B0 has different test monitoring; timing and test metrics are not matched")
                continue
            issues.append(f"Different {key}")
    # Backbone comparisons hold objective fixed; objective comparisons hold model fixed.
    axis = "loss_type" if left["experiment_id"] in {"B1", "B2"} else "model"
    if left[axis] != right[axis]:
        issues.append(f"Different control {axis}")
    manifest_keys = MANIFEST_KEYS
    if not historical and run["config"].get("monitor_test", False) and reference["config"].get("monitor_test", False):
        manifest_keys += TEST_MANIFEST_KEYS
    for key in manifest_keys:
        current = run["report"].get("manifest_sha256", {}).get(key)
        control = reference["report"].get("manifest_sha256", {}).get(key)
        if not current or not control:
            issues.append(f"Missing hash {key}")
        elif current != control:
            issues.append(f"Different hash {key}")
    if left["group"] == "MULTI173":
        length = min(len(run["history"]), len(reference["history"]))
        for epoch in range(length):
            current, control = run["history"][epoch], reference["history"][epoch]
            if not current.get("batch_sequence_sha256") or not control.get("batch_sequence_sha256"):
                issues.append("Missing actual batch sequence digest")
                break
            if current["batch_sequence_sha256"] != control["batch_sequence_sha256"]:
                issues.append(f"Different actual batches in epoch {epoch + 1}")
                break
            if current.get("optimizer_steps") != control.get("optimizer_steps"):
                issues.append(f"Different applied optimizer steps in epoch {epoch + 1}")
                break
    if issues:
        return "controls_mismatch", issues + annotations
    if historical:
        annotations.append("Historical CE recognition control; B0 test/gallery loss unavailable and epoch timers have legacy scopes")
    return ("historical_control" if historical else "matched_controls"), annotations


def export_plots(runs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for group in ("FULL317", "MULTI173"):
        candidates = [run for run in runs if run["row"]["group"] == group and run["history"]
                      and not run["row"]["pipeline_only"] and not run["row"]["catalog_variant"]]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        if not candidates:
            for axis in axes:
                axis.text(.5, .5, "Pending: no measured model results", ha="center", va="center", transform=axis.transAxes)
        for run in candidates:
            for axis, kind in zip(axes, ("closed_set", "cross_day_closed_set")):
                points = [(item["epoch"], item["validation"][kind].get("rank1")) for item in run["history"]]
                points = [(x, y) for x, y in points if y is not None]
                if points:
                    axis.plot([x for x, _ in points], [y for _, y in points],
                              label=f"{run['row']['experiment_id']} {run['row']['model']} {run['row']['loss_type']}")
        for axis, title in zip(axes, ("Validation Rank-1", "Cross-day validation Rank-1")):
            axis.set(title=title, xlabel="Epoch", ylabel="Rank-1", ylim=(0, 1))
            axis.grid(alpha=.3)
            if axis.lines:
                axis.legend(fontsize=8)
        fig.suptitle(f"{group}: one-seed screening; see control checks before interpreting differences")
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{group}_validation.{extension}", dpi=150, bbox_inches="tight")
        plt.close(fig)


def compare(catalog_path, runs_root, output, plots=True):
    catalog_path, runs_root, output = Path(catalog_path).resolve(), Path(runs_root).resolve(), Path(output).resolve()
    catalog = read_json(catalog_path)
    runs = [historical_baseline(catalog["baseline"], catalog_path.parent)]
    runs.extend(summarize_run(entry, runs_root) for entry in catalog["experiments"])
    by_id = {run["row"]["experiment_id"]: run for run in runs}
    for run in runs:
        row = run["row"]
        if not row["comparison_id"]:
            row["comparison_status"] = "baseline" if row["experiment_id"] == "B0" else "control"
            row["comparability_notes"] = ""
        elif not run["history"] or not by_id[row["comparison_id"]]["history"]:
            row["comparison_status"], row["comparability_notes"] = "waiting_for_runs", ""
        else:
            status, issues = compare_controls(run, by_id[row["comparison_id"]])
            row["comparison_status"], row["comparability_notes"] = status, "; ".join(issues)
    output.mkdir(parents=True, exist_ok=True)
    rows = [run["row"] for run in runs]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = {"selection_metric": catalog["selection_metric"], "test_used_for_selection": False,
              "screening_limit": catalog["max_new_screening_configs"], "rows": rows,
              "notes": ["Missing measurements are null/pending, never zero scores.",
                        "Test metrics use the epoch selected by validation, never the epoch with best test.",
                        "FULL317 and MULTI173 differ in training data and sampling; interpret their matched controls separately.",
                        "Train losses differ across objectives; gallery losses are diagnostics, not their held-out training objective.",
                        "Reconstructed epoch records are identified; missing epoch measurements remain null and available subtotals are labelled separately.",
                        "Partial runs and one seed do not establish a final winner.",
                        "B0 legacy epoch timing excludes test monitoring and cannot be used as a directly matched runtime cost."]}
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Theo dõi thực nghiệm", "", "Checkpoint chọn bằng Rank-1 validation; test lấy tại cùng epoch.", "",
             "| ID | Nhóm | Trạng thái | Best epoch | Val R1 | Cross-day R1 | Đối chứng | Kiểm tra |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        score = lambda key: f"{row[key]:.2%}" if row.get(key) is not None else "—"
        lines.append(f"| {row['experiment_id']} | {row['group']} | {row['run_status']} | {row.get('best_epoch') or '—'} | {score('val_rank1')} | {score('val_cross_day_rank1')} | {row['comparison_id'] or '—'} | {row['comparison_status']} |")
    lines.extend(["", "Không xếp hạng chung hai nhóm train. Một seed chỉ dùng sàng lọc. Train loss khác thang đo giữa objectives.", ""])
    for row in rows:
        if row.get("notes") or row.get("comparability_notes"):
            lines.append(f"- {row['experiment_id']}: {row.get('notes', '')} {row.get('comparability_notes', '')}".strip())
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if plots:
        export_plots(runs, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    result = compare(args.catalog, args.runs_root, args.output, plots=not args.no_plots)
    print(json.dumps({"output": str(args.output), "rows": len(result["rows"]),
                      "states": {row["experiment_id"]: row["run_status"] for row in result["rows"]}}, indent=2))


if __name__ == "__main__":
    main()
