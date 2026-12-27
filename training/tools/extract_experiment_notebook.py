"""Recover measured experiment evidence without modifying a completed notebook."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
from pathlib import Path

from tools.compare_experiments import selected_metric_score


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def parse_output_objects(notebook: dict) -> list[tuple[int, dict]]:
    """Read complete JSON objects and single-line dict reprs; never execute output."""
    result = []
    decoder = json.JSONDecoder()
    for index, cell in enumerate(notebook.get("cells", [])):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                raise ValueError(f"Notebook has an error output in cell {index}: {output.get('ename')}")
            if output.get("output_type") != "stream":
                continue
            text = output.get("text", "")
            text = "".join(text) if isinstance(text, list) else text
            consumed_until = -1
            for match in re.finditer(r"(?m)^[ \t]*(\{)", text):
                start = match.start(1)
                if start < consumed_until:
                    continue
                first_line = text[start:].splitlines()[0]
                try:
                    value, length = decoder.raw_decode(text[start:])
                    consumed_until = start + length
                except json.JSONDecodeError:
                    try:
                        value = ast.literal_eval(first_line)
                    except (SyntaxError, ValueError):
                        if re.search(r"[\"'](?:train_loss|epochs_completed)[\"']\s*:", first_line):
                            raise ValueError(f"Corrupt experiment evidence in cell {index}") from None
                        continue
                if isinstance(value, dict):
                    _canonical(value)  # Refuse NaN/Inf instead of writing invalid JSON.
                    result.append((index, value))
    return result


def _one(objects: list[tuple[int, dict]], description: str) -> tuple[dict, list[int]]:
    if not objects:
        raise ValueError(f"No {description} found in notebook outputs")
    encodings = {_canonical(value) for _, value in objects}
    if len(encodings) != 1:
        raise ValueError(f"Conflicting {description} copies in notebook outputs")
    return copy.deepcopy(objects[-1][1]), sorted({index for index, _ in objects})


def _score(value, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {description}")
    return float(value)


def _same(actual, expected, description: str) -> None:
    if isinstance(actual, (int, float)) and not isinstance(actual, bool):
        matches = isinstance(expected, (int, float)) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8)
    else:
        matches = actual == expected
    if not matches:
        raise ValueError(f"Standalone {description} differs from validation-selected epoch")


def extract_notebook(notebook_path: str | Path, run_output_path: str | Path,
                     evidence_output_path: str | Path) -> dict:
    source, run_output, evidence_output = map(Path, (notebook_path, run_output_path, evidence_output_path))
    source = source.resolve()
    source_bytes = source.read_bytes()
    notebook = json.loads(source_bytes.decode("utf-8-sig"))
    objects = parse_output_objects(notebook)
    report, report_cells = _one([(i, value) for i, value in objects
                                if "epochs_completed" in value and "best_validation_rank1" in value], "training report")
    config = report.get("config")
    if not isinstance(config, dict):
        raise ValueError("Training report lacks resolved config")
    completed = report["epochs_completed"]
    if not isinstance(completed, int) or isinstance(completed, bool) or completed < 1:
        raise ValueError("Invalid reported completed epoch count")
    if report.get("training_complete") and completed != config.get("epochs"):
        raise ValueError("Completion report disagrees with configured epoch budget")
    grouped: dict[int, list[tuple[int, dict]]] = {}
    for index, value in objects:
        if "epoch" in value and "train_loss" in value and "validation" in value and "event" not in value:
            epoch = value["epoch"]
            if not isinstance(epoch, int) or isinstance(epoch, bool) or not 1 <= epoch <= completed:
                raise ValueError("Invalid raw epoch number")
            grouped.setdefault(epoch, []).append((index, value))
    history = []
    raw_cells = {}
    for epoch in sorted(grouped):
        value, cells = _one(grouped[epoch], f"epoch {epoch} record")
        _score(value.get("validation", {}).get("closed_set", {}).get("rank1"), f"epoch {epoch} validation Rank-1")
        value.update(raw_epoch_record_available=True, record_kind="raw_epoch_record", source_cell_indices=cells)
        history.append(value)
        raw_cells[str(epoch)] = cells
    missing = sorted(set(range(1, completed + 1)) - set(grouped))
    reconstructed = []
    if missing:
        prior_best = report.get("preserved_best_on_resume") or {}
        first_loss = (report.get("overfit_check") or {}).get("first_train_loss")
        if missing != [1] or prior_best.get("selected_epoch") != 1 or not history:
            raise ValueError(f"Unavailable epoch records cannot be reconstructed safely: {missing}")
        if isinstance(first_loss, bool) or not isinstance(first_loss, (int, float)) or not math.isfinite(first_loss):
            raise ValueError("Missing finite first training loss for partial epoch 1")
        first_rank1 = _score(prior_best.get("selected_validation_rank1"), "preserved epoch 1 validation Rank-1")
        first = {key: None for key in history[0]}
        first.update(epoch=1, train_loss=first_loss,
                     validation={"closed_set": {"rank1": first_rank1, "rank5": None},
                                 "cross_day_closed_set": {"rank1": None, "rank5": None},
                                 "loss": None, "loss_type": None, "cross_day_loss": None},
                     test=None, raw_epoch_record_available=False, record_kind="reconstructed_partial_epoch1",
                     source_cell_indices=report_cells,
                     provenance_notes="Only first_train_loss from report.overfit_check and validation Rank-1 "
                                      "from report.preserved_best_on_resume are available. All other epoch-1 "
                                      "measurements are unavailable; aggregate totals are not raw measurements.")
        history.insert(0, first)
        reconstructed.append(1)
    if [value["epoch"] for value in history] != list(range(1, completed + 1)):
        raise ValueError("Recovered history is not contiguous")
    selection_metric = config.get("selection_metric", "validation.closed_set.rank1")
    best = max(history, key=lambda value: selected_metric_score(value, selection_metric))
    _same(report["best_validation_rank1"],
          max(value["validation"]["closed_set"]["rank1"] for value in history),
          "reported best validation Rank-1")
    if "best_selection_score" in report:
        _same(report["best_selection_score"], selected_metric_score(best, selection_metric),
              "reported best selection score")
    if "selected_epoch" in report:
        _same(report["selected_epoch"], best["epoch"], "reported selected epoch")
    standalone: dict[str, list[tuple[int, dict]]] = {"validation": [], "test": []}
    for index, value in objects:
        split = value.get("split")
        if split not in standalone and isinstance(value.get("output"), str):
            basename = Path(value["output"]).name
            split = next((name for name in standalone if basename == f"{name}_metrics.json"), None)
        if split in standalone and "rank1" in value:
            standalone[split].append((index, value))
    selected_reports = {}
    for split, copies in standalone.items():
        selected = best.get(split)
        if not copies:
            continue
        if not isinstance(selected, dict):
            raise ValueError(f"No {split} metrics at selected epoch to verify standalone evaluation")
        for _, value in copies:
            for key in ("rank1", "rank5", "macro_rank1", "macro_rank5"):
                if key in value:
                    _same(value[key], selected.get("closed_set", {}).get(key), f"{split} {key}")
            for key in ("rank1", "rank5", "macro_rank1", "macro_rank5"):
                if "cross_day_" + key in value:
                    _same(value["cross_day_" + key], selected.get("cross_day_closed_set", {}).get(key),
                          f"{split} cross_day_{key}")
            for key in ("loss", "loss_type", "cross_day_loss"):
                if key in value:
                    _same(value[key], selected.get(key), f"{split} {key}")
        selected_report = copy.deepcopy(selected)
        selected_report.update(split=split, selected_epoch=best["epoch"],
                               checkpoint_path=report.get("best_checkpoint"), checkpoint_file_verified=False,
                               report_origin="selected epoch in-loop metrics; available standalone stdout values verified",
                               source_cell_indices=sorted({index for index, _ in copies}))
        for _, value in copies:
            if "wall_seconds" in value:
                selected_report["wall_seconds"] = value["wall_seconds"]
        selected_reports[split] = selected_report
    profile_copies = [(i, value) for i, value in objects if "seconds_per_step" in value and "peak_gpu_allocated_bytes" in value]
    profile, profile_cells = _one(profile_copies, "GPU profile") if profile_copies else ({}, [])
    environments = [value for _, value in objects if "GPU" in value and "torch" in value and "python" in value]
    stdout = "\n".join("".join(output.get("text", [])) if isinstance(output.get("text"), list)
                        else output.get("text", "") for cell in notebook.get("cells", [])
                        for output in cell.get("outputs", []) if output.get("output_type") == "stream")
    runtime_hashes = sorted(set(re.findall(r"Mã notebook đã đồng bộ:\s*([0-9a-f]{64})", stdout)))
    provenance = {
        "source_notebook": str(source), "source_notebook_sha256": sha256_bytes(source_bytes),
        "source_metadata_sha256": sha256_bytes(_canonical(notebook.get("metadata", {}))),
        "snapshot_filename": source.name, "source_notebook_unchanged": True,
        "raw_epoch_count": len(grouped), "raw_epochs": sorted(grouped), "reconstructed_epochs": reconstructed,
        "reported_epochs_completed": completed, "reported_training_complete": report.get("training_complete"),
        "selected_epoch": best["epoch"], "selection_rule": f"highest {selection_metric}; earliest tie",
        "training_report_source_cells": report_cells, "raw_epoch_source_cells": raw_cells,
        "profile_source_cells": profile_cells, "standalone_verified_splits": list(selected_reports),
        "runtime_environments": environments, "runtime_code_sha256_recorded_in_stdout": runtime_hashes,
        "checkpoint_weights_present_locally": {name: (run_output / name).is_file() for name in ("best.pt", "last.pt")},
        "checkpoint_weights_read_or_rehashed": False,
        "checkpoint_hash_note": "preserved_best_on_resume.source_sha256 refers to the prior epoch-1 best; "
                                "it is not a verified hash of the finally selected epoch checkpoint.",
        "aggregate_measurement_notes": {
            "known_epoch_wall_seconds_sum": sum(value.get("epoch_wall_seconds") or 0 for value in history),
            "reported_epoch_wall_seconds_total": report.get("epoch_wall_seconds_total"),
            "known_amp_skipped_steps_sum": sum(value.get("amp_skipped_steps") or 0 for value in history),
            "reported_amp_skipped_steps_total": report.get("amp_skipped_steps_total"),
            "note": "Known raw subtotals omit unavailable epoch-1 measurements. Use separately reported totals with scope notes.",
        },
        "metric_report_note": "Original cloud metric JSON files were not supplied; selected reports combine full "
                              "in-loop selected-epoch metrics with verified compact standalone stdout, and mark their origin.",
    }
    if source.read_bytes() != source_bytes:
        raise ValueError("Source notebook changed during extraction")
    run_output.mkdir(parents=True, exist_ok=True)
    evidence_output.mkdir(parents=True, exist_ok=True)
    snapshot = evidence_output / source.name
    if snapshot.resolve() == source:
        raise ValueError("Evidence snapshot must not overwrite source notebook")
    snapshot.write_bytes(source_bytes)
    def write_json(name: str, value) -> None:
        (run_output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (run_output / "metrics.jsonl").write_text("".join(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
                                                       for value in history), encoding="utf-8")
    write_json("run_report.json", report)
    write_json("resolved_config.json", config)
    if profile:
        write_json("gpu_profile.json", profile)
    for split, selected_report in selected_reports.items():
        write_json(f"{split}_metrics.json", selected_report)
    provenance["extracted_file_sha256"] = {path.name: sha256_bytes(path.read_bytes()) for path in run_output.iterdir()
                                          if path.is_file() and path.name in {"metrics.jsonl", "run_report.json", "resolved_config.json",
                                                                            "gpu_profile.json", "validation_metrics.json", "test_metrics.json"}}
    write_json("source_provenance.json", provenance)
    if source.read_bytes() != source_bytes or snapshot.read_bytes() != source_bytes:
        raise ValueError("Notebook/snapshot byte preservation check failed")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--run-output", type=Path, required=True)
    parser.add_argument("--evidence-output", type=Path, required=True)
    args = parser.parse_args()
    result = extract_notebook(args.notebook, args.run_output, args.evidence_output)
    print(json.dumps({key: result[key] for key in ("raw_epoch_count", "reconstructed_epochs", "reported_epochs_completed",
                                                  "selected_epoch", "source_notebook_sha256", "source_notebook_unchanged")}, indent=2))


if __name__ == "__main__":
    main()
