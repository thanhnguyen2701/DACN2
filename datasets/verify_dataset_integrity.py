from __future__ import annotations

import json
import statistics
import sys
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath


DATASETS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATASETS_DIR / "Photometric_DB_Full"
REPORT_PATH = DATASETS_DIR / "dataset_verification_report.json"
CHUNK_SIZE = 8 * 1024 * 1024


def crc32_file(path: Path) -> int:
    checksum = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF


def add_sample(samples: list[str], value: str, limit: int = 30) -> None:
    if len(samples) < limit:
        samples.append(value)


def verify_extracted_file(
    check: tuple[Path, int, int, str],
) -> tuple[str, str, int, int, int]:
    path, expected_size, expected_crc, normalized = check
    try:
        actual_size = path.stat().st_size
    except (FileNotFoundError, OSError):
        return "missing", normalized, expected_size, 0, 0
    if actual_size != expected_size:
        return "size", normalized, expected_size, actual_size, 0
    try:
        actual_crc = crc32_file(path)
    except OSError:
        return "unreadable", normalized, expected_size, actual_size, 0
    if actual_crc != expected_crc:
        return "crc", normalized, expected_size, actual_size, actual_crc
    return "ok", normalized, expected_size, actual_size, actual_crc


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    archives = sorted(DATASETS_DIR.glob("Photometric_DB_Full-*.zip"))
    if not OUTPUT_DIR.is_dir():
        print(f"Output directory not found: {OUTPUT_DIR}", file=sys.stderr)
        return 2

    expected_paths: set[str] = set()
    expected_files = 0
    expected_bytes = 0
    checked_files = 0
    checked_bytes = 0
    missing_files: list[str] = []
    size_mismatches: list[str] = []
    crc_mismatches: list[str] = []
    duplicate_paths: list[str] = []
    unsafe_paths: list[str] = []
    unreadable_archives: list[str] = []
    zero_byte_files: list[str] = []
    suffix_counts: Counter[str] = Counter()
    files_per_session: Counter[str] = Counter()
    sessions_per_subject: defaultdict[str, set[str]] = defaultdict(set)
    filename_sessions: defaultdict[str, set[str]] = defaultdict(set)
    started = time.monotonic()

    for archive_index, archive_path in enumerate(archives, start=1):
        archive_files = 0
        archive_bytes = 0
        archive_checks: list[tuple[Path, int, int, str]] = []
        archive_errors_before = (
            len(missing_files) + len(size_mismatches) + len(crc_mismatches)
        )
        try:
            with zipfile.ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    if info.is_dir():
                        continue

                    pure_path = PurePosixPath(info.filename)
                    parts = pure_path.parts
                    if (
                        pure_path.is_absolute()
                        or ".." in parts
                        or not parts
                        or parts[0].casefold() != OUTPUT_DIR.name.casefold()
                    ):
                        add_sample(unsafe_paths, info.filename)
                        continue

                    normalized = pure_path.as_posix()
                    if normalized in expected_paths:
                        add_sample(duplicate_paths, normalized)
                    expected_paths.add(normalized)
                    expected_files += 1
                    expected_bytes += info.file_size
                    archive_files += 1
                    archive_bytes += info.file_size

                    extracted_path = DATASETS_DIR.joinpath(*parts)
                    archive_checks.append(
                        (extracted_path, info.file_size, info.CRC, normalized)
                    )

                    if info.file_size == 0:
                        add_sample(zero_byte_files, normalized, limit=100)

                    suffix_counts[extracted_path.suffix.lower() or "<no extension>"] += 1
                    if len(parts) >= 4:
                        subject = parts[1]
                        session = parts[2]
                        session_key = f"{subject}/{session}"
                        files_per_session[session_key] += 1
                        sessions_per_subject[subject].add(session)
                        filename_sessions[parts[-1]].add(session_key)
        except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
            unreadable_archives.append(f"{archive_path.name}: {exc}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            for status, normalized, expected_size, actual_size, actual_crc in pool.map(
                verify_extracted_file, archive_checks
            ):
                if status == "missing":
                    add_sample(missing_files, normalized)
                elif status == "size":
                    add_sample(
                        size_mismatches,
                        f"{normalized}: expected={expected_size}, actual={actual_size}",
                    )
                elif status == "unreadable":
                    add_sample(missing_files, f"Unreadable: {normalized}")
                else:
                    checked_files += 1
                    checked_bytes += actual_size
                    if status == "crc":
                        expected_crc = next(
                            check[2] for check in archive_checks if check[3] == normalized
                        )
                        add_sample(
                            crc_mismatches,
                            f"{normalized}: expected={expected_crc:08x}, actual={actual_crc:08x}",
                        )

        new_errors = (
            len(missing_files) + len(size_mismatches) + len(crc_mismatches)
            - archive_errors_before
        )
        elapsed = time.monotonic() - started
        print(
            f"[{archive_index:02d}/{len(archives):02d}] {archive_path.name}: "
            f"{archive_files:,} files, {archive_bytes / (1024**3):.2f} GiB, "
            f"new_errors={new_errors}, elapsed={elapsed / 60:.1f} min",
            flush=True,
        )

    actual_paths = {
        path.relative_to(DATASETS_DIR).as_posix()
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
    }
    extra_paths = sorted(actual_paths - expected_paths)

    session_counts = list(files_per_session.values())
    subject_counts = [len(sessions) for sessions in sessions_per_subject.values()]
    low_file_sessions = sorted(
        files_per_session.items(), key=lambda item: (item[1], item[0])
    )[:50]
    common_filenames = sorted(
        ((name, len(sessions)) for name, sessions in filename_sessions.items()),
        key=lambda item: (-item[1], item[0]),
    )[:30]

    report = {
        "archive_count": len(archives),
        "expected_files": expected_files,
        "actual_files": len(actual_paths),
        "expected_bytes": expected_bytes,
        "checked_files": checked_files,
        "checked_bytes": checked_bytes,
        "missing_file_count": len(missing_files),
        "size_mismatch_count": len(size_mismatches),
        "crc_mismatch_count": len(crc_mismatches),
        "extra_file_count": len(extra_paths),
        "duplicate_path_count": len(duplicate_paths),
        "unsafe_path_count": len(unsafe_paths),
        "unreadable_archive_count": len(unreadable_archives),
        "zero_byte_file_count": len(zero_byte_files),
        "subject_count": len(sessions_per_subject),
        "session_count": len(files_per_session),
        "files_per_session": {
            "minimum": min(session_counts) if session_counts else 0,
            "median": statistics.median(session_counts) if session_counts else 0,
            "maximum": max(session_counts) if session_counts else 0,
        },
        "sessions_per_subject": {
            "minimum": min(subject_counts) if subject_counts else 0,
            "median": statistics.median(subject_counts) if subject_counts else 0,
            "maximum": max(subject_counts) if subject_counts else 0,
        },
        "extension_counts": dict(suffix_counts.most_common()),
        "low_file_sessions": low_file_sessions,
        "common_filenames": common_filenames,
        "samples": {
            "missing_files": missing_files,
            "size_mismatches": size_mismatches,
            "crc_mismatches": crc_mismatches,
            "extra_files": extra_paths[:30],
            "duplicate_paths": duplicate_paths,
            "unsafe_paths": unsafe_paths,
            "unreadable_archives": unreadable_archives,
            "zero_byte_files": zero_byte_files,
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    integrity_errors = sum(
        (
            report["missing_file_count"],
            report["size_mismatch_count"],
            report["crc_mismatch_count"],
            report["extra_file_count"],
            report["duplicate_path_count"],
            report["unsafe_path_count"],
            report["unreadable_archive_count"],
        )
    )
    return 1 if integrity_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
