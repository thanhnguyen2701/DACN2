"""Tiny ZIP fixtures verify selective staging, resume, disk and path guards."""
from __future__ import annotations

import csv
import hashlib
import stat
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from faceid.original_archives import stage_protocol_inputs


class OriginalArchivesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.archives = self.root / "drive"
        self.archives.mkdir()
        self.destination = self.root / "runtime/datasets"
        self.normal = "1001/session/normal.npy"
        self.albedo = "1001/session/albedo.npy"
        self.contents = {self.normal: b"normal fixture", self.albedo: b"albedo fixture"}
        self.manifest = self.root / "train.csv"
        self.write_manifest()
        self.events = []

    def tearDown(self):
        self.temporary.cleanup()

    def write_manifest(self, normal=None):
        fields = ("normal_path", "albedo_path", "normal_sha256", "albedo_sha256")
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerow({"normal_path": normal or self.normal, "albedo_path": self.albedo,
                             "normal_sha256": hashlib.sha256(self.contents[self.normal]).hexdigest(),
                             "albedo_sha256": hashlib.sha256(self.contents[self.albedo]).hexdigest()})

    def archive(self, part, members):
        path = self.archives / f"Photometric_DB_Full-20260920T153117Z-1-{part:03d}.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, content in members:
                if isinstance(name, str):
                    # ZipInfo normally rewrites Windows backslashes; preserve the
                    # exact malicious central-directory spelling in this fixture.
                    info = zipfile.ZipInfo(name)
                    info.filename = name
                    name = info
                bundle.writestr(name, content)
        return path

    def valid_archives(self):
        first = self.archive(1, [(f"Photometric_DB_Full/{self.normal}", self.contents[self.normal]),
                                 ("Photometric_DB_Full/1001/session/preview.png", b"unneeded preview")])
        self.archive(2, [(f"Photometric_DB_Full/{self.albedo}", self.contents[self.albedo]),
                         ("Photometric_DB_Full/1001/session/checkpoint.pt", b"unneeded checkpoint")])
        return first

    def stage(self, **kwargs):
        return stage_protocol_inputs(self.archives, self.destination, [self.manifest, self.manifest],
                                     reserve_bytes=32, expected_archive_count=2,
                                     expected_file_count=2, progress=self.events.append, **kwargs)

    def test_extracts_only_manifest_union_and_resumes_verified_inputs(self):
        self.valid_archives()
        source_bytes = {path.name: path.read_bytes() for path in self.archives.iterdir()}
        report = self.stage()
        data_root = Path(report["data_root"])
        self.assertEqual(report["required_file_count"], 2)
        self.assertEqual(report["extracted_file_count"], 2)
        self.assertEqual(report["archive_copy_bytes"], 0)
        self.assertEqual(report["selected_uncompressed_bytes"], sum(map(len, self.contents.values())))
        self.assertEqual({str(path.relative_to(data_root)).replace("\\", "/") for path in data_root.rglob("*") if path.is_file()},
                         set(self.contents))
        before = {relative: (data_root / relative).stat().st_mtime_ns for relative in self.contents}
        resumed = self.stage()
        self.assertEqual(resumed["extracted_file_count"], 0)
        self.assertEqual(resumed["existing_verified_file_count"], 2)
        self.assertEqual(resumed["disk_needed_bytes_before"], 32)
        self.assertEqual(before, {relative: (data_root / relative).stat().st_mtime_ns for relative in self.contents})
        self.assertEqual(source_bytes, {path.name: path.read_bytes() for path in self.archives.iterdir()})

    def test_partial_resume_only_budgets_and_extracts_missing_input(self):
        self.valid_archives()
        existing = self.destination / "Photometric_DB_Full" / self.normal
        existing.parent.mkdir(parents=True)
        existing.write_bytes(self.contents[self.normal])
        report = self.stage()
        self.assertEqual(report["existing_verified_file_count"], 1)
        self.assertEqual(report["extracted_file_count"], 1)
        self.assertEqual(report["disk_needed_bytes_before"], len(self.contents[self.albedo]) + 32)

    def test_read_only_verifies_all_existing_inputs_without_any_directory_or_file_write(self):
        self.valid_archives()
        for name, content in self.contents.items():
            target = self.destination / "Photometric_DB_Full" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        with patch("faceid.original_archives._write_member", side_effect=AssertionError("Read-only cannot extract")):
            with patch.object(Path, "mkdir", side_effect=AssertionError("Read-only cannot make directories")):
                with patch("faceid.original_archives.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                    report = self.stage(verify_only=True)
        self.assertTrue(report["verify_only"])
        self.assertEqual(report["extracted_file_count"], 0)
        self.assertEqual(report["existing_verified_file_count"], 2)
        self.assertEqual(report["disk_needed_bytes_before"], 0)
        for name, content in self.contents.items():
            self.assertEqual((self.destination / "Photometric_DB_Full" / name).read_bytes(), content)

    def test_read_only_missing_input_fails_without_extraction(self):
        self.valid_archives()
        with self.assertRaisesRegex(FileNotFoundError, "nothing was extracted"):
            self.stage(verify_only=True)
        self.assertFalse(self.destination.exists())

    def test_same_size_changed_existing_input_stops_without_overwrite(self):
        self.valid_archives()
        target = self.destination / "Photometric_DB_Full" / self.normal
        target.parent.mkdir(parents=True)
        changed = b"X" * len(self.contents[self.normal])
        target.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "CRC/SHA-256 differs"):
            self.stage()
        self.assertEqual(target.read_bytes(), changed)
        self.assertFalse((self.destination / "Photometric_DB_Full" / self.albedo).exists())

    def test_disk_preflight_fails_before_extraction_without_deleting_files(self):
        self.valid_archives()
        self.destination.mkdir(parents=True)
        preserved = self.destination / "keep.txt"
        preserved.write_bytes(b"preserved")
        with patch("faceid.original_archives.shutil.disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(OSError, "Insufficient staging disk"):
                self.stage()
        self.assertEqual(preserved.read_bytes(), b"preserved")
        self.assertFalse((self.destination / "Photometric_DB_Full").exists())

    def test_missing_and_duplicate_required_members_fail_before_extraction(self):
        self.archive(1, [(f"Photometric_DB_Full/{self.normal}", self.contents[self.normal])])
        self.archive(2, [])
        with self.assertRaisesRegex(FileNotFoundError, "lack 1 required"):
            self.stage()
        self.assertFalse(self.destination.exists())
        self.archive(2, [(f"Photometric_DB_Full/{self.normal}", self.contents[self.normal]),
                         (f"Photometric_DB_Full/{self.albedo}", self.contents[self.albedo])])
        with self.assertRaisesRegex(ValueError, "Duplicate required"):
            self.stage()
        self.assertFalse(self.destination.exists())

    def test_duplicate_required_member_within_archive_is_rejected(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.archive(1, [(f"Photometric_DB_Full/{self.normal}", self.contents[self.normal]),
                             (f"Photometric_DB_Full/{self.normal}", self.contents[self.normal])])
        self.archive(2, [(f"Photometric_DB_Full/{self.albedo}", self.contents[self.albedo])])
        with self.assertRaisesRegex(ValueError, "Duplicate required"):
            self.stage()

    def test_unsafe_unselected_zip_member_and_manifest_path_are_rejected(self):
        for unsafe in ("Photometric_DB_Full/../escape.txt", "/escape.txt", "Photometric_DB_Full\\escape.txt",
                       "C:/escape.txt", "Photometric_DB_Full//escape.txt"):
            with self.subTest(unsafe=unsafe):
                self.valid_archives()
                self.archive(2, [(f"Photometric_DB_Full/{self.albedo}", self.contents[self.albedo]),
                                 (unsafe, b"unused but unsafe")])
                with self.assertRaisesRegex(ValueError, "Unsafe path"):
                    self.stage()
                self.assertFalse(self.destination.exists())
        self.valid_archives()
        self.write_manifest(normal="../outside.npy")
        with self.assertRaisesRegex(ValueError, "Unsafe path"):
            self.stage()

    def test_zip_symlink_and_destination_symlink_are_rejected(self):
        self.valid_archives()
        link = zipfile.ZipInfo("Photometric_DB_Full/unused-link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.archive(2, [(f"Photometric_DB_Full/{self.albedo}", self.contents[self.albedo]),
                         (link, b"/tmp/outside")])
        with self.assertRaisesRegex(ValueError, "Unsafe ZIP member"):
            self.stage()
        self.valid_archives()
        self.destination.mkdir(parents=True)
        outside = self.root / "outside"
        outside.mkdir()
        try:
            (self.destination / "Photometric_DB_Full").symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("This host does not grant symlink creation")
        with self.assertRaisesRegex(ValueError, "Symlink/junction"):
            self.stage()
        self.assertFalse(list(outside.iterdir()))

    def test_manifest_hash_mismatch_removes_partial_and_preserves_successful_inputs(self):
        self.archive(1, [(f"Photometric_DB_Full/{self.normal}", self.contents[self.normal])])
        self.archive(2, [(f"Photometric_DB_Full/{self.albedo}", b"corrupt source payload")])
        with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
            self.stage()
        data_root = self.destination / "Photometric_DB_Full"
        self.assertEqual((data_root / self.normal).read_bytes(), self.contents[self.normal])
        self.assertFalse((data_root / self.albedo).exists())
        self.assertFalse(list(data_root.rglob("*.partial")))
        self.archive(2, [(f"Photometric_DB_Full/{self.albedo}", self.contents[self.albedo])])
        report = self.stage()
        self.assertEqual(report["existing_verified_file_count"], 1)
        self.assertEqual(report["extracted_file_count"], 1)

    def test_corrupt_zip_crc_cannot_leave_a_completed_or_partial_input(self):
        archive = self.valid_archives()
        payload = archive.read_bytes()
        expected = self.contents[self.normal]
        self.assertIn(expected, payload)  # Fixture writes stored members.
        archive.write_bytes(payload.replace(expected, b"X" * len(expected), 1))
        with self.assertRaisesRegex(zipfile.BadZipFile, "CRC-32"):
            self.stage()
        data_root = self.destination / "Photometric_DB_Full"
        self.assertFalse((data_root / self.normal).exists())
        self.assertFalse(list(data_root.rglob("*.partial")))

    def test_original_parts_subset_accepted_when_every_required_input_is_present(self):
        self.archive(1, [(f"Photometric_DB_Full/{self.normal}", self.contents[self.normal])])
        self.archive(3, [(f"Photometric_DB_Full/{self.albedo}", self.contents[self.albedo])])
        report = stage_protocol_inputs(self.archives, self.destination, [self.manifest],
                                       reserve_bytes=32, progress=self.events.append)
        self.assertEqual(report["archive_count"], 2)
        self.assertEqual(report["extracted_file_count"], 2)

    def test_out_of_range_original_part_is_rejected(self):
        self.archive(1, [])
        self.archive(43, [])
        with self.assertRaisesRegex(ValueError, "unique part indices"):
            self.stage()


if __name__ == "__main__":
    unittest.main()
