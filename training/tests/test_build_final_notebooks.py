"""Final notebook builder: one deterministic runtime, valid notebooks, sealed test scoring."""
from __future__ import annotations

import base64
import copy
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import nbformat

from tools import build_final_notebooks as builder


class FinalNotebookBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = builder.build_bundle()
        cls.notebooks = builder.build_all(cls.bundle)

    def test_runtime_is_deterministic_and_complete(self):
        self.assertEqual(builder.build_bundle()["sha256"], self.bundle["sha256"])
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(self.bundle["payload_b64"]))) as archive:
            names = set(archive.namelist())
        for required in ["training/faceid/final_selection.py", "training/tools/fr_zero_shot.py",
                         "training/tools/package_release.py", "training/configs/final/catalog.json",
                         "artifacts/final_selection/normal_axes.json", "artifacts/final_selection/landmarks_5pt.csv",
                         "artifacts/experiments/protocol_v2/test_probe.csv"]:
            self.assertIn(required, names)
        self.assertFalse([n for n in names if n.endswith((".npz", ".onnx", ".pt", ".ipynb"))])

    def test_notebooks_valid_and_share_one_runtime(self):
        self.assertEqual(sorted(self.notebooks), ["01", "02", "03", "04", "05"])
        for key, notebook in self.notebooks.items():
            nbformat.validate(notebook)
            self.assertEqual(notebook.cells[0].cell_type, "markdown")
            self.assertEqual(sum(self.bundle["sha256"] in c.source for c in notebook.cells if c.cell_type == "code"), 1)
        again = builder.build_all(self.bundle)
        for key in self.notebooks:
            self.assertEqual(nbformat.writes(again[key]), nbformat.writes(self.notebooks[key]))

    def test_test_scoring_outside_05_is_rejected(self):
        tampered = copy.deepcopy(self.notebooks["01"])
        tampered.cells.append(nbformat.v4.new_code_cell("fs.evaluate_locked_test_once(LOCK, REPORT, {})"))
        with self.assertRaises(ValueError):
            builder.check_notebook("01", tampered, self.bundle["sha256"])
        reordered = copy.deepcopy(self.notebooks["05"])
        sealed = next(i for i, c in enumerate(reordered.cells) if "fs.evaluate_locked_test_once(LOCK" in c.source)
        reordered.cells.insert(2, reordered.cells.pop(sealed))
        with self.assertRaises(ValueError):
            builder.check_notebook("05", reordered, self.bundle["sha256"])

    def test_refuses_to_overwrite_executed_notebooks(self):
        with tempfile.TemporaryDirectory() as directory:
            notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("print(1)")])
            notebook.cells[0].outputs = [nbformat.v4.new_output("stream", text="1\n")]
            nbformat.write(notebook, Path(directory) / "01_Embeddings_Ensemble_TTA_Colab.ipynb")
            with mock.patch.object(sys, "argv", ["build", "--output", directory, "--overwrite-unexecuted"]):
                with self.assertRaises(FileExistsError):
                    builder.main()


if __name__ == "__main__":
    unittest.main()
