import unittest

from tools import build_v4_summary_notebook as nb33


class V4SummaryNotebookTest(unittest.TestCase):
    def test_builds_self_contained_notebook(self):
        notebook = nb33.build()
        code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
        self.assertNotIn("RUNTIME_BUNDLE_B64", code)          # no runtime bundle needed
        self.assertNotIn("test_gallery", code)                 # protocol v4 has no test split
        self.assertIn("RUNS.glob(f'{RUN_PREFIX}*')", code)  # discovers runs added later

    def test_old_validation_ids(self):
        ids = nb33.old_validation_ids()
        self.assertEqual(len(ids), 35)
        self.assertIn("2179", ids)


if __name__ == "__main__":
    unittest.main()
