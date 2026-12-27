import unittest

import numpy as np

from tools import build_overall_summary_notebook as nb35


class OverallSummaryNotebookTest(unittest.TestCase):
    def setUp(self):
        self.notebook = nb35.build()
        self.code = "\n".join(c.source for c in self.notebook.cells if c.cell_type == "code")

    def test_self_contained_and_discovers_both_protocols(self):
        self.assertNotIn("RUNTIME_BUNDLE_B64", self.code)
        self.assertIn("discover('C1V4', 'best')", self.code)
        self.assertIn("discover('C1V5', 'last')", self.code)   # v5 primary = epoch 25, fixed before training
        self.assertIn("out['auc'] = roc_auc(", self.code)

    def test_helpers_score_and_auc(self):
        namespace = {}
        cells = [c.source for c in self.notebook.cells if c.cell_type == "code"]
        config = cells[0]
        # Only the definitions the scoring needs (no Drive access).
        exec("import math, json, re, datetime\nimport numpy as np\nimport pandas as pd\nBOUNDARY = '2008-09-01'\n"
             + config[config.index("RECIPES = ["):config.index("def first_existing")], namespace)
        exec(cells[1].split("print('OK')")[0], namespace)
        exec(cells[2].split("print('OK')")[0], namespace)
        genuine = np.array([[True, False, False], [False, True, False]])
        self.assertAlmostEqual(namespace["roc_auc"](np.array([[0.9, 0.1, 0.2], [0.3, 0.8, 0.4]]), genuine), 1.0)
        self.assertAlmostEqual(namespace["roc_auc"](np.zeros((2, 3)), genuine), 0.5)
        self.assertEqual(namespace["recipe_colour"]("C1V4R2B"), namespace["recipe_colour"]("C1V5R2"))
        self.assertEqual(namespace["recipe_colour"]("C1V4B"), namespace["recipe_colour"]("C1V5"))

        rng = np.random.default_rng(0)
        emb = rng.normal(size=(3, 8))
        bank = {"validation_gallery": {"emb": namespace["unit"](emb), "ids": np.array(["a", "b", "c"]),
                                       "sessions": np.array(["g1", "g2", "g3"]), "dates": np.array(["2008-01-01"] * 3)},
                "validation_probe": {"emb": namespace["unit"](emb + 0.01), "ids": np.array(["a", "b", "c"]),
                                     "sessions": np.array(["p1", "p2", "p3"]),
                                     "dates": np.array(["2008-01-01", "2009-07-01", "2008-02-01"])}}
        s = namespace["score"](bank)
        self.assertTrue(s["correct_all"].all())
        self.assertEqual(s["cross"].tolist(), [False, True, True])
        self.assertEqual(s["period_shift"].tolist(), [False, True, False])
        self.assertAlmostEqual(s["auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
