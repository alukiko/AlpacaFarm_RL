"""Exercise the local demo without a browser, API keys or dependencies."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from committee_demo import FOLDER, assemble  # noqa: E402


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = assemble()
        payload = cls.html.split("const {models,pairs,stats}=", 1)[1]
        cls.data, _ = json.JSONDecoder().raw_decode(payload)

    def test_artifact_reproduces_without_network_or_text_columns(self):
        self.assertEqual(self.html, (FOLDER / "demo.html").read_text(encoding="utf-8"))
        self.assertNotRegex(
            self.html, r"https?://|fetch\(|<script src|pair_id|output_[12]"
        )
        self.assertEqual(len(self.data["pairs"]), 200)
        for human, group, votes in self.data["pairs"]:
            self.assertIn(human, (1, 2))
            self.assertIn(group, ("4:0", "3:1"))
            self.assertEqual(len(votes), 13)
            self.assertLessEqual(set(votes), {-1, 0, 1})

    def test_thresholds_and_examples(self):
        stats = self.data["stats"]
        self.assertEqual(len(stats), 13)
        self.assertEqual(
            [stats[3][key] for key in ("accepted", "correct", "review")], [184, 146, 16]
        )
        self.assertEqual(stats[3]["correct"] - stats[0]["correct"], 15)
        self.assertEqual(stats[3]["errors"] - stats[0]["errors"], 11)
        reviews = [s["review"] for s in stats[1:]]
        self.assertEqual(reviews, sorted(reviews))
        pairs = self.data["pairs"]
        self.assertEqual(pairs[62], [2, "3:1", [1] * 13])
        self.assertEqual(pairs[67][0], 2)
        self.assertEqual(pairs[67][2][0], 1)
        self.assertEqual(pairs[188][2][0], 0)
        self.assertEqual(sum(pairs[188][2][1:]), -4)
