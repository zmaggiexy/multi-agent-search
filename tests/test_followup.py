import unittest
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from analyze import compare, load, paired_margins, summary
from chart import temperature_svg


class FollowUp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = load()
        cls.selected = cls.groups["comparison", "softmax-1"]

    def test_layout_coverage(self):
        ranges = {"comparison": (901, 1101), "diagnostic": (901,), "direct": (1301,)}
        self.assertEqual(Counter(split for split, _ in self.groups),
                         {"comparison": 23, "diagnostic": 9, "direct": 1})
        for (split, variant), rows in self.groups.items():
            with self.subTest(split=split, variant=variant):
                expected = {f"RANDOM{j}" for start in ranges[split] for j in range(start, start+50)}
                self.assertEqual({r["layout"] for r in rows}, expected)
                self.assertEqual(len(paired_margins(rows)), len(expected))
                self.assertTrue(all(0 < r["moves"] <= 300 and r["seed"] == 0 for r in rows))

    def test_current_policy(self):
        rows = load(Path(__file__).resolve().parents[1] / "data" / "current.csv")["comparison", "current"]
        self.assertEqual(summary(rows), (77, 106, 17, 337, 157))
        self.assertEqual(sum(r["team_score"] == r["opponent_score"] == 0 for r in rows), 102)
        self.assertEqual([sum(r[field] for r in rows)
                          for field in ("team_score", "opponent_score")], [198, 73])
        greedy = load(Path(__file__).resolve().parents[1] / "data" / "greedy.csv")["comparison", "greedy"]
        self.assertEqual(compare(rows, greedy), (23, -16, 61))

    def test_greedy_baseline(self):
        rows = load(Path(__file__).resolve().parents[1] / "data" / "greedy.csv")["comparison", "greedy"]
        self.assertEqual(summary(rows), (65, 119, 16, 314, 167))
        self.assertEqual(sum(r["team_score"] == r["opponent_score"] == 0 for r in rows), 118)
        self.assertEqual([sum(r[field] for r in rows)
                          for field in ("team_score", "opponent_score")], [158, 65])
        self.assertEqual(compare(rows, self.selected), (-14, -33, 4))

    def test_previous_release(self):
        self.assertEqual(summary(self.selected), (70, 118, 12, 328, 154))
        self.assertEqual(sum(r["team_score"] == r["opponent_score"] == 0 for r in self.selected), 115)
        self.assertEqual([sum(r[field] for r in self.selected)
                          for field in ("team_score", "opponent_score")], [168, 51])

    def test_direct_matchup(self):
        direct = self.groups["direct", "softmax-1"]
        self.assertEqual(summary(direct), (10, 79, 11, 109, 112))
        self.assertEqual(Counter((m > 0) - (m < 0) for m in paired_margins(direct)),
                         {1: 7, 0: 36, -1: 7})
        with self.assertRaises(ValueError):
            compare(self.selected, direct)

    def test_paired_change_and_input_order(self):
        original = self.groups["comparison", "original"]
        self.assertEqual(compare(self.selected[::-1], original), (59, 21, 96))
        self.assertEqual(compare(self.selected, self.groups["comparison", "minimax"]), (49, 15, 84))
        self.assertEqual(compare(self.groups["comparison", "return"], self.selected), (7, 0, 16))

    def test_temperature_chart(self):
        svg = temperature_svg(self.groups)
        ElementTree.fromstring(svg)
        saved = Path(__file__).resolve().parents[1] / "docs" / "temperature.svg"
        self.assertEqual(saved.read_text(encoding="utf-8"), svg)
        totals = [summary(self.groups["comparison", "softmax-" + t])[3]
                  for t in ("0.1", "0.25", "0.5", "1", "2", "5")]
        self.assertEqual(totals, [312, 291, 320, 328, 265, 244])
