import unittest
from collections import Counter

from analyze import ARCHIVE, load, paired_margins, sign_test, summary
from play import summarize


class MatchData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = load(ARCHIVE)
        cls.fresh = cls.groups["held-out", "final"]

    def test_splits_and_pairing(self):
        self.assertEqual(len(self.groups), 6)
        for (split, _), rows in self.groups.items():
            self.assertEqual(len(rows), 100)
            self.assertEqual(len(paired_margins(rows)), 50)
            start = 901 if split == "held-out" else 701
            self.assertEqual({r["layout"] for r in rows},
                             {f"RANDOM{k}" for k in range(start, start + 50)})
            self.assertTrue(all(r["seed"] == 0 and r["moves"] <= 300 for r in rows))

    def test_headline(self):
        self.assertEqual(summary(self.fresh), (21, 74, 5, 137, 89))
        scores = [(r["team_score"], r["opponent_score"]) for r in self.fresh]
        self.assertEqual(scores.count((0, 0)), 69)
        self.assertEqual(tuple(map(sum, zip(*scores))), (80, 33))

    def test_paired_test(self):
        margins = paired_margins(self.fresh)
        self.assertEqual(Counter((m > 0) - (m < 0) for m in margins), {1: 16, 0: 31, -1: 3})
        self.assertAlmostEqual(sign_test(margins), 0.004425048828125)
        self.assertIsNone(sign_test([0, 0]))

    def test_reject_bad_pairs(self):
        for bad in (self.fresh[:-1], self.fresh + self.fresh[:1]):
            with self.assertRaises(ValueError):
                paired_margins(bad)

    def test_blue_score_is_positive_for_blue(self):
        row = dict(status="ok", fault=None, agent_timeout=False, layout="sample",
                   score=-1, moves=2, seed=0)
        events = [
            dict(kind="start", food=[1], score=0),
            dict(kind="state", actor=1, food=[], score=0),
            dict(kind="state", actor=1, food=[], score=-1, moves=2, carried=[0]*4),
        ]
        match = summarize(row, events, "blue")
        self.assertEqual((match["team_picked"], match["team_score"], match["opponent_score"]),
                         (1, 1, 0))

    def test_reject_timeouts(self):
        with self.assertRaises(RuntimeError):
            summarize(dict(status="ok", fault=None, agent_timeout=True, layout="sample",
                           error="timeout"), [], "red")
