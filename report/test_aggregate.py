"""Regression checks for the numerical claims in report v2."""

from itertools import product
from unittest import TestCase

import numpy as np

from .aggregate import check_pairs, collect, cooperation
from .records import BOTS, MODELS, WEIGHTS


class ReportTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = collect()
        cls.policies = cls.data["policies"]

    def test_table_one(self):
        expected = [
            "10.94 0.00 0.00 9.38 5.08", "23.44 0.00 0.00 18.75 10.55",
            "34.38 0.00 0.00 23.44 14.45", "78.12 0.00 0.00 15.62 23.44",
            "62.50 0.00 0.00 25.00 21.88", "98.44 0.00 0.00 23.44 30.47",
        ]
        for (arm, model), scores in zip(product(WEIGHTS, MODELS), expected, strict=True):
            with self.subTest(model=model, arm=arm):
                run = self.policies[model][arm]
                self.assertEqual(run["training"]["completed_games"], 480)
                self.assertEqual(run["all_bots"]["games"], 128)
                rows = [run["bots"][bot] for bot in BOTS] + [run["all_bots"]]
                self.assertEqual([f"{100 * row['match_score']:.2f}" for row in rows], scores.split())

    def test_lookahead(self):
        matches = [self.policies[p][w]["search"][d]
                   for w, d, p in product(WEIGHTS, ("2", "4"), MODELS)]
        self.assertEqual(sum(r["losses"] for r in matches), 192)
        self.assertEqual([r["mean_ticks"] for r in matches], [
            501.5, 490.5625, 646.25, 458.375, 393.4375, 728.625,
            69.25, 105.5625, 67.25, 186.8125, 61.5625, 116.75,
        ])
        self.assertEqual([r["mean_territory_margin_tiles"] for r in matches], [
            -61.5, -60.625, -56.875, -63.375, -63.375, -55.25,
            -64, -63.75, -64, -64, -64, -63.5,
        ])
        counts = [(r["policy"]["cover_count"], r["policy"]["cover_opportunities"])
                  for r in matches[:6]]
        self.assertEqual(counts, [(784, 1286), (1428, 1907), (811, 1777),
                                  (1143, 1750), (876, 1336), (976, 2003)])

    def test_bootstrap(self):
        self.assertEqual(self.data["bootstrap_seed"], 20261203)
        self.assertEqual(self.data["bootstrap_resamples"], 20_000)
        team = self.policies["feedback"]["gap1over64"]["search"]["4"]["policy"]
        self.assertEqual(team["cover"], 399 / 476)
        self.assertEqual([round(100 * x, 1) for x in team["ci95"]], [14.5, 94.0])

    def test_duels(self):
        duels = self.data["duels"]
        for key, expected in [
            ("sequential_vs_vanilla_gap0", (14, 1, 1, 7.25)),
            ("sequential_vs_vanilla_gap1over64", (8, 0, 8, 1.75)),
            ("feedback_gap0_vs_gap1over64", (12, 0, 4, 6.625)),
        ]:
            row = duels[key]
            self.assertEqual((row["wins"], row["draws"], row["losses"],
                              row["mean_territory_margin_tiles"]), expected)
        self.assertGreater(min(duels["sequential_vs_vanilla_gap0"]["pair_gaps"]), 0)

    def test_occupancy_and_focus(self):
        games = [self.policies[p]["gap0"]["search"]["4"] for p in MODELS]
        teams = [game["policy"] for game in games]
        self.assertEqual([round(100 * t["slot_overlap"], 1) for t in teams], [88.6, 89.4, 93.8])
        self.assertEqual([round(t["mean_distinct_tiles"], 1) for t in teams], [44.1, 53.3, 59.4])
        counts = [(g[t]["focus_count"], g[t]["focus_opportunities"])
                  for t in ("policy", "opponent") for g in games]
        self.assertEqual(counts, [(0, 10), (0, 30), (2, 39), (19, 153), (5, 326), (8, 80)])

    def test_duplicate_color_is_rejected(self):
        game = {"seed": 43008, "side": "red", "ticks": 800, "final_tiles": [32, 32]}
        with self.assertRaisesRegex(ValueError, "seed and color"):
            check_pairs([game, game], [43008], "duplicate")

    def test_paired_counts_and_mirroring(self):
        rows = []
        for seed, side, successes, threats in [
            (43008, "red", 1, 1), (43008, "blue", 0, 3),
            (43009, "red", 0, 0), (43009, "blue", 0, 0),
        ]:
            visits = np.zeros((3, 8, 8), dtype=int)
            visits[:, 0, 0 if side == "red" else 7] = 1
            counters = {"visit_map": visits, "protection_successes": successes,
                        "protection_opportunities": threats, "focus_decisive": 0, "focus_opportunities": 0}
            rows.append({"seed": seed, "side": side, "cooperation": {"team": counters}})
        draws = np.array([[0, 0], [0, 1], [1, 1]])
        team = cooperation(rows, "team", draws)
        self.assertEqual(team["valid_resamples"], 2)
        self.assertEqual(team["ci95"], [0.25, 0.25])
        self.assertEqual(team["slot_visit_counts"][0][0][0], 4)
        opponent = cooperation(rows, "team", draws, opponent=True)
        self.assertEqual(opponent["slot_visit_counts"][0][0][7], 4)
