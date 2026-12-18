"""Recompute Table 1, Figures 2–5 and the numerical results in report v2."""

from argparse import ArgumentParser
import csv
from itertools import combinations, product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from ppo.experiments.feedback800.gap_study import WEIGHTS
from ppo.experiments.feedback800.protocol import DEPTHS, MASKING_SEEDS, MAX_TICKS, SEARCH_SEEDS
from .records import BOTS, MATCHED, MODELS, feedback_duel, load_run, matched_duel


BOOTSTRAP_SEED = 20261203
BOOTSTRAP_RESAMPLES = 20_000
SIDES = ("red", "blue")


def check_pairs(rows, seeds, label):
    expected = set(product(seeds, SIDES))
    if len(rows) != len(expected) or {(r["seed"], r["side"]) for r in rows} != expected:
        raise ValueError(f"{label}: expected exactly one game per seed and color")
    for row in rows:
        tiles = row["final_tiles"]
        if not (1 <= row["ticks"] <= MAX_TICKS and len(tiles) == 2 and min(tiles) >= 0 and sum(tiles) == 64):
            raise ValueError(f"{label}: invalid game at seed {row['seed']}, side {row['side']}")


def scores(rows, *, reverse=False):
    margins = [a - b for a, b in (row["final_tiles"] for row in rows)]
    if reverse:
        margins = [-margin for margin in margins]
    wins = sum(margin > 0 for margin in margins)
    draws = margins.count(0)
    return {
        "games": len(rows), "wins": wins, "draws": draws, "losses": len(rows) - wins - draws,
        "match_score": (wins + 0.5 * draws) / len(rows),
        "mean_territory_margin_tiles": mean(margins), "mean_ticks": mean(r["ticks"] for r in rows),
    }


def cooperation(rows, team, draws, *, opponent=False):
    # Each bootstrap unit contains both colors. Pool counts before dividing.
    pairs = np.zeros((len(SEARCH_SEEDS), 4), dtype=np.int64)
    visits = []
    for row in rows:
        counts = row["cooperation"][team]
        pairs[SEARCH_SEEDS.index(row["seed"])] += [
            counts["protection_successes"], counts["protection_opportunities"],
            counts["focus_decisive"], counts["focus_opportunities"],
        ]
        visit = np.asarray(counts["visit_map"])
        if visit.shape != (3, 8, 8):
            raise ValueError(f"{team}: invalid visit map at seed {row['seed']}")
        # The saved side is the PPO side. Mirror whichever team played blue.
        visits.append(visit[:, :, ::-1] if (row["side"] == "blue") != opponent else visit)

    successes, threats, decisive, opportunities = map(int, pairs.sum(axis=0))
    samples = pairs[draws, :2].sum(axis=1)
    valid = samples[samples[:, 1] > 0]
    interval = np.percentile(valid[:, 0] / valid[:, 1], [2.5, 97.5]).tolist() if len(valid) else None
    pooled = np.sum(visits, axis=0)
    totals = pooled.sum(axis=(1, 2), keepdims=True)
    if np.any(totals == 0):
        raise ValueError(f"{team}: missing visits for at least one slot")
    probabilities = pooled / totals
    return {
        "cover_count": successes, "cover_opportunities": threats,
        "cover": successes / threats if threats else None, "ci95": interval,
        "valid_resamples": len(valid), "focus_count": decisive, "focus_opportunities": opportunities,
        "slot_overlap": mean(float(np.minimum(a, b).sum()) for a, b in combinations(probabilities, 2)),
        "mean_distinct_tiles": mean(int(np.any(v, axis=0).sum()) for v in visits),
        "slot_visit_counts": pooled.tolist(), "slot_visit_probabilities": probabilities.tolist(),
    }


def summarize_run(root, model, arm, draws):
    training, rows = load_run(root, model, arm)
    label = f"{model}/{arm}"
    bots, bot_rows, search = {}, [], {}
    for bot in BOTS:
        games = [r for r in rows if r["opponent"] == bot]
        check_pairs(games, MASKING_SEEDS, f"{label}/{bot}")
        bots[bot] = scores(games)
        bot_rows.extend(games)
    for depth in sorted(DEPTHS):
        games = [r for r in rows if r["opponent"] == f"lookahead:{depth}"]
        check_pairs(games, SEARCH_SEEDS, f"{label}/lookahead{depth}")
        search[str(depth)] = {
            **scores(games), "policy": cooperation(games, model, draws),
            "opponent": cooperation(games, f"lookahead{depth}", draws, opponent=True),
        }
    if len(rows) != len(bot_rows) + sum(r["games"] for r in search.values()):
        raise ValueError(f"{label}: unexpected opponent")
    return {"training": training, "bots": bots, "all_bots": scores(bot_rows), "search": search}


def collect(root=None):
    # Reuse the same draws for both teams, all policies, weights and horizons.
    n = len(SEARCH_SEEDS)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))
    runs = {p: {w: summarize_run(root, p, w, draws) for w in WEIGHTS} for p in MODELS}
    duels = {}
    for arm in WEIGHTS:
        data = matched_duel(root, arm)
        if any(data["checkpoints"][p] != runs[p][arm]["training"]["sha256"] for p in MATCHED):
            raise ValueError(f"{arm}: duel uses different Vanilla or Sequential checkpoints")
        rows = data["rows"]
        check_pairs(rows, SEARCH_SEEDS, f"duel/{arm}")
        # The evaluator records Vanilla first. Figure 3 uses Sequential's perspective.
        duels[f"sequential_vs_vanilla_{arm}"] = {
            **scores(rows, reverse=True),
            "pair_gaps": [
                mean(r["final_tiles"][1] - r["final_tiles"][0] for r in rows if r["seed"] == seed)
                for seed in SEARCH_SEEDS
            ],
        }
    data = feedback_duel(root)
    for arm in WEIGHTS:
        if data["checkpoints"][arm]["sha256"] != runs["feedback"][arm]["training"]["sha256"]:
            raise ValueError(f"{arm}: duel uses a different Feedback checkpoint")
    check_pairs(data["rows"], SEARCH_SEEDS, "feedback/duel")
    duels["feedback_gap0_vs_gap1over64"] = scores(data["rows"])
    return {"bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": len(draws),
            "policies": runs, "duels": duels}


def csv_rows(data):
    for arm, model in product(WEIGHTS, MODELS):
        run = data["policies"][model][arm]
        for bot, row in run["bots"].items():
            yield model, arm, bot, row
        yield model, arm, "all_bots", run["all_bots"]
        for depth, row in run["search"].items():
            yield model, arm, f"lookahead{depth}", row
    for arm in WEIGHTS:
        yield "sequential", arm, "vanilla", data["duels"][f"sequential_vs_vanilla_{arm}"]
    yield "feedback", "gap0", "feedback_gap1over64", data["duels"]["feedback_gap0_vs_gap1over64"]


def write_csv(path, data):
    fields = ["policy", "weight", "opponent", "games", "wins", "draws", "losses",
              "score_pct", "tile_gap", "ticks"]
    for prefix in ("", "opponent_"):
        fields.extend(prefix + key for key in (
            "cover_successes", "threats", "cover_pct", "ci_low_pct", "ci_high_pct",
            "overlap_pct", "distinct_tiles", "decisive_focus", "focus_opportunities",
        ))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for model, arm, opponent, row in csv_rows(data):
            values = [model, arm, opponent, row["games"], row["wins"], row["draws"], row["losses"],
                      100 * row["match_score"], row["mean_territory_margin_tiles"], row["mean_ticks"]]
            if "policy" in row:
                for team in (row["policy"], row["opponent"]):
                    cover = 100 * team["cover"] if team["cover"] is not None else None
                    ci = [100 * v for v in team["ci95"]] if team["ci95"] else [None, None]
                    values.extend([team["cover_count"], team["cover_opportunities"], cover, *ci,
                                   100 * team["slot_overlap"], team["mean_distinct_tiles"],
                                   team["focus_count"], team["focus_opportunities"]])
            writer.writerow(values + [None] * (len(fields) - len(values)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="fresh run root (default: bundled game records)")
    parser.add_argument("--output", type=Path, required=True, help="directory for recomputed.json and metrics.csv")
    args = parser.parse_args()
    try:
        data = collect(args.runs)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.error(f"Cannot read a complete benchmark: {error}")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = args.output / "recomputed.json"
    summary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(args.output / "metrics.csv", data)
    print("Table 1 (%)       random  expand  aggressive  defend     all")
    for arm, model in product(WEIGHTS, MODELS):
        run = data["policies"][model][arm]
        values = [r["match_score"] * 100 for r in [*run["bots"].values(), run["all_bots"]]]
        weight = "0" if arm == "gap0" else "1/64"
        print(f"{model:10} {weight:4} {values[0]:7.2f} {values[1]:7.2f} {values[2]:11.2f} "
              f"{values[3]:7.2f} {values[4]:7.2f}")
    print(f"Wrote {summary} and {args.output / 'metrics.csv'}")


if __name__ == "__main__":
    main()
