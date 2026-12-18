"""Load benchmark runs or export the per-game Vanilla and Sequential records for report v2."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ppo.experiments.feedback800.gap_study import WEIGHTS
from ppo.experiments.feedback800.protocol import (
    DEPTHS, MAX_TICKS, SEARCH_SEEDS, TRAINING_GAMES, TRAINING_SEEDS,
)


MATCHED = ("vanilla", "sequential")
MODELS = (*MATCHED, "feedback")
BOTS = ("random", "expand", "aggressive", "defend")
(SEED,) = TRAINING_SEEDS
ARCHIVE = Path(__file__).resolve().with_name("records")
FEEDBACK = ARCHIVE.parents[1] / "ppo/experiments/feedback800/gap_study/results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_record(folder, model, arm):
    config = read(folder / "config.json")
    last = json.loads((folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    game = config["game"]
    architecture = "raw" if model == "feedback" else model
    if (config["training"]["architecture"] != architecture
            or config["training"]["seed"] != SEED
            or last["completed_games"] != TRAINING_GAMES
            or config["experiment"]["gap_weight"] != WEIGHTS[arm]
            or (game["height"], game["width"], game["max_ticks"]) != (8, 8, MAX_TICKS)):
        raise ValueError(f"{folder}: expected the completed {model} {arm} training run")
    return {
        "policy_parameters": config["policy_parameters" if model == "feedback" else "parameters"],
        "seed": SEED, "completed_games": last["completed_games"], "updates": last["update"],
        "env_ticks": last["env_ticks"], "validation": last["validation"],
        "initial_sha256": sha256((folder / "initial.pt").read_bytes()).hexdigest(),
        "sha256": sha256((folder / "latest.pt").read_bytes()).hexdigest(),
    }


def game_record(row):
    """Keep individual match outcomes and the counters needed for Figures 2–5."""
    record = {key: row[key] for key in ("seed", "side", "ticks", "final_tiles")}
    opponent = row.get("opponent", "")
    if opponent:
        record["opponent"] = opponent
    if opponent.startswith("lookahead:"):
        record["cooperation"] = {}
        for team, metrics in row["cooperation"].items():
            counts = metrics["prior_counters"]
            if counts["ticks"] != row["ticks"]:
                raise ValueError(f"Incomplete counters for {team}, seed {row['seed']}")
            name = "feedback" if team == "raw" else team
            record["cooperation"][name] = {key: counts[key] for key in (
                "protection_successes", "protection_opportunities", "focus_decisive",
                "focus_opportunities", "visit_map",
            )}
    return record


def load_run(root, model, arm):
    if root is None and model in MATCHED:
        path = ARCHIVE / f"{model}-{arm}.jsonl"
        with path.open(encoding="utf-8") as stream:
            header = json.loads(next(stream))
            if (header["model"], header["arm"]) != (model, arm):
                raise ValueError(f"Unexpected run in {path}")
            return header["training"], [json.loads(line) for line in stream]

    feedback = model == "feedback"
    if feedback:
        base = (root / "feedback" if root is not None else FEEDBACK) / arm
        train, evaluation = base / f"seed{SEED}", base / "evaluation"
    else:
        train = root / "matched" / model / arm
        evaluation = root / "matched_evaluation" / model / arm
    training = training_record(train, model, arm)

    def batch(relative, depth=None):
        path = evaluation / relative
        data = read(path)
        checkpoint = data["checkpoint_sha256"] if feedback else data["checkpoints"][model]
        if (checkpoint != training["sha256"] or data["training_seed"] != SEED
                or data["gap_weight"] != WEIGHTS[arm] or (data["search"] or {}).get("depth") != depth):
            raise ValueError(f"{path}: inconsistent checkpoint, seed, weight or search depth")
        return [game_record(row) for row in data["rows"]]

    if feedback:
        rows = batch(f"final/same_state_seed{SEED}.json")
    else:
        rows = [row for bot in BOTS for row in batch(f"{bot}.json")]
    for depth, seed in product(sorted(DEPTHS), SEARCH_SEEDS):
        path = (f"search{depth}/seed{SEED}_pair{seed}.json" if feedback
                else f"lookahead{depth}/pair{seed}.json")
        rows.extend(batch(path, depth))
    return training, rows


def matched_duel(root, arm):
    if root is None:
        return read(ARCHIVE / f"duel-{arm}.json")
    data = read(root / "matched_evaluation/duel" / f"{arm}.json")
    if data["training_seed"] != SEED or data["gap_weight"] != WEIGHTS[arm]:
        raise ValueError(f"Incorrect training seed or reward in the {arm} duel")
    return {"checkpoints": data["checkpoints"], "rows": [game_record(row) for row in data["rows"]]}


def feedback_duel(root):
    return read((root / "feedback" if root is not None else FEEDBACK) / "duel.json")


def export_matched(root, output):
    """Regenerate compact inputs without copying model weights or machine-specific paths."""
    output.mkdir(parents=True, exist_ok=False)
    for model, arm in product(MATCHED, WEIGHTS):
        training, rows = load_run(root, model, arm)
        header = {"model": model, "arm": arm, "training": training}
        with (output / f"{model}-{arm}.jsonl").open("w", encoding="utf-8") as stream:
            for row in [header, *rows]:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    for arm in WEIGHTS:
        (output / f"duel-{arm}.json").write_text(
            json.dumps(matched_duel(root, arm), indent=2) + "\n", encoding="utf-8",
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_matched(args.runs, args.output)
