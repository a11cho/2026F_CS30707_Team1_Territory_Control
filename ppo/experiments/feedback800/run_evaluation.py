"""Evaluate the frozen 800-tick checkpoints on the paired benchmark suite."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from ppo.rollout import OPPONENTS

from .evaluate import SEARCH_COMMIT, REFERENCE_COMMIT, SIDES
from .protocol import DEPTHS, MASKING_SEEDS, SEARCH_SEEDS, TRAINING_GAMES, TRAINING_SEEDS
from .train import EXPERIMENT, GAME


@dataclass(frozen=True)
class MatchBatch:
    training_seed: int
    first_seed: int
    pairs: int
    depth: int | None = None

    @property
    def opponents(self):
        return OPPONENTS if self.depth is None else (f"lookahead:{self.depth}",)

    @property
    def result_path(self):
        if self.depth is None:
            return Path("final") / f"same_state_seed{self.training_seed}.json"
        return Path(f"search{self.depth}") / f"seed{self.training_seed}_pair{self.first_seed}.json"


def read_batch(path, batch, checkpoint, update, gap_weight):
    report = json.loads(path.read_text())
    search = report["search"]
    if report["game"] != asdict(GAME) or report["training_seed"] != batch.training_seed:
        raise ValueError(f"{path.name} has the wrong game or training seed")
    if report["update"] != update or report["checkpoint_sha256"] != sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError(f"{path.name} must evaluate the final checkpoint")
    if report.get("gap_weight", EXPERIMENT.gap_weight) != gap_weight:
        raise ValueError(f"{path.name} used a different gap weight")
    if batch.depth is None:
        if search is not None:
            raise ValueError(f"{path.name} must use the non-search opponents")
    elif (search["depth"], search["engine_commit"], search["reference_commit"]) != (
        batch.depth, SEARCH_COMMIT, REFERENCE_COMMIT
    ):
        raise ValueError(f"{path.name} used a different archived search opponent")
    expected = set(product(batch.opponents, range(batch.first_seed, batch.first_seed + batch.pairs), SIDES))
    rows = report["rows"]
    if len(rows) != len(expected) or {(r["opponent"], r["seed"], r["side"]) for r in rows} != expected:
        raise ValueError(f"{path.name} is missing matched seeds or colors")
    for row in rows:
        if not 1 <= row["ticks"] <= GAME.max_ticks or sum(row["final_tiles"]) != GAME.height * GAME.width:
            raise ValueError(f"{path.name} contains an invalid game duration or final board")
        if row["masking"]["decisions"] != row["ticks"] * 3:
            raise ValueError(f"{path.name} is missing proposal-masking decisions")
    return report


def play(batch, root):
    run = root / f"seed{batch.training_seed}"
    last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    if last["completed_games"] != TRAINING_GAMES:
        raise ValueError(f"Training has not completed {TRAINING_GAMES} games in {run.name}")
    gap_weight = json.loads((run / "config.json").read_text())["experiment"]["gap_weight"]
    checkpoint = run / "latest.pt"
    destination = root / "evaluation" / batch.result_path
    if destination.exists():
        report = read_batch(destination, batch, checkpoint, last["update"], gap_weight)
        return f"{batch.result_path}: {len(report['rows'])} existing games verified"
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as staging:
        output = Path(staging) / destination.name
        command = [sys.executable, "-B", "-u", "-m", "ppo.experiments.feedback800.evaluate", str(checkpoint),
                   "--seed", str(batch.first_seed), "--pairs", str(batch.pairs), "--opponents", *batch.opponents,
                   "--output", str(output)]
        with destination.with_suffix(".log").open("a", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=2700, check=True)
        report = read_batch(output, batch, checkpoint, last["update"], gap_weight)
        output.replace(destination)
    ticks = [row["ticks"] for row in report["rows"]]
    return (f"{batch.result_path}: {len(ticks)} games, {min(ticks)}–{max(ticks)} ticks "
            f"in {monotonic() - start:.1f}s")


def batches():
    yield from (MatchBatch(seed, MASKING_SEEDS[0], len(MASKING_SEEDS)) for seed in TRAINING_SEEDS)
    for depth, pair, seed in product(DEPTHS, SEARCH_SEEDS, TRAINING_SEEDS):
        yield MatchBatch(seed, pair, 1, depth)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("use at least one worker")
    root = args.run.resolve()
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        pending = {workers.submit(play, batch, root): batch for batch in batches()}
        failed = []
        for future in as_completed(pending):
            try:
                print(future.result(), flush=True)
            except Exception as error:
                batch = pending[future]
                failed.append(batch.result_path)
                print(f"{batch.result_path}: {error}", file=sys.stderr, flush=True)
        if failed:
            raise RuntimeError(f"{len(failed)} match batches failed. See the per-batch logs.")


if __name__ == "__main__":
    main()
