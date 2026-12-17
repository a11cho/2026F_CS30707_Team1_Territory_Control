"""Score the matched checkpoints with the archived Feedback opponents and trackers."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from ppo.cooperation_scenes import SceneTracker
from ppo.experiments.feedback800.evaluate import (
    SearchOrders, finish_record, load_search, record_cooperation,
)
from ppo.experiments.feedback800.protocol import DEPTHS, MASKING_SEEDS, SEARCH_SEEDS
from ppo.rollout import OPPONENTS
from territory_rl.environment import TerritoryEnvironment
from territory_rl.models import Action

from .train_matched import (
    CONFIG, GAME, POLICIES, SIDES, WEIGHTS, Match, TeamView, collect_tick,
    experiment_for, inputs_for, model_config,
)


def load_policy(path, name, arm):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert (checkpoint["policy_name"], checkpoint["arm"]) == (name, arm)
    last_metrics = json.loads(path.with_name("metrics.jsonl").read_text().splitlines()[-1])
    assert last_metrics["completed_games"] == CONFIG.completed_games
    assert last_metrics["update"] == checkpoint["update"]
    policy = POLICIES[name](model_config())
    policy.load_state_dict(checkpoint["policy"])
    return policy.eval()


def archived_view(match, result=None):
    return SimpleNamespace(team=match.team, env=SimpleNamespace(core=match.env, last_result=result))


def create_record(match, opponent, metrics_type):
    return {
        "opponent": opponent, "seed": match.seed, "side": match.team,
        "metrics": metrics_type(match.state),
        "scenes": [SceneTracker(), SceneTracker()], "moves": [Counter(), Counter()],
    }


def finish_evaluation(record, match, step, name):
    row = finish_record(record, archived_view(match, step), True)
    row["cooperation"][name] = row["cooperation"].pop("raw")
    # The two attached policies submit final actions in a single decision round.
    row["cooperation"][name]["scenes"].pop("conflicting_proposals", None)
    return row


@torch.no_grad()
def matches(policy, name, arm, opponent, seeds, search, metrics_type):
    experiment = experiment_for(policy, WEIGHTS[arm])
    active = []
    for seed, team in product(seeds, SIDES):
        match = Match(GAME, experiment)
        match.reset(seed, team, "random" if search else opponent)
        if search:
            ordered = SearchOrders(archived_view(match), search[0], seed)
            enemy_ids = TeamView(match.env, 1 - match.side).learners
            match.bots = [
                SimpleNamespace(act=lambda obs, agent=agent, orders=ordered: orders.act(agent, obs))
                for agent in enemy_ids
            ]
        active.append((match, create_record(match, opponent, metrics_type)))
    finished = []
    while active:
        previous = [match.state for match, _ in active]
        tick = collect_tick(policy, [match for match, _ in active], greedy=True)
        pending = []
        for (match, record), before, step in zip(active, previous, tick.results, strict=True):
            record_cooperation(record, archived_view(match, step), before, (Action.NOOP.index,) * 3)
            if step.terminated:
                finished.append(finish_evaluation(record, match, step, name))
            else:
                pending.append((match, record))
        active = pending
    return sorted(finished, key=lambda row: (row["seed"], SIDES.index(row["side"])))


@torch.no_grad()
def duel(vanilla, sequential, arm, seed, vanilla_side, metrics_type):
    experiment = experiment_for(sequential, WEIGHTS[arm])
    env = TerritoryEnvironment(GAME, experiment)
    state = env.reset(seed)
    teams = [TeamView(env, side) for side in range(2)]
    policies = [vanilla, sequential] if vanilla_side == 0 else [sequential, vanilla]
    tracked = teams[vanilla_side]
    tracked.seed = seed
    tracked.state = state
    record = create_record(tracked, "sequential", metrics_type)
    while not state.terminated:
        env.begin_decision()
        for policy, view in zip(policies, teams, strict=True):
            view.state = state
            policy.collect_actions([view], inputs_for([view]), greedy=True)
        step = env.finish_decision_round()
        record_cooperation(record, archived_view(tracked, step), state, (Action.NOOP.index,) * 3)
        state = env.snapshot()
    return finish_evaluation(record, tracked, step, "vanilla")


def initialize(kernels):
    torch.set_num_threads(1)
    global searches, metrics_class
    searches = {depth: load_search(depth) for depth in DEPTHS}
    metrics_class = searches[2][1]
    if kernels:
        from lookahead.speed_search import activate
        activate(kernels)


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def evaluate_task(task):
    name, arm, opponent, seeds, train_root, output = task
    path = train_root / name / arm / "latest.pt"
    checksums = {name: sha256(path.read_bytes()).hexdigest()}
    if opponent == "sequential-duel":
        other_path = train_root / "sequential" / arm / "latest.pt"
        checksums["sequential"] = sha256(other_path.read_bytes()).hexdigest()
    if output.exists():
        saved = json.loads(output.read_text())
        assert saved["checkpoints"] == checksums
        assert len(saved["rows"]) == len(seeds) * len(SIDES)
        assert {(row["seed"], row["side"]) for row in saved["rows"]} == set(product(seeds, SIDES))
        return output, len(saved["rows"])
    policy = load_policy(path, name, arm)
    metadata = None
    if opponent == "sequential-duel":
        other = load_policy(other_path, "sequential", arm)
        rows = [duel(policy, other, arm, seed, side, metrics_class) for seed, side in product(seeds, (0, 1))]
    else:
        search = searches[int(opponent[-1])] if opponent.startswith("lookahead:") else None
        rows = matches(policy, name, arm, opponent, seeds, search, metrics_class)
        if search:
            metadata = search[2]
    publish(output, {
        "policy": name, "arm": arm, "training_seed": CONFIG.seed, "gap_weight": WEIGHTS[arm],
        "checkpoints": checksums, "search": metadata, "rows": rows,
    })
    return output, len(rows)


def tasks(train_root, result_root, name, arm, mode):
    for policy, weight in product(POLICIES, WEIGHTS):
        if (name and name != policy) or (arm and arm != weight):
            continue
        folder = result_root / policy / weight
        if mode in ("all", "search"):
            for depth, seed in product(DEPTHS, SEARCH_SEEDS):
                output = folder / f"lookahead{depth}" / f"pair{seed}.json"
                yield policy, weight, f"lookahead:{depth}", [seed], train_root, output
        if mode in ("all", "bots"):
            for opponent in OPPONENTS:
                yield policy, weight, opponent, MASKING_SEEDS, train_root, folder / f"{opponent}.json"
        if mode in ("all", "duel") and policy == "vanilla":
            yield policy, weight, "sequential-duel", SEARCH_SEEDS, train_root, result_root / "duel" / f"{weight}.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kernels", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--arm", choices=WEIGHTS)
    parser.add_argument("--mode", choices=("all", "search", "bots", "duel"), default="all")
    args = parser.parse_args()
    kernels = args.kernels.resolve() if args.kernels else None
    jobs = list(tasks(args.training.resolve(), args.output.resolve(), args.policy, args.arm, args.mode))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(kernels,)) as workers:
        results = {workers.submit(evaluate_task, task): task[-1] for task in jobs}
        errors = []
        for done in as_completed(results):
            try:
                path, games = done.result()
                print(f"{path.relative_to(args.output.resolve())}: {games} games", flush=True)
            except Exception as error:
                errors.append(results[done])
                print(f"{results[done]}: {error!r}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} evaluation batches failed")


if __name__ == "__main__":
    main()
