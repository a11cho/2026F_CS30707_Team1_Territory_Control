"""Measure paired proposal masking and play the archived lookahead opponents."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from ppo.cooperation_scenes import SceneTick, SceneTracker, summarize_scenes
from ppo.policy import policy_from_checkpoint
from ppo.rollout import FeedbackMatch, OPPONENTS, collect_tick
import territory_rl
from territory_rl.config import ExperimentConfig, GameConfig
from territory_rl.models import AGENT_IDS, Action

from .train import CONFIG, EXPERIMENT, GAME


SEARCH_DEPTHS = {"lookahead:2": 2, "lookahead:4": 4}
SIDES = ("red", "blue")
TEAMS = (AGENT_IDS[:3], AGENT_IDS[3:])
SEARCH_COMMIT = "c70ef5a040c7129d359e47565f6a57faa1cc404b"
REFERENCE_COMMIT = "ee338443749f30be8aaf7c70d97338a97ba3d1aa"
LOOKAHEAD_ROOT = Path(__file__).resolve().parents[3] / "lookahead"
REFERENCE_SHA256 = {
    "__init__.py": "e3a0ab2fee0d0a173eb0f75b697185e5938bd5db91b98811f654c0be52d29161",
    "search.py": "d5f5080f6163eb3d100ed976f5948f881d67d4ede7dfac67bb2a88f979d72554",
    "search_lookahead.py": "646ad8c3df30a438a4f448e5bde1e3b07a6535eb66ede0ac29b5cdf4fad75a6b",
    "state.py": "3db5da11691631d8b408c7e79e20d89a487ba9ec790275f024e62fa4fd5e9cc0",
    "teacher.py": "b65c822f5bce4f432934b5d9fce60f3dadd0eaff0a75a69bde49a5f93a9f8386",
}


def load_search(depth):
    """Use the bundled Lookahead and its original fork-capable simulation engine."""
    engine = LOOKAHEAD_ROOT / "engine"
    references = LOOKAHEAD_ROOT / "reference"
    for entry in (LOOKAHEAD_ROOT / "engine.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = entry.split("  ", 1)
        if sha256((engine / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bundled Lookahead engine differs from {SEARCH_COMMIT}: {path}")
    for name, digest in REFERENCE_SHA256.items():
        if sha256((references / "team_policy" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Prior lookahead reference differs for {name}")

    archived_path = engine / "territory_rl"
    if str(archived_path) not in territory_rl.__path__:
        territory_rl.__path__.append(str(archived_path))
    search_module = import_module("territory_rl.agents.mcts_opponents")
    metrics = import_module("territory_rl.agents.mcts_metrics")
    planner = search_module.make_lookahead(references, depth=depth)

    # Keep the actual match on PPO's engine. Only modeled future branches need fork().
    spec = spec_from_file_location("lookahead_archive", archived_path / "__init__.py",
                                   submodule_search_locations=[str(archived_path)])
    archived = module_from_spec(spec)
    sys.modules[spec.name] = archived
    spec.loader.exec_module(archived)
    rules = import_module("team_policy.search_lookahead")
    if Path(rules.__file__).resolve() != references / "team_policy/search_lookahead.py":
        raise RuntimeError("lookahead did not load from the archived reference")
    rules.TerritoryEnvironment = archived.TerritoryEnvironment
    rules.GameConfig = archived.GameConfig
    rules.ExperimentConfig = archived.ExperimentConfig
    rules.AgentState = import_module("lookahead_archive.agent").AgentState

    def plan(env, side, rng, trained_side=0):
        # The pinned planner's observe() consumes the per-agent tilemap view.
        view = SimpleNamespace(observe=env.observe_agent_view, experiment=env.experiment,
                               config=env.config)
        return planner(view, side, rng, trained_side)

    plan.settings = planner.settings
    return plan, metrics.CooperationMetrics, {
        "engine_commit": SEARCH_COMMIT,
        "reference_commit": REFERENCE_COMMIT,
        "reference_sha256": REFERENCE_SHA256,
        **planner.settings,
    }


class SearchOrders:
    def __init__(self, match, planner, seed):
        self.env = match.env.core
        self.side = int(match.team == "red")
        self.planner = planner
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 103]).spawn(2)[1])
        self.tick = -1
        self.orders = {}

    def act(self, agent, observation):
        if self.tick != self.env.tick:
            commands = self.planner(self.env, self.side, self.rng)
            self.orders = {}
            for aid, code in commands.items():
                action = Action(int(code))
                if not self.env.action_mask(aid)[action.index]:
                    raise RuntimeError(f"Lookahead returned a masked action for {aid}")
                self.orders[aid] = self.env.action_to_observation(action)
            self.tick = self.env.tick
        return self.orders[agent]


def start_game(game, experiment, opponent, seed, side, search):
    match = FeedbackMatch(game, experiment)
    match.reset(seed, side, "random" if search else opponent)
    record = {"opponent": opponent, "seed": seed, "side": side, "masking": Counter()}
    if search:
        planner, metrics_type, _ = search
        orders = SearchOrders(match, planner, seed)
        match.bots = {aid: SimpleNamespace(act=partial(orders.act, aid)) for aid in match.bots}
        record["metrics"] = metrics_type(match.env.core.snapshot())
        record["scenes"] = [SceneTracker(), SceneTracker()]
        record["moves"] = [Counter(), Counter()]
    return match, record


def count_movement(result, aids, counts):
    moves = [event for event in result.events if event.agent_id in aids and event.kind == "move"
             and event.reason != "killed_before_move"]
    contenders = Counter(event.position for event in moves if event.reason == "contested")
    counts["movement_attempts"] += len(moves)
    counts["moves_succeeded"] += sum(event.reason == "success" for event in moves)
    counts["allied_collision_moves"] += sum(size for size in contenders.values() if size >= 2)
    counts["deaths"] += sum(event.kind == "death" and event.agent_id in aids for event in result.events)
    counts["respawns"] += sum(event.kind == "respawn" and event.agent_id in aids for event in result.events)
    side = int(aids[0].startswith("blue"))
    for event in result.events:
        if event.kind == "capture" and event.new_owner == side:
            counts["captures"] += 1
            own, enemy = event.counts[side], event.counts[1 - side]
            counts["necessary_joint_captures"] += own >= 2 and own == enemy + 1


def record_cooperation(record, match, before, proposal):
    learner_side = int(match.team == "blue")
    result = match.env.last_result
    record["metrics"].update(before, result, match.env.core.snapshot())
    applied = match.env.core.last_decision[-1]["applied"]
    for team, aids in enumerate(TEAMS):
        # Lookahead issues final orders directly. Its proposal-conflict metric is undefined.
        proposals = proposal if team == learner_side else (Action.NOOP.index,) * 3
        record["scenes"][team].update(SceneTick(before, result, team, aids, proposals, applied))
        count_movement(result, aids, record["moves"][team])


def finish_record(record, match, search):
    result = match.env.last_result
    ours = int(match.team == "blue")
    record["ticks"] = result.tick
    record["final_tiles"] = [result.area_after[ours], result.area_after[1 - ours]]
    if search:
        metrics, scenes, movement = (record.pop(key) for key in ("metrics", "scenes", "moves"))
        record["cooperation"] = {}
        for label, team in (("raw", ours), (record["opponent"].replace(":", ""), 1 - ours)):
            prior = metrics.summary(team)
            scene = summarize_scenes(scenes[team].counts)
            if (prior["protection_successes"], prior["protection_opportunities"]) != (
                scene["cover"]["count"], scene["cover"]["opportunities"],
            ):
                raise RuntimeError("Cover counts disagree between the two existing trackers")
            if team != ours:
                del scene["conflicting_proposals"]
            record["cooperation"][label] = {
                "prior_counters": prior, "scenes": scene, "movement": dict(movement[team]),
            }
    return record


@torch.no_grad()
def run_games(policy, game, experiment, opponent, start, pairs, search):
    active = [start_game(game, experiment, opponent, seed, side, search)
              for seed in range(start, start + pairs) for side in SIDES]
    finished = []
    while active:
        matches = [match for match, _ in active]
        before = [match.env.core.snapshot() for match in matches]
        batch = collect_tick(policy, matches, greedy=True)
        latent = policy.encode(batch.state)
        own_slot = torch.eye(3, dtype=torch.bool).repeat(len(matches), 1)
        full = policy.action(latent, batch.proposals, batch.known, batch.action_mask).probs
        masked = policy.action(latent, batch.proposals, batch.known & own_slot, batch.action_mask).probs
        if not torch.equal(full.argmax(dim=-1), batch.action):
            raise RuntimeError("Replay did not recover the exact actions used in the match")
        alternate = masked.argmax(dim=-1)
        changed = batch.action != alternate
        available = batch.action_mask.sum(dim=-1) > 1
        if (changed & ~available).any():
            raise RuntimeError("A forced action changed under masking")
        tv = (full - masked).abs().sum(dim=-1) / 2
        waiting = []
        for index, (match, record) in enumerate(active):
            slots = slice(index * 3, (index + 1) * 3)
            changed_count = int(changed[slots].sum())
            totals = record["masking"]
            totals["ticks"] += 1
            totals["decisions"] += 3
            totals["decisions_with_choice"] += int(available[slots].sum())
            totals["changed_ticks"] += changed_count > 0
            totals["changed_decisions"] += changed_count
            totals["tv_sum"] += float(tv[slots].sum())
            proposal = batch.proposal[slots].tolist()
            if changed_count and "first_change" not in record:
                record["first_change"] = {
                    "tick": before[index].tick + 1,
                    "owner": before[index].owner.tolist(),
                    "positions": {agent.agent_id: agent.position for agent in before[index].agents if agent.alive},
                    "proposals": proposal,
                    "visible_actions": batch.action[slots].tolist(),
                    "masked_actions": alternate[slots].tolist(),
                    "legal_actions": batch.action_mask[slots].tolist(),
                }
            if search:
                record_cooperation(record, match, before[index], proposal)
            if batch.terminated[index]:
                finished.append(finish_record(record, match, search))
            else:
                waiting.append((match, record))
        active = waiting
    return sorted(finished, key=lambda row: (row["seed"], SIDES.index(row["side"])))


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["training"] != asdict(CONFIG):
        raise ValueError("use a raw checkpoint trained on the matched 480-game configuration")
    if GameConfig(**checkpoint["game"]) != GAME:
        raise ValueError("use a checkpoint from the 8x8, 800-tick training run")
    experiment = ExperimentConfig(**checkpoint["experiment"])
    if replace(experiment, gap_weight=EXPERIMENT.gap_weight) != EXPERIMENT:
        raise ValueError("the checkpoint uses a different reward or decision configuration")
    return checkpoint, experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=681000)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--opponents", choices=(*OPPONENTS, *SEARCH_DEPTHS), nargs="+", default=OPPONENTS)
    args = parser.parse_args()
    if args.pairs <= 0 or args.output.exists():
        parser.error("use at least one seed pair and a new output path")
    search_opponents = [opponent for opponent in args.opponents if opponent in SEARCH_DEPTHS]
    torch.set_num_threads(1)
    try:
        checkpoint, experiment = load_checkpoint(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    policy = policy_from_checkpoint(checkpoint)
    game = GAME
    searches = {
        opponent: load_search(SEARCH_DEPTHS[opponent])
        for opponent in search_opponents
    }
    rows = []
    for opponent in args.opponents:
        rows.extend(run_games(policy, game, experiment, opponent, args.seed, args.pairs, searches.get(opponent)))
        print(f"{opponent}: {2 * args.pairs} games", flush=True)
    search_settings = {opponent: refs[2] for opponent, refs in searches.items()}
    if len(search_settings) == 1:
        search_settings = next(iter(search_settings.values()))
    result = {
        "training_seed": checkpoint["training"]["seed"], "update": checkpoint["update"],
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "game": asdict(game), "gap_weight": experiment.gap_weight,
        "search": search_settings or None, "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
