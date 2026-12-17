"""Train the attached Vanilla or Sequential policy on the archived Feedback budget.

Run from the submission root as a Python module.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
from itertools import count
import json
from pathlib import Path
from time import monotonic
import tomllib
from typing import NamedTuple

import numpy as np
import torch

from . import arena
from .policy import VanillaPolicy
from ppo.experiments.feedback800.train import CONFIG, EXPERIMENT, GAME
from ppo.rollout import generalized_advantage
from .ppo_update import update
from .sequential_policy import SequentialPolicy
from territory_rl.controller import FrontierController, RandomController
from territory_rl.environment import TerritoryEnvironment
from territory_rl.models import AGENT_IDS, Action


POLICIES = {"vanilla": VanillaPolicy, "sequential": SequentialPolicy}
WEIGHTS = {"gap0": 0.0, "gap1over64": 1 / 64}
SIDES = ("red", "blue")


def model_config():
    path = Path(arena.__file__).with_name("experiment") / "exp1/config.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def experiment_for(policy, gap_weight):
    return replace(
        EXPERIMENT, decision_strategy=policy.strategy, gap_weight=gap_weight,
        observation_window_size=2 * max(GAME.height, GAME.width) - 1,
    )


class TeamView:
    def __init__(self, env, side):
        self.env = env
        self.side = side
        self.team = SIDES[side]
        self.learners = AGENT_IDS[3 * side:3 * side + 3]

    def publish(self, index, action_index):
        world_action = arena.reflect(Action.from_index(action_index), self.side)
        self.env.agent_session(self.team, index).submit_action(
            self.env.action_to_observation(world_action)
        )

    def committed(self, index):
        # The observation calls this same visibility filter. The rest of the
        # observation is frozen for this tick and is already in the actor batch.
        return self.env._collector.context(self.learners[index])[0]


class Match(TeamView):
    def __init__(self, game, experiment):
        super().__init__(TerritoryEnvironment(game, experiment), 0)

    def reset(self, seed, team, opponent):
        self.side = SIDES.index(team)
        self.team = team
        self.enemy = SIDES[1 - self.side]
        self.learners = AGENT_IDS[3 * self.side:3 * self.side + 3]
        self.state = self.env.reset(seed=seed)
        self.seed = seed
        self.opponent = opponent
        self.bot_seeds = np.random.SeedSequence(seed, spawn_key=(1,)).generate_state(3).tolist()
        self.bots = [
            RandomController(bot_seed) if opponent == "random"
            else FrontierController(bot_seed, style=opponent, tile_encoding=self.env.experiment.tile_encoding)
            for bot_seed in self.bot_seeds
        ]

    def begin(self):
        self.bot_actions = [
            bot.act(self.env.observe_agent_view(self.enemy, slot)) for slot, bot in enumerate(self.bots)
        ]
        self.env.begin_decision()
        if self.side == 1:
            self.submit_bots()

    def submit_bots(self):
        for slot, action in enumerate(self.bot_actions):
            self.env.agent_session(self.enemy, slot).submit_action(action)

    def finish(self):
        if self.side == 0:
            self.submit_bots()
        result = self.env.finish_decision_round()
        self.state = self.env.snapshot()
        return result


class Tick(NamedTuple):
    inputs: tuple
    context: torch.Tensor
    actions: torch.Tensor
    log_probabilities: torch.Tensor
    values: torch.Tensor
    results: list


def inputs_for(matches):
    return tuple(torch.stack(column) for column in zip(*(arena.features(match) for match in matches), strict=True))


@torch.no_grad()
def collect_tick(policy, matches, *, greedy=False):
    inputs = inputs_for(matches)
    for match in matches:
        match.begin()
    context, actions, log_probabilities, values = policy.collect_actions(matches, inputs, greedy=greedy)
    return Tick(inputs, context, actions, log_probabilities, values, [match.finish() for match in matches])


def prepare_update(rollout, bootstrap, cfg):
    values = torch.stack([tick.values.flatten() for tick, _, _ in rollout])
    rewards = torch.tensor([rewards for _, rewards, _ in rollout]).flatten(1)
    terminated = torch.tensor([done for _, _, done in rollout]).repeat_interleave(3, dim=1)
    advantage = generalized_advantage(
        rewards, values, terminated, bootstrap.flatten(), cfg.gamma, cfg.gae_lambda,
    )
    columns = zip(*[
        (*tick.inputs, tick.context, tick.actions, tick.log_probabilities) for tick, _, _ in rollout
    ], strict=True)
    return (
        *(torch.cat([value.flatten(0, 1) for value in column]) for column in columns),
        advantage.flatten(), (advantage + values).flatten(),
    )


@torch.no_grad()
def validate(policy, experiment, cfg):
    by_opponent = {}
    for opponent in cfg.opponents:
        active = []
        for seed in range(cfg.validation_seed, cfg.validation_seed + cfg.validation_pairs):
            for side in SIDES:
                match = Match(GAME, experiment)
                match.reset(seed, side, opponent)
                active.append(match)
        gaps = []
        while active:
            tick = collect_tick(policy, active, greedy=True)
            remaining = []
            for match, result in zip(active, tick.results, strict=True):
                if result.terminated:
                    gaps.append(result.area_after[match.side] - result.area_after[1 - match.side])
                else:
                    remaining.append(match)
            active = remaining
        by_opponent[opponent] = {
            "games": len(gaps), "wins": sum(gap > 0 for gap in gaps),
            "draws": sum(gap == 0 for gap in gaps), "losses": sum(gap < 0 for gap in gaps),
            "mean_area_gap": float(np.mean(gaps)),
        }
    metrics = Counter()
    for result in by_opponent.values():
        metrics.update({key: value for key, value in result.items() if key != "mean_area_gap"})
    return {
        "by_opponent": by_opponent, "overall": {
            **metrics,
            "game_score": (metrics["wins"] + 0.5 * metrics["draws"]) / metrics["games"],
            "mean_area_gap": float(np.mean([row["mean_area_gap"] for row in by_opponent.values()])),
        },
    }


def save_checkpoint(path, policy, metadata, update_number):
    temp = path.with_suffix(".tmp")
    torch.save({**metadata, "policy": policy.state_dict(), "update": update_number}, temp)
    temp.replace(path)


def train(name, arm, output):
    # Architecture-specific message gradients and two-stage likelihoods are
    # intrinsic to Feedback. A single legal action is sampled per learner here.
    cfg = CONFIG
    config = model_config()
    torch.manual_seed(cfg.seed)
    policy = POLICIES[name](config)
    experiment = experiment_for(policy, WEIGHTS[arm])
    opt = config["ppo"]
    for setting in ("learning_rate", "gamma", "gae_lambda", "epochs", "minibatch_size",
                    "clip", "entropy_coef", "value_coef"):
        assert opt[setting] == getattr(cfg, setting), setting
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate, eps=opt["adam_epsilon"])
    rng = np.random.default_rng(cfg.seed)
    matches = [Match(GAME, experiment) for _ in range(cfg.num_envs)]
    metadata = {
        "policy_name": name, "arm": arm, "game": asdict(GAME), "architecture": config["model"],
        "experiment": asdict(experiment),
        "training": {**asdict(cfg), "architecture": name, "backpropagate_messages": False},
        "optimizer": opt,
        "parameters": sum(value.numel() for value in policy.parameters()),
        "numpy": np.__version__, "torch": str(torch.__version__),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    save_checkpoint(output / "initial.pt", policy, metadata, 0)
    started = completed = env_ticks = 0
    start = monotonic()
    with (output / "metrics.jsonl").open("w", encoding="utf-8") as log, \
            (output / "episodes.jsonl").open("w", encoding="utf-8") as episodes:
        def reset(match, team):
            nonlocal started
            match.reset(int(rng.integers(0, 2**32)), team, str(rng.choice(cfg.opponents)))
            started += 1
            match.number = started

        for i, match in enumerate(matches):
            reset(match, SIDES[i % 2])

        for update_number in count():
            row = {"update": update_number}
            if update_number:
                rollout = []
                for _ in range(cfg.rollout_ticks):
                    tick = collect_tick(policy, matches)
                    rewards = [
                        [result.rewards[agent] for agent in match.learners]
                        for match, result in zip(matches, tick.results, strict=True)
                    ]
                    done = [result.terminated for result in tick.results]
                    rollout.append((tick, rewards, done))
                    env_ticks += len(matches)
                    active = []
                    for match, result in zip(matches, tick.results, strict=True):
                        if result.terminated:
                            completed += 1
                            episodes.write(json.dumps({
                                "game_number": match.number, "seed": match.seed, "bot_seeds": match.bot_seeds,
                                "opponent": match.opponent, "side": match.team, "ticks": result.tick,
                                "final_tiles": [result.area_after[match.side], result.area_after[1 - match.side]],
                            }) + "\n")
                            if started == cfg.completed_games:
                                continue
                            reset(match, SIDES[1 - match.side])
                        active.append(match)
                    if len(active) != len(matches):
                        break
                with torch.no_grad():
                    bootstrap = policy.value(*(value.flatten(0, 1) for value in inputs_for(matches)[:3]))
                row.update(update(policy, optimizer, [prepare_update(rollout, bootstrap, cfg)], opt))
                matches = active
            finished = not matches
            row.update(env_ticks=env_ticks, completed_games=completed,
                       started_games=started, elapsed_seconds=monotonic() - start)
            if update_number % cfg.eval_every == 0 or finished:
                print(f"{name} {arm} update {update_number}: {completed}/480 games, {env_ticks} ticks", flush=True)
                row["validation"] = validate(policy, experiment, cfg)
                save_checkpoint(output / "latest.pt", policy, metadata, update_number)
            log.write(json.dumps(row) + "\n")
            log.flush()
            episodes.flush()
            if finished:
                assert started == completed == cfg.completed_games
                print(f"{name} {arm} completed {completed} games in {monotonic() - start:.1f}s", flush=True)
                break


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("arm", choices=WEIGHTS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.policy, args.arm, args.output)
