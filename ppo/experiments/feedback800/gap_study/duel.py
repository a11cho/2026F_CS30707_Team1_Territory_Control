"""Play the two final gap-weight checkpoints against each other in both colors."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from ppo.policy import action_masks, encode_proposals, policy_from_checkpoint
from territory_rl.models import Action
from territory_rl.parallel_env import TerritoryParallelEnv

from ..evaluate import SIDES, TEAMS, load_checkpoint
from ..protocol import SEARCH_SEEDS, TRAINING_GAMES, TRAINING_SEEDS
from ..train import EXPERIMENT, GAME
from . import WEIGHTS


def load_pair(root):
    policies, metadata, initial_states = [], {}, []
    for arm, weight in WEIGHTS.items():
        folder = root / arm / f"seed{TRAINING_SEEDS[0]}"
        last = json.loads((folder / "metrics.jsonl").read_text().splitlines()[-1])
        initial_path, final_path = (folder / name for name in ("initial.pt", "latest.pt"))
        initial, initial_experiment = load_checkpoint(initial_path)
        final, final_experiment = load_checkpoint(final_path)
        if initial_experiment.gap_weight != weight or final_experiment.gap_weight != weight:
            raise ValueError(f"{arm} contains a checkpoint with the wrong gap weight")
        if initial["update"] != 0 or final["update"] != last["update"] or last["completed_games"] != TRAINING_GAMES:
            raise ValueError(f"{arm} must contain the initial and final checkpoints of the {TRAINING_GAMES}-game run")
        if not initial["canvas_shape"] == final["canvas_shape"] == (GAME.height, GAME.width):
            raise ValueError(f"{arm} uses a different raw policy canvas")
        policies.append(policy_from_checkpoint(final))
        initial_states.append(initial["model"])
        metadata[arm] = {
            "gap_weight": weight, "update": final["update"],
            "initial_sha256": sha256(initial_path.read_bytes()).hexdigest(),
            "sha256": sha256(final_path.read_bytes()).hexdigest(),
        }
    first, second = initial_states
    if first.keys() != second.keys() or any(not torch.equal(first[key], second[key]) for key in first):
        raise ValueError("The paired runs must start with identical policy tensors")
    return policies, metadata


def submit(env, side, actions):
    for slot, index in enumerate(actions):
        action = env.core.action_to_observation(Action.from_index(index))
        env.agent_session(side, slot).submit_action(action)


@torch.no_grad()
def play_game(policies, seed, zero_side, *, game=GAME):
    # Reward coefficients do not enter either policy's observations at inference.
    env = TerritoryParallelEnv(game, replace(EXPERIMENT, gap_weight=0))
    views = [SimpleNamespace(env=env, team=side) for side in SIDES]
    first_team = SIDES.index(zero_side)
    if first_team:
        policies = policies[::-1]
    observations, _ = env.reset(seed=seed)
    while env.agents:
        latents = [policy.encode(policy.state_batch([view])) for policy, view in zip(policies, views, strict=True)]
        env.begin_decision()
        for side, team, policy, latent in zip(SIDES, TEAMS, policies, latents, strict=True):
            mask = action_masks([observations[agent]["auxiliary"] for agent in team])
            submit(env, side, policy.proposal(latent, mask).probs.argmax(dim=-1).tolist())
        if env.finish_decision_round() is not None:
            raise RuntimeError("The two teams must submit proposals before any physical transition")

        for side, policy, latent in zip(SIDES, policies, latents, strict=True):
            second = [env.agent_session(side, slot).observe()["auxiliary"] for slot in range(3)]
            proposals, known = encode_proposals(second)
            actions = policy.action(latent, proposals, known, action_masks(second)).probs.argmax(dim=-1)
            submit(env, side, actions.tolist())
        observations, _, _, _, _ = env.finish_decision_round()
    result = env.last_result
    return {"seed": seed, "side": zero_side, "ticks": result.tick,
            "final_tiles": [result.area_after[first_team], result.area_after[1 - first_team]]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    output = args.run / "duel.json"
    if output.exists():
        parser.error(f"{output} already exists")
    torch.set_num_threads(1)
    policies, checkpoints = load_pair(args.run)
    rows = [play_game(policies, seed, side) for seed in SEARCH_SEEDS for side in SIDES]
    result = {"game": asdict(GAME), "checkpoints": checkpoints, "identical_initial_tensors": True, "rows": rows}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"{len(rows)} color-swapped games written")


if __name__ == "__main__":
    main()
