"""Train raw feedback PPO on the matched 480-game protocol."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import torch

from ppo.trainer import TrainingConfig, train
from territory_rl.config import ExperimentConfig, GameConfig

from .protocol import MAX_TICKS, TRAINING_GAMES, TRAINING_SEEDS


GAME = GameConfig(height=8, width=8, max_ticks=MAX_TICKS)
EXPERIMENT = ExperimentConfig(decision_strategy="feedback", reward_mode="team", team_signal="terminal",
                              loss_reward=-1.0, reward_signal_mask=(0, 1, 1), gap_weight=1 / 8192)
CONFIG = TrainingConfig(seed=TRAINING_SEEDS[0], architecture="raw", num_envs=8, rollout_ticks=64,
                        updates=None, completed_games=TRAINING_GAMES, eval_every=25, validation_pairs=8)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gap-weight", type=float, default=EXPERIMENT.gap_weight,
                        help="reward per tile of territory gap, added to the terminal reward")
    args = parser.parse_args()
    try:
        experiment = replace(EXPERIMENT, gap_weight=args.gap_weight)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(1)
    train(GAME, experiment, CONFIG, args.output, canvas_shape=(8, 8))


if __name__ == "__main__":
    main()
