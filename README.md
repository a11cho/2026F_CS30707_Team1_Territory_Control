# Rewards and Cooperation in Territory Control

CS30707 Team 1 code submission for the report v1. The shared 3v3 environment and the Vanilla, Sequential, and Feedback PPO implementations use the report's 8×8 board, 800-tick limit, and 480-game training protocol. Lookahead supplies the fixed two- and four-tick evaluation opponents.

## Setup

Use Python 3.12 and run the commands from this folder.

```sh
python -m pip install -r requirements.txt
```

`territory_rl` contains the game engine and its PettingZoo interface. `TerritoryEnvironment.observe(team_id, agent_number)` returns the board snapshot used by the policies. `observe_agent_view(team_id, agent_number)` provides the per-agent tile map and action context used by the bots and the Parallel API.

## Train

Each command uses seed 7 and writes checkpoints and logs into a new run directory. `gap0` and `gap1over64` correspond to the report's terminal-only and territory-shaped rewards. Use a Python decimal of `0.015625` for the shaped Feedback run.

```sh
python -m matched_ppo.train_matched vanilla gap0 ../territory_control_runs/matched/vanilla/gap0
python -m matched_ppo.train_matched vanilla gap1over64 ../territory_control_runs/matched/vanilla/gap1over64
python -m matched_ppo.train_matched sequential gap0 ../territory_control_runs/matched/sequential/gap0
python -m matched_ppo.train_matched sequential gap1over64 ../territory_control_runs/matched/sequential/gap1over64
python -m ppo.experiments.feedback800.train --gap-weight 0 --output ../territory_control_runs/feedback/gap0/seed7
python -m ppo.experiments.feedback800.train --gap-weight 0.015625 --output ../territory_control_runs/feedback/gap1over64/seed7
```

## Evaluate

The first command evaluates Vanilla and Sequential against the scripted bots and both Lookahead depths, and runs the two Vanilla–Sequential duels. Add `--mode bots`, `--mode search`, or `--mode duel` to run a subset. The next two commands run the Feedback benchmark for each reward. The last command plays the two Feedback reward conditions against each other.

```sh
python -m matched_ppo.evaluate_matched ../territory_control_runs/matched ../territory_control_runs/matched_evaluation --workers 4
python -m ppo.experiments.feedback800.run_evaluation ../territory_control_runs/feedback/gap0 --workers 4
python -m ppo.experiments.feedback800.run_evaluation ../territory_control_runs/feedback/gap1over64 --workers 4
python -m ppo.experiments.feedback800.gap_study.duel ../territory_control_runs/feedback
```

The Lookahead implementation and fork-capable simulation engine are bundled as source. The pure-Python evaluation runs as shown above. Vanilla and Sequential can also use the optional C++17 scoring kernels. On Windows with MinGW-w64, for example, build and use them with these commands.

```sh
g++ -std=c++17 -O3 -ffp-contract=off -shared -static lookahead/search_kernels.cpp -o ../territory-lookahead.dll
python -m matched_ppo.evaluate_matched ../territory_control_runs/matched ../territory_control_runs/matched_search --mode search --workers 4 --kernels ../territory-lookahead.dll
```
