# Rewards and Cooperation in Territory Control

CS30707 Team 1 · [Report v2 (PDF)](docs/territory_control_report_v2_masked.pdf)

The shared 3v3 environment and the Vanilla, Sequential, and Feedback PPO implementations use an 8×8 board and an 800-tick limit. Each policy trains for 480 games with each of two rewards. Lookahead supplies the fixed two- and four-tick evaluation opponents.

## Recompute the report from a fresh clone

Use Python 3.12. The quick path needs only NumPy and the game records in this repository. The [full experiment](#train-and-evaluate-from-scratch) regenerates the records by training and evaluating all six checkpoints.

```sh
git clone https://github.com/a11cho/2026F_CS30707_Team1_Territory_Control.git
cd 2026F_CS30707_Team1_Territory_Control
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.0
python -m report.aggregate --output ../territory_report
python -m unittest report.test_aggregate
```

In Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Run all subsequent commands from the repository root.

The exact NumPy pin matches the original experiment. Pip may warn that 2.4.0 was yanked for a backward compatibility bug. The quick path was tested with this version on Python 3.12.

`report.aggregate` prints Table 1 and writes `metrics.csv` and `recomputed.json`. The CSV contains percentages on a 0–100 scale. The JSON retains fractions on a 0–1 scale and includes training metadata and checkpoint hashes.

| Report result | Where to find the values |
| --- | --- |
| Table 1 | `metrics.csv` rows for each bot and `all_bots`. Score is `100 × (wins + 0.5 × draws) / games`. |
| Figure 2 | `lookahead2` and `lookahead4` rows, columns `tile_gap` and `ticks`. Both are means from the PPO perspective. |
| Figure 3 and policy duels | Last three CSV rows. The first two use Sequential minus Vanilla. The last uses Feedback with weight 0 minus Feedback with weight 1/64. Per-seed Sequential advantages are in `recomputed.json` under `duels` → `pair_gaps`. |
| Figure 4 and cover counts | Lookahead rows, columns `cover_successes`, `threats`, `cover_pct`, `ci_low_pct` and `ci_high_pct`. The `opponent_` columns describe Lookahead. |
| Figure 5, overlap and focus fire | `recomputed.json` → `policies` → model → reward → `search` → `4` → `policy` → `slot_visit_probabilities` contains three 8×8 maps. See also `overlap_pct`, `distinct_tiles`, `decisive_focus` and `focus_opportunities` in the CSV. |

For example, terminal-only Vanilla covers 784 of 1,286 threats against two-tick Lookahead (61.0%). Feedback with weight 1/64 covers 399 of 476 threats against four-tick Lookahead (83.8%, 95% interval 14.5–94.0%). The exact Feedback duel margin is +6.625 tiles, printed as +6.63 in the paper.

### Records and random seeds

- The [Vanilla and Sequential records](report/records/) contain 672 games from a fresh run of [the original submission](https://github.com/a11cho/2026F_CS30707_Team1_Territory_Control/commit/bfbf4d60c5605262480f10294840ffd0068b1b52). Each JSONL file starts with training metadata followed by 160 games. Two duel files supply the remaining 32 games. The [Feedback archive](ppo/experiments/feedback800/gap_study/results/) supplies 336 games. No separate report package is required.
- [Training and evaluation seeds](ppo/experiments/feedback800/protocol.py) are fixed. Training uses **7**. Each of four bots plays both colors on seeds **681000–681015**. Both Lookahead depths and all duels use both colors on seeds **43008–43015**. The benchmark totals **1,008 games** (768 bot, 192 Lookahead, 48 duel).
- [Figure 4 bootstrap](report/aggregate.py) uses **NumPy `default_rng(20261203)`** and **20,000** resamples. Each draw samples eight evaluation seeds with replacement, keeping both colors together. All conditions share the draws. Sum successes and opportunities within each draw before dividing, omit zero-denominator draws, and use the 2.5th and 97.5th percentiles. These intervals measure variation across evaluation starts for one training seed.
- Visit maps count the initial positions and subsequent appearances or tile changes. Mirror blue positions horizontally, pool games, normalize each slot separately, then average the sum of cellwise minima over the three slot pairs.

## Train and evaluate from scratch

Use the same Python 3.12 environment. Install the full dependencies and choose a fresh run directory. The commands below use `../territory_control_runs` and leave the bundled records untouched.

```sh
python -m pip install -r requirements.txt
```

`territory_rl` contains the game engine and its PettingZoo interface. `TerritoryEnvironment.observe(team_id, agent_number)` returns the board snapshot used by the policies. `observe_agent_view(team_id, agent_number)` provides the per-agent tile map and action context used by the bots and the Parallel API.

### Train

Each command uses seed 7 and writes checkpoints and logs into a new run directory. `gap0` and `gap1over64` correspond to the report's terminal-only and territory-shaped rewards. Use a Python decimal of `0.015625` for the shaped Feedback run.

```sh
python -m matched_ppo.train_matched vanilla gap0 ../territory_control_runs/matched/vanilla/gap0
python -m matched_ppo.train_matched vanilla gap1over64 ../territory_control_runs/matched/vanilla/gap1over64
python -m matched_ppo.train_matched sequential gap0 ../territory_control_runs/matched/sequential/gap0
python -m matched_ppo.train_matched sequential gap1over64 ../territory_control_runs/matched/sequential/gap1over64
python -m ppo.experiments.feedback800.train --gap-weight 0 --output ../territory_control_runs/feedback/gap0/seed7
python -m ppo.experiments.feedback800.train --gap-weight 0.015625 --output ../territory_control_runs/feedback/gap1over64/seed7
```

### Evaluate

The first command evaluates Vanilla and Sequential against the scripted bots and both Lookahead depths, and runs the two Vanilla–Sequential duels. Add `--mode bots`, `--mode search`, or `--mode duel` to run a subset. The next two commands run the Feedback benchmark for each reward. The last command plays the two Feedback reward conditions against each other.

```sh
python -m matched_ppo.evaluate_matched ../territory_control_runs/matched ../territory_control_runs/matched_evaluation --workers 4
python -m ppo.experiments.feedback800.run_evaluation ../territory_control_runs/feedback/gap0 --workers 4
python -m ppo.experiments.feedback800.run_evaluation ../territory_control_runs/feedback/gap1over64 --workers 4
python -m ppo.experiments.feedback800.gap_study.duel ../territory_control_runs/feedback
```

The Lookahead implementation and fork-capable simulation engine are bundled as source. The pure-Python commands above require no compiler. To accelerate Vanilla and Sequential on Windows with MinGW-w64, replace the first evaluation command with the following two commands. Keep the same output directory so the aggregation step finds every batch.

```sh
g++ -std=c++17 -O3 -ffp-contract=off -shared -static lookahead/search_kernels.cpp -o ../territory-lookahead.dll
python -m matched_ppo.evaluate_matched ../territory_control_runs/matched ../territory_control_runs/matched_evaluation --workers 4 --kernels ../territory-lookahead.dll
```

### Aggregate the fresh run

Pass the parent of `matched/`, `matched_evaluation/` and `feedback/` to `--runs`. This reads all six new training runs and their evaluations. Missing games or inconsistent checkpoint hashes cause an error. The two output files use the same format as the quick path.

```sh
python -m report.aggregate --runs ../territory_control_runs --output ../territory_control_runs/report
```

After running both paths, the following command prints any differences between their CSV files. The reference run used macOS arm64, Python 3.12.12 and the package versions in `requirements.txt`. Training can diverge across platforms even with a fixed seed.

```sh
git diff --no-index -- ../territory_report/metrics.csv ../territory_control_runs/report/metrics.csv
```

To regenerate the compact Vanilla and Sequential inputs in a new directory, run

```sh
python -m report.records ../territory_control_runs ../territory_matched_records
```
