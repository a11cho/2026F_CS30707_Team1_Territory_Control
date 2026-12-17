# Training and Evaluating Raw Feedback PPO on an 8×8 Map with an 800-Tick Limit

We trained the model from scratch with seed 7 and an 800-tick limit per game. Training ended after **480 completed games**, totaling 192,791 environment ticks and 388 updates. For each update, we collected up to 64 ticks from each of eight environments. As we approached the game limit, we shortened rollouts whenever we reduced the number of active environments.

For each training game, we chose `random` or `expand` with equal probability. The training team switched sides after every game. On every tick, the team received a reward equal to its territory margin multiplied by `0.015625`. On the final tick, we added 1 for a win, 0 for a draw, or −1 for a loss. We fixed the Adam learning rate at 0.0003 and ε at 1e−5.

All three agents share the 30,618 parameters of the raw actor–critic and the feedback MLP that processes proposals. Agents receive their teammates' proposals before submitting their final actions in the second round. We used PPO without supervised learning. A straight-through estimator propagates gradients from each receiver's loss back to the sender's proposal probabilities.

## Matches against search opponents

We evaluated the final checkpoint from training seed 7 using evaluation seeds 43008–43015. For each seed, the model played once on each side, for a total of 16 games per lookahead depth. Each game had an 800-tick limit.

| Opponent | PPO W–D–L | PPO win rate | Mean final territory margin (tiles) | Mean game length (ticks) | Games at 800 ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4-tick search | 0·0·16 | 0.00% | -63.50 | 116.75 | 1 |
| 2-tick search | 0·0·16 | 0.00% | -64.00 | 67.25 | 0 |

### Cover

| Lookahead depth | Policy | Cover attempt rate | Cover success rate |
| --- | --- | ---: | ---: |
| 4 ticks | Raw PPO | 7.42% (416/5,604) | 83.82% (399/476) |
| 4 ticks | Search agent | 8.03% (450/5,604) | 92.27% (406/440) |
| 2 ticks | Raw PPO | 1.30% (42/3,228) | 18.95% (18/95) |
| 2 ticks | Search agent | 1.89% (61/3,228) | 37.50% (18/48) |

The cover attempt rate is the fraction of all team orders that direct an attack at a tile occupied by an ally and adjacent to a living enemy. The cover success rate considers only tiles that came under attack and had enough adjacent allies available to respond. It measures how often an allied counterattack held the tile and the threatened ally survived.

![Cover attempt rate](figures/cover-attempt-rate.svg)

![Cover success rate](figures/cover-success-rate.svg)

Error bars show 95% percentile bootstrap intervals. We drew 20,000 bootstrap samples of evaluation seeds, keeping the results for both sides together within each seed.

| Cooperation metric | PPO vs. 4-tick search | 4-tick search agent | PPO vs. 2-tick search | 2-tick search agent |
| --- | ---: | ---: | ---: | ---: |
| Breakthrough by focused attack | — (0 opportunities) | 0.00% (0/2) | 0.00% (0/1) | 66.67% (2/3) |
| Entry after capture | 4.04% (4/99) | 39.71% (27/68) | 3.09% (3/97) | 51.85% (42/81) |
| Yielding to enable a chain of moves | 2.24% (18/802) | 1.21% (17/1,405) | 2.24% (17/759) | 2.85% (15/527) |
| Splitting attack targets | 39.13% (27/69) | 65.00% (13/20) | 43.37% (36/83) | 61.90% (13/21) |
| Rotation during cooldown | 8.33% (1/12) | 8.79% (43/489) | 0.00% (0/7) | 30.94% (43/139) |
| Role switching | 14.29% (1/7) | 0.00% (0/5) | 0.00% (0/10) | 0.00% (0/3) |
| Participation in focused attacks | 0.00% (0/5,604) | 0.07% (4/5,604) | 0.00% (0/3,228) | 0.19% (6/3,228) |
| Decisive focused attacks | — (0 opportunities) | 0.00% (0/2) | 0.00% (0/1) | 66.67% (2/3) |
| Frontline tiles visited by multiple agents | 31.48% (85/270) | 18.31% (115/628) | 41.06% (101/246) | 20.61% (121/587) |
| Captures requiring multiple attackers | 0.00% (0/614) | 0.00% (0/1,122) | 0.00% (0/597) | 0.18% (2/1,109) |
| Successful moves | 78.45% (2,061/2,627) | 62.80% (1,455/2,317) | 82.58% (1,199/1,452) | 93.55% (1,392/1,488) |
| Movement collisions between allies | 0.84% (22/2,627) | 0.00% (0/2,317) | 6.34% (92/1,452) | 0.00% (0/1,488) |

## Masking teammate proposals in the same state

We played 128 games across evaluation seeds 681000–681015, both sides, and four opponent policies. At each tick, we kept the game state, checkpoint, action mask, and initial proposals fixed. We then masked only the two teammates' proposals and recomputed each agent's final action by taking the argmax of its action probabilities.

| Metric | Result |
| --- | ---: |
| Ticks with at least one action change | 26.36% (14,270/54,144) |
| Individual actions changed | 11.50% (18,684/162,432) |
| Individual actions changed with at least two available actions | 11.79% (18,684/158,460) |
| Mean total variation distance | 0.0465 |

| Opponent | Ticks with at least one action change | Individual actions changed |
| --- | ---: | ---: |
| aggressive | 28.94% (727/2,512) | 14.33% (1,080/7,536) |
| defend | 15.95% (3,762/23,592) | 6.51% (4,611/70,776) |
| expand | 18.77% (458/2,440) | 9.54% (698/7,320) |
| random | 36.42% (9,323/25,600) | 16.01% (12,295/76,800) |
| 4-tick search | 9.31% (174/1,868) | 4.66% (261/5,604) |
| 2-tick search | 19.05% (205/1,076) | 10.13% (327/3,228) |

## Visitation heatmaps

Across 32 games against search opponents, we counted starting positions, arrivals on new tiles, and observed respawns for all three agents on each team. We flipped the blue team's map horizontally so that each team's starting territory appears on the left. All four heatmaps use the same color scale, from 0 to 42 visits per tile per game.

### Matches against 4-tick search

| Raw PPO | Search agent |
| --- | --- |
| ![Raw PPO](figures/visit-heatmap-4tick-ppo.svg) | ![Search agent](figures/visit-heatmap-4tick-search.svg) |

### Matches against 2-tick search

| Raw PPO | Search agent |
| --- | --- |
| ![Raw PPO](figures/visit-heatmap-2tick-ppo.svg) | ![Search agent](figures/visit-heatmap-2tick-search.svg) |

## Training losses and validation on fixed seeds

Median value loss was 8.1716 over the first 50 updates and 31.6261 over the last 50. The final validation match score against `random` and `expand` on fixed seeds was 46.88%. The dark line in each loss plot shows the rolling median over the most recent 25 updates.

![Learning curves and validation results](figures/loss-and-validation.svg)

## Individual SVG plots

- [Training and validation overview](figures/loss-and-validation.svg)
- [Policy loss](figures/policy-loss.svg)
- [Value loss (MSE)](figures/value-loss.svg)
- [Approximate KL](figures/approximate-kl.svg)
- [Policy entropy (nats)](figures/policy-entropy.svg)
- [Validation match score](figures/validation-score.svg)
- [Validation territory margin (tiles)](figures/validation-territory-margin.svg)
- [Cover attempt rate](figures/cover-attempt-rate.svg)
- [Cover success rate](figures/cover-success-rate.svg)
- [PPO visits against 4-tick search](figures/visit-heatmap-4tick-ppo.svg)
- [Visits by the 4-tick search agent](figures/visit-heatmap-4tick-search.svg)
- [PPO visits against 2-tick search](figures/visit-heatmap-2tick-ppo.svg)
- [Visits by the 2-tick search agent](figures/visit-heatmap-2tick-search.svg)

## Source data

- [Aggregated evaluation results and checkpoint hash](results.json)
- [95% intervals for cover attempt and success rates](evaluation/cover-intervals.json) · [Visit count arrays](evaluation/visit-heatmap-data.json)
- [Matches against 4-tick search](evaluation/search4/) · [Matches against 2-tick search](evaluation/search2/) · [Proposal masking](evaluation/final/)
