# Training and Evaluating Raw Feedback PPO on an 8×8 Map with an 800-Tick Limit

We trained the model from scratch with seed 7 and an 800-tick limit per game. Training ended after **480 completed games**, totaling 297,429 environment ticks and 592 updates. For each update, we collected up to 64 ticks from each of eight environments. As we approached the game limit, we shortened rollouts whenever we reduced the number of active environments.

For each training game, we chose `random` or `expand` with equal probability. The training team switched sides after every game. The team received a reward of 0 on every nonterminal tick. On the final tick, we added 1 for a win, 0 for a draw, or −1 for a loss. We fixed the Adam learning rate at 0.0003 and ε at 1e−5.

All three agents share the 30,618 parameters of the raw actor–critic and the feedback MLP that processes proposals. Agents receive their teammates' proposals before submitting their final actions in the second round. We used PPO without supervised learning. A straight-through estimator propagates gradients from each receiver's loss back to the sender's proposal probabilities.

## Matches against search opponents

We evaluated the final checkpoint from training seed 7 using evaluation seeds 43008–43015. For each seed, the model played once on each side, for a total of 16 games per lookahead depth. Each game had an 800-tick limit.

| Opponent | PPO W–D–L | PPO win rate | Mean final territory margin (tiles) | Mean game length (ticks) | Games at 800 ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4-tick search | 0·0·16 | 0.00% | -55.25 | 728.62 | 13 |
| 2-tick search | 0·0·16 | 0.00% | -56.88 | 646.25 | 12 |

### Cover

| Lookahead depth | Policy | Cover attempt rate | Cover success rate |
| --- | --- | ---: | ---: |
| 4 ticks | Raw PPO | 3.60% (1,258/34,974) | 48.73% (976/2,003) |
| 4 ticks | Search agent | 1.54% (540/34,974) | 43.19% (168/389) |
| 2 ticks | Raw PPO | 3.43% (1,063/31,020) | 45.64% (811/1,777) |
| 2 ticks | Search agent | 2.02% (627/31,020) | 43.27% (180/416) |

The cover attempt rate is the fraction of all team orders that direct an attack at a tile occupied by an ally and adjacent to a living enemy. The cover success rate considers only tiles that came under attack and had enough adjacent allies available to respond. It measures how often an allied counterattack held the tile and the threatened ally survived.

![Cover attempt rate](figures/cover-attempt-rate.svg)

![Cover success rate](figures/cover-success-rate.svg)

Error bars show 95% percentile bootstrap intervals. We drew 20,000 bootstrap samples of evaluation seeds, keeping the results for both sides together within each seed.

| Cooperation metric | PPO vs. 4-tick search | 4-tick search agent | PPO vs. 2-tick search | 2-tick search agent |
| --- | ---: | ---: | ---: | ---: |
| Breakthrough by focused attack | 5.13% (2/39) | 10.00% (8/80) | 0.00% (0/22) | 4.00% (2/50) |
| Entry after capture | 3.01% (119/3,953) | 24.37% (282/1,157) | 2.53% (91/3,596) | 30.46% (325/1,067) |
| Yielding to enable a chain of moves | 1.84% (264/14,380) | 3.18% (213/6,691) | 1.62% (211/13,064) | 3.09% (168/5,430) |
| Splitting attack targets | 48.79% (586/1,201) | 78.98% (278/352) | 37.86% (468/1,236) | 73.88% (198/268) |
| Rotation during cooldown | 10.50% (178/1,695) | 21.49% (432/2,010) | 9.41% (126/1,339) | 21.60% (400/1,852) |
| Role switching | 4.76% (3/63) | 20.00% (1/5) | 3.96% (4/101) | 0.00% (0/2) |
| Participation in focused attacks | 0.16% (56/34,974) | 0.15% (52/34,974) | 0.15% (48/31,020) | 0.05% (16/31,020) |
| Decisive focused attacks | 5.13% (2/39) | 10.00% (8/80) | 0.00% (0/22) | 4.00% (2/50) |
| Frontline tiles visited by multiple agents | 75.17% (557/741) | 78.80% (736/934) | 73.38% (499/680) | 74.53% (670/899) |
| Captures requiring multiple attackers | 0.02% (2/9,835) | 0.08% (8/10,277) | 0.00% (0/8,696) | 0.02% (2/9,151) |
| Successful moves | 73.27% (9,424/12,862) | 93.16% (15,463/16,599) | 68.50% (7,993/11,668) | 87.19% (13,072/14,993) |
| Movement collisions between allies | 1.12% (144/12,862) | 0.00% (0/16,599) | 1.30% (152/11,668) | 0.00% (0/14,993) |

## Masking teammate proposals in the same state

We played 128 games across evaluation seeds 681000–681015, both sides, and four opponent policies. At each tick, we kept the game state, checkpoint, action mask, and initial proposals fixed. We then masked only the two teammates' proposals and recomputed each agent's final action by taking the argmax of its action probabilities.

| Metric | Result |
| --- | ---: |
| Ticks with at least one action change | 71.05% (72,275/101,724) |
| Individual actions changed | 45.13% (137,730/305,172) |
| Individual actions changed with at least two available actions | 45.18% (137,730/304,823) |
| Mean total variation distance | 0.2216 |

| Opponent | Ticks with at least one action change | Individual actions changed |
| --- | ---: | ---: |
| aggressive | 66.88% (17,121/25,600) | 43.22% (33,192/76,800) |
| defend | 68.82% (17,617/25,600) | 44.91% (34,494/76,800) |
| expand | 65.15% (16,239/24,924) | 42.26% (31,595/74,772) |
| random | 83.20% (21,298/25,600) | 50.06% (38,449/76,800) |
| 4-tick search | 67.08% (7,820/11,658) | 42.41% (14,833/34,974) |
| 2-tick search | 65.64% (6,787/10,340) | 42.91% (13,311/31,020) |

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

Median value loss was 0.0029 over the first 50 updates and 0.0022 over the last 50. The final validation match score against `random` and `expand` on fixed seeds was 14.06%. The dark line in each loss plot shows the rolling median over the most recent 25 updates.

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
