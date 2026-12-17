# Comparing Territory Rewards for Raw Feedback PPO on an 8×8 Map

We trained both models from scratch with seed 7. Each model completed 480 games with a limit of 800 ticks per game. We compared the initial parameter tensors to verify that both models started with identical weights. Within each team, all three agents share the 30,618 parameters of the raw actor–critic and the feedback MLP.

## Territory reward weights

- **0** is the baseline. The team receives only a terminal reward of `+1 / 0 / −1` for a win, draw, or loss, respectively.
- **1/64** uses the same terminal rewards and adds `(tiles controlled by our team − tiles controlled by the opponent) / 64` after each tick's state transition. Dividing by the total number of tiles on the 8×8 map keeps this per-tick reward in [−1, 1]. During training, these rewards accumulate across ticks with a discount factor of γ = 0.995.

In a pilot study of seven weights, 1/64 and 1/2048 tied at a development score of 21.48% across two training seeds. The mean final territory margin was higher for 1/64 (−39.22 vs. −39.88 tiles). In an independent evaluation, the match score was 22.27% for 1/64 and 17.19% for 0. The difference was +5.08 percentage points (pp), with a 95% bootstrap interval of [−4.69, +15.23] pp obtained by resampling evaluation seeds. We selected 1/64 for this comparison because it ranked well in the pilot and normalizes the territory margin by map size.

## Matches against search opponents

Each model played on both sides using the same eight evaluation seeds. The final evaluation comprised 336 games, including 64 against search opponents, 256 for the proposal masking analysis, and 16 head-to-head games between the two models. The search opponents looked ahead 4 or 2 ticks. All games had an 800-tick limit.

| Lookahead depth | Weight | W–D–L | Win rate | Mean final territory margin (tiles) | Mean game length (ticks) | Games at 800 ticks | Cover attempt rate | Cover success rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 ticks | 0 | 0·0·16 | 0.00% | -55.25 | 728.62 | 13 | 3.60% (1,258/34,974) | 48.73% (976/2,003) |
| 4 ticks | 1/64 | 0·0·16 | 0.00% | -63.50 | 116.75 | 1 | 7.42% (416/5,604) | 83.82% (399/476) |
| 2 ticks | 0 | 0·0·16 | 0.00% | -56.88 | 646.25 | 12 | 3.43% (1,063/31,020) | 45.64% (811/1,777) |
| 2 ticks | 1/64 | 0·0·16 | 0.00% | -64.00 | 67.25 | 0 | 1.30% (42/3,228) | 18.95% (18/95) |

The cover attempt rate is the fraction of all team orders that direct an attack at a tile occupied by an ally and adjacent to a living enemy. The cover success rate considers only attacks on allied tiles where enough teammates could respond. It measures how often the team held the tile and the threatened ally survived.

![Win rate, territory margin, cover attempt rate, and cover success rate against search opponents](figures/search-outcomes.svg)

| Lookahead depth | Metric | 1/64 − 0 (pp) | Paired 95% bootstrap interval (pp) |
| --- | --- | ---: | ---: |
| 4 ticks | Win rate | +0.00 | [+0.00, +0.00] |
| 4 ticks | Cover attempt rate | +3.83 | [-3.88, +8.77] |
| 4 ticks | Cover success rate | +35.10 | [-41.96, +55.84] |
| 2 ticks | Win rate | +0.00 | [+0.00, +0.00] |
| 2 ticks | Cover attempt rate | -2.13 | [-3.38, -1.09] |
| 2 ticks | Cover success rate | -26.69 | [-41.69, -14.02] |

We drew 20,000 bootstrap samples of evaluation seeds, keeping the results for both sides and both models together within each seed. The intervals reflect evaluation variability for the two checkpoints trained with seed 7. Since both models had an observed win rate of zero, the win rate difference was 0 pp in every bootstrap sample.

## Head-to-head matches

The models played each other on both sides using the same seeds as in the search evaluation. The **weight 0 baseline recorded 12 wins, 0 draws, and 4 losses**. Its mean final territory margin was +6.62 tiles, and the mean game length was 800.00 ticks. Within each tick, agents on both teams first submitted proposals, then used their own team's proposals to choose their final actions.

## Masking teammate proposals in the same state

We recomputed each agent's final action after masking only its two teammates' proposals. We kept the checkpoint, game state, agent's own proposal, and action mask fixed. Each model played 32 games against each of four opponents (`random`, `expand`, `aggressive`, and `defend`), covering both sides for seeds 681000–681015. We measured each model's response to masking on the states it visited in its own games.

| Weight | Ticks with at least one action change | Individual actions changed | Individual actions changed with ≥2 available actions | Mean total variation distance |
| --- | ---: | ---: | ---: | ---: |
| 0 | 71.05% (72,275/101,724) | 45.13% (137,730/305,172) | 45.18% (137,730/304,823) | 0.2216 |
| 1/64 | 26.36% (14,270/54,144) | 11.50% (18,684/162,432) | 11.79% (18,684/158,460) | 0.0465 |

![How often final actions changed when teammate proposals were masked](figures/proposal-masking.svg)

Error bars show 95% bootstrap intervals. We resampled evaluation seeds, keeping both sides and all four opponents together within each seed.

## Learning curves

We collected up to 64 ticks per rollout in each of eight environments. Because we fixed the number of completed games, the total number of environment ticks and updates varied between models. For validation, both models faced `random` and `expand` on the same seeds, earning 1 point per win and 0.5 per draw. The reward weight changes the targets that the value function learns to predict, so interpret the value function's mean squared error (MSE) in the context of each model's training trajectory.

| Weight | Training environment ticks | Updates | Final validation score | Score range over the last 3 validations |
| --- | ---: | ---: | ---: | ---: |
| 0 | 297,429 | 592 | 14.06% | 3.12%–15.62% |
| 1/64 | 192,791 | 388 | 46.88% | 40.62%–46.88% |

![Learning curves for policy loss, value loss, entropy, approximate KL divergence, and validation performance](figures/learning-curves.svg)

## Individual plots and heatmaps

All eight visitation heatmaps use the same color scale, from 0 to 42 visits per tile per game. We oriented each map so that the team's starting territory appears on the left. In the figures, w denotes the PPO territory reward weight. Longer games allow more visits to accumulate.

- [All cooperation metrics and individual SVG plots for weight 0](gap0/report.md)
- [All cooperation metrics and individual SVG plots for weight 1/64](gap1over64/report.md)
- [Paired metric differences and shared settings](comparison.json) · [Game-by-game head-to-head results](duel.json)
