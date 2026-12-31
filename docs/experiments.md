# Capture experiments

We revisited the [original team](https://github.com/zmaggiexy/multi-agent-capture/tree/04b9dae7ad2d50e5efd5dd36b5efbe58c7c23e23) after the course. Two questions guided the experiments. Could search alone deal with the positions previously handled by a rule-based planner? Could a probabilistic model of enemy moves break more draws without giving away too many wins?

The [current implementation](../myTeam.py) scored **337 points in 200 games**. See [Section 12](#12-team-max-without-role-assignment) for the latest comparison. Sections 1–6 cover the earlier 328-point release. Sections 7–10 examine teammate prediction, visibility and search time. Section 11 measures the effect of removing role assignment.

## Protocol and interpretation

- The main comparison uses RANDOM901–950 and RANDOM1101–1150. Each policy plays both colors on every layout against the same private opponent, with environment seed 0. All 200 games count. The earlier 901–950 holdout became development data in this study.
- Food counts only after a successful return. Final score is the difference in deposited food. A normal 0–0 earns both teams one point. Our primary metric is **our own total match points**, 3 per win and 1 per draw. Tables with two totals list the evaluated team first.
- The referee allows 300 individual actions, 0.5 seconds per action and 180 seconds per match. The 328-point baseline has an eight-action horizon, a 5,200-node cap and a time check around 105 ms. Minimax uses alpha–beta pruning. Expectimax needs the chance branches to compute an average. The same budget can therefore yield different search coverage. On budget exhaustion the selected agent keeps its best completed root branch, or the first ordered move if none completed.
- For point differences we pair by layout, seed and color, sum both colors, then resample the layout pairs with replacement 10,000 times using seed 3270. The 95% percentile intervals refer to the change in **our total points over the stated number of games**. They are exploratory, with no correction for multiple comparisons or reuse of the maps.
- One additional test uses RANDOM1301–1350 against the original team. Its opponent and maps both differ from the comparison set, so we report it separately.

## 1. Search and planning

The original team used a planner when no opponent was visible or the search hit its limit. It shared food reservations and gave the planner's preferred move a 0.42 bonus in the search. The search-only team runs on every turn and drops that bonus. Both use dynamic roles and a one-step prediction of the teammate.

| Architecture | Opponent model | W / D / L | Points | Banked | 0–0 |
|---|---|---:|---:|---:|---:|
| Original planner | Minimax | 43 / 140 / 17 | 269–191 | 169–68 | 131 |
| Original planner | Softmax, T = 1 | 62 / 128 / 10 | 314–158 | 180–43 | 122 |
| Search only, fixed weights | Minimax | 37 / 161 / 2 | 272–167 | 77–6 | 160 |
| Search only, score-aware | Minimax | 40 / 159 / 1 | 279–162 | 101–8 | 157 |
| Search only, score-aware | Uniform | 30 / 89 / 81 | 179–332 | 137–277 | 72 |
| **Search only, score-aware** | **Softmax, T = 1** | **70 / 118 / 12** | **328–154** | **168–51** | **115** |

| Paired comparison | Change | 95% interval |
|---|---:|---:|
| Original planner, Softmax vs minimax | +45 | +10 to +78 |
| Score-aware search, Softmax vs minimax | +49 | +15 to +84 |
| Score-aware search, Softmax vs uniform | +149 | +107 to +190 |
| Selected team vs original release | +59 | +21 to +96 |

The first two contrasts change the opponent model within each architecture. The final contrast also changes the planner, fallback, search activation and risk weights. It cannot isolate any single mechanism.

The team banked almost exactly as much food as the original release (168 vs 169). The difference was in which games it won. Of 140 original draws, 51 became wins and 9 became losses. Of 43 original wins, 26 became draws and 2 became losses. Four original losses became wins and 12 became draws.

## 2. What the probabilities mean

For each visible enemy, the model restricts its simulated view to pieces known to us and within its own observation rules. It evaluates each legal move from that enemy's side. A deposit contributes 12 units per dot and a capture usually contributes 3. The position estimate considers remaining food, carried food, routes to the border and exposure to defenders. The heuristic discounts cargo if a defender can reach the escape routes first. The score margin at the root stays fixed through one decision.

The one-step scores determine the Softmax weights. The **full recursive values** are averaged using those weights. Teammate nodes follow one predicted action, with the role used for tie-breaking. Uniform Expectimax gives each legal action equal weight. At very low temperatures the Softmax model concentrates on the best one-step reply, which can differ from the best adversarial continuation in minimax.

For empty-handed agents the food-distance penalty is 0.10 when ahead. When tied it starts at 0.20 and rises toward 0.55 over the final 150 actions, while the nearby-defender penalty falls from 4 toward 3. When behind, the corresponding ranges are 0.55 to 0.80 and 3 to 2. The fixed-weight search uses 0.20 and 4.

## 3. Temperature sweep

All six versions differ only in the temperature constant. Each column of points below uses the same fixed opponent.

| T | W / D / L | 901–950 | 1101–1150 | Total | Change vs T = 1 | 0–0 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 67 / 111 / 22 | 164 | 148 | 312 | −16 | 105 |
| 0.25 | 55 / 126 / 19 | 144 | 147 | 291 | −37 | 117 |
| 0.50 | 66 / 122 / 12 | 163 | 157 | 320 | −8 | 118 |
| **1** | **70 / 118 / 12** | **167** | **161** | **328** | **0** | **115** |
| 2 | 38 / 151 / 11 | 138 | 127 | 265 | −63 | 146 |
| 5 | 22 / 178 / 0 | 128 | 116 | 244 | −84 | 178 |

T = 1 led both batches. The paired interval for T = 0.5 relative to T = 1 spans −38 to +22 points. These runs do not establish a unique optimum. T = 5 conceded no food but drew 178 games. The uniform policy lost 81 games, so extrapolating from a single high temperature would be misleading.

## 4. Why keep the 328-point version?

| Policy | W / D / L | Points | Food held at end | Food lost | 0–0 |
|---|---:|---:|---:|---:|---:|
| Selected T = 1 | 70 / 118 / 12 | 328 | 31 | 68 | 115 |
| With deadline return | 73 / 116 / 11 | 335 | 12 | 76 | 113 |
| With match utility | 70 / 119 / 11 | 329 | 34 | 103 | 113 |

**Deadline return.** When a carrier has zero to two spare turns beyond the shortest trip home, restrict moves to feasible routes that avoid known immediate captures when possible. Only three results changed, two draws and one loss became wins. The gain was +7 points (interval 0 to +16). With the original planner and Softmax the same rule left points unchanged at 314, while food lost on capture rose from 0 to 36.

**Match utility.** Track the simulated score and use +2, 0 and −1 for terminal wins, draws and losses. At nonterminal leaves, convert the projected lead into heuristic outcome probabilities using a rounded logistic model with scale 0.5 dots. The expected utility is twice the win probability minus the loss probability. These probabilities were uncalibrated. The change was +1 point (interval −26 to +28).

The selected policy omits both extensions. The simpler policy keeps the opponent model easy to inspect, and the small gains on reused maps provide limited evidence for extra rules.

## 5. Planner ablations

A and B were independently developed strategies. A scored high-level actions. B supplied the procedural planner in the original release. The original team also adopted three ideas from A. These early experiments use minimax. All rows below cover 200 games.

| Policy ID | Intervention | W / D / L | Team points |
|---|---|---:|---:|
| original | Reference planner | 43 / 140 / 17 | 269 |
| ablate-a | Disable stall recovery, cross-region fallback and exit interception | 34 / 147 / 19 | 249 |
| ablate-b | Disable food partitioning, return-lane inference and short return search | 47 / 140 / 13 | 281 |
| ablate-both | Disable all six additions, keep the underlying planner | 41 / 145 / 14 | 268 |
| keep-intercept | Keep only exit interception among the six | 39 / 144 / 17 | 261 |
| nearest-1 | Replace the planner with nearest-goal rules, suggest returning with one dot | 44 / 149 / 7 | 281 |
| nearest-2 | Same replacement, two dots | 44 / 150 / 6 | 282 |
| a-only | Frozen A v12 alone | 21 / 18 / 161 | 81 |
| a-search | A v12 with tactical search | 57 / 116 / 27 | 287 |
| a-dual | A v12 with tactical search and dynamic roles | 60 / 113 / 27 | 293 |

The nearest-goal variants retain adapted stall recovery and interception. Replacing a planner changes which action is proposed, what teammates share and what happens outside visibility. These are system comparisons. The [data guide](../data/README.md) lists nine smaller diagnostic runs.

## 6. Direct matchup on new layouts

The selected T = 1 team played the original release directly on 50 new full layouts, with 27 distinct wall patterns. The first column gives the selected team's color. This test evaluates a different matchup from the one used for model selection.

| Color | W / D / L | Points | Banked |
|---|---:|---:|---:|
| Red | 3 / 38 / 9 | 47–65 | 25–55 |
| Blue | 7 / 41 / 2 | 62–47 | 26–6 |
| Both | 10 / 79 / 11 | 109–112 | 51–61 |

All 79 draws ended 0–0. Combining colors, each team led on seven layouts and 36 were tied. The strongest evidence here is for a gain against the fixed opponent. A broader claim would need more opponents and map families.

## 7. Teammate search and computation budgets

**December 30 follow-up.** The strongest run scored **339 points** with an eight-action search and a shared 300 ms budget. Extending the teammate forecast improved offline prediction accuracy, but the nested search scored only 122 points under the same budget.

All runs kept score-aware Softmax Expectimax at T = 1, the fixed opponent and seed 0. Each depth counts individual actions across all four players. The simulator skips hidden opponents and stops at the game horizon.

- **Greedy** ranks the teammate's legal actions using immediate reward and a one-step evaluation. Search follows the highest-ranked move. Replaying the 328-point control reproduced all 200 action sequences.
- **8+6** uses one eight-action tree. The first teammate turn comes after our move and an opponent turn, leaving up to six actions. Both teammates optimize the same team value.
- **8+8** keeps the outer horizon at eight actions. At the first teammate turn in each branch, a separate eight-action search chooses one move. The outer tree evaluates that move over its own remaining horizon. The inner search uses ordinary team optimization without launching further forecasts. Both searches share one clock.

### Full comparison on 100 layouts, 200 games per row

| Teammate | Node cap | Budget | W / D / L | Points | Banked | 0–0 |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 5,200 | 105 ms | 70 / 118 / 12 | 328–154 | 168–51 | 115 |
| 8+6 | 5,200 | 105 ms | 8 / 16 / 176 | 40–544 | 209–966 | 13 |
| 8+6 | None | 105 ms | 59 / 112 / 29 | 289–199 | 178–132 | 107 |
| **8+6** | **None** | **300 ms** | **77 / 108 / 15** | **339–153** | **199–66** | **104** |
| 8+8 | None | 300 ms | 16 / 74 / 110 | 122–404 | 118–469 | 69 |

An interruption means the search hit its own limit before comparing all legal root actions. The clock is checked every 48 uncached nodes. The first two rows hit only the node cap. All other interruptions came from the clock. **The referee recorded zero timeouts across these runs.**

| Policy and budget | Interrupted / decisions | Rate | Two opponents visible | Fewer than 2 moves fully evaluated | Mean search time |
|---|---:|---:|---:|---:|---:|
| Greedy, capped | 24 / 29,996 | 0.08% | 0.10% | 0 | 8.64 ms |
| 8+6, capped | 15,025 / 29,782 | 50.45% | 85.07% | 10,278 | 17.42 ms |
| 8+6, 105 ms | 1,309 / 29,987 | 4.37% | 5.75% | 373 | 37.78 ms |
| 8+6, 300 ms | 48 / 30,000 | 0.16% | 0.21% | 10 | 41.81 ms |
| 8+8, 300 ms | 6,647 / 29,951 | 22.19% | 30.40% | 3,444 | 166.12 ms |

The capped 8+6 policy and Greedy first diverged in 196 games. In 187 of those games, 8+6 had yet to finish evaluating Greedy's choice when it hit the cap. On RANDOM902 as blue, move 22, it evaluated only West. Removing the cap allowed it to evaluate all five moves in 46.3 ms and choose Stop, matching Greedy.

| Paired comparison | Change in points | 95% interval |
|---|---:|---:|
| Capped 8+6 vs capped Greedy | −288 | −321 to −255 |
| Removing the cap from 8+6 at 105 ms | +249 | +214 to +284 |
| Raising uncapped 8+6 from 105 to 300 ms | +50 | +24 to +78 |
| 8+6 at 300 ms vs capped Greedy | +11 | −26 to +48 |
| 8+8 vs 8+6 at 300 ms | −217 | −257 to −177 |

The 339-point run averaged nearly five times Greedy's search time. Its 11-point lead is uncertain, and the comparison changes both the policy and the budget.

## 8. Predicting the teammate's next action

We replayed the 200 Greedy games and the 200 games of 8+6 at 300 ms. Both offline comparisons used the same **59,596 decisions** with a subsequent teammate action. The predictor received the acting agent's observation and recorded move. If the intervening opponent was visible, we followed its recorded action branch. Otherwise the simulator skipped it. This measures conditional prediction accuracy. A live agent must evaluate multiple possible replies.

We removed offline search limits and scored one exact action per prediction. Matching views mean the two agents saw the same set of opponents at their respective decision times. For the eight-action forecast we extended only the teammate's lookahead, retaining the original observer's information, scoring and move ordering. The two accuracy changes below are in percentage points. Intervals resample whole layouts, keeping both colors and all decisions together.

| Source of actual moves | Views | Decisions | Greedy | 6 actions | 8 actions | 6 minus Greedy | 8 minus 6 (95% interval) |
|---|---|---:|---:|---:|---:|---:|---:|
| 339-point team | All | 29,800 | 48.00% | 50.99% | 59.00% | +2.99 | +8.01 (+7.26 to +8.74) |
| 339-point team | Matching | 22,685 | 49.24% | 51.79% | 62.12% | +2.54 | +10.33 (+9.42 to +11.22) |
| 339-point team | Different | 7,115 | 44.02% | 48.45% | 49.05% | +4.43 | +0.60 (−0.33 to +1.47) |
| 328-point team | All | 29,796 | 47.77% | 50.17% | 53.14% | +2.41 | +2.97 (+2.07 to +3.91) |
| 328-point team | Matching | 23,168 | 48.32% | 50.72% | 54.23% | +2.40 | +3.52 (+2.41 to +4.71) |
| 328-point team | Different | 6,628 | 45.82% | 48.27% | 49.31% | +2.44 | +1.04 (−0.03 to +2.13) |

On the 339-point trajectories, matching views accounted for 2,343 of the 2,386 net additional correct predictions at depth eight. With zero, one or two common visible opponents, accuracy went from 98.27% to 98.33%, 60.71% to 75.77%, and 47.97% to 58.78%, respectively. The gain was 9.72 percentage points larger with matching views (95% interval +8.49 to +10.99). This comparison is observational. Visibility also varies with the game situation.

## 9. How deep could one search finish?

We sampled 180 positions from the 339-point trajectories with seed 3270 and at least 32 global actions remaining. We timed a **single** search at each tested depth with a 490 ms internal stop. Completion required comparing all root actions and returning within 500 ms. The table records completions on the test machine. A dash means that depth was skipped for the group.

| Visible opponents | Positions | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 16 | 18 | 20 | 24 | 28 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 20 | — | — | — | 20 | — | — | 20 | — | 20 | 20 | 20 | 20 |
| 1 | 40 | 40 | — | 40 | — | 40 | — | 40 | 37 | 26 | 12 | — | — | — |
| 2 | 120 | 120 | 120 | 116 | 112 | 35 | 20 | 7 | 1 | — | — | — | — | — |

With both opponents visible, median times at depths 8–11 were 36.9, 56.0, 167.7 and 241.2 ms. At depth 10, 109 of 120 positions finished within 300 ms. The nested policy has additional work because it scores the chosen teammate action again in the outer tree. Only aggregate timings survive for this probe.

## 10. Raising the nested search budget to 450 ms

Only the internal time limit changed. This run used **RANDOM901–950, both colors, 100 games**. The two 300 ms rows reuse the corresponding half of Section 7. All three policies ran without a node cap.

| Policy | W / D / L | Points | Banked | Interrupted / decisions | Rate | Mean | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8+6, 300 ms | 41 / 51 / 8 | 174–75 | 98–26 | 26 / 15,000 | 0.17% | 42.44 ms | 300.59 ms |
| 8+8, 300 ms | 5 / 32 / 63 | 47–221 | 55–258 | 3,646 / 14,988 | 24.33% | 164.79 ms | 312.77 ms |
| 8+8, 450 ms | 15 / 54 / 31 | 99–147 | 51–100 | 1,292 / 14,973 | 8.63% | 201.86 ms | 454.17 ms |

The extra 150 ms gained **52 points** (95% interval +32 to +73). The opponent banked 158 fewer dots. At 450 ms, 75 games still had an interrupted search. In 230 decisions no root move finished, and in 378 only one finished. No game hit the referee's timeout. The nested policy trailed 8+6 by 75 points (95% interval −101 to −50). The experiment leaves open how much of that gap comes from the forecast itself versus incomplete search.

## 11. Removing role assignment

The 328-point team used roles to order candidate moves and break ties when predicting a teammate. Removing those two uses left the score-aware evaluation, opponent model, 5,200-node cap and 105 ms budget intact. The [greedy team](../data/greedy.csv) earned 314 points, a change of −14 (95% interval −33 to +4).

To separate action changes from later differences in game state, we replayed both policies on the same 29,996 decisions from the 328-point team. We retained the node cap and disabled the clock during replay. The recorded control had no clock interruptions. The policies chose different moves **219 times (0.73%)**.

| First source of disagreement in a decision | Decisions |
|---|---:|
| Equal best root values, different move order | 129 |
| Equal best one-step scores for the teammate | 87 |
| Incomplete search | 3 |

Of the 129 root ties that changed the move, 107 occurred in the last eight actions. In this window the search scores only deposits, so many moves have equal value. In the full games, 25 of 200 outcomes changed. A first disagreement identifies where two trajectories diverge, but later decisions can also affect the outcome.

## 12. Team MAX without role assignment

The current policy expands all teammate actions in the same eight-action tree. A teammate reached after the first two actions has six slots left. Both teammates optimize the same team value. Opponents retain the one-step Softmax model at T = 1. Each decision has a 300 ms internal budget with no node cap.

| Policy | W / D / L | Points | Food banked | 0–0 | Mean time | Interrupted / decisions |
|---|---:|---:|---:|---:|---:|---:|
| [Greedy](../data/greedy.csv) | 65 / 119 / 16 | 314–167 | 158–65 | 118 | 9.21 ms | 26 / 29,996 |
| [Team MAX](../data/current.csv) | 77 / 106 / 17 | 337–157 | 198–73 | 102 | 38.39 ms | 49 / 30,000 |

Team MAX gained 7 points on RANDOM901–950 and 16 on RANDOM1101–1150. Across the 100 layout pairs, 36 improved, 41 tied and 23 declined. The overall difference of **+23 points** (95% interval −16 to +61) combines a change in teammate modeling with a larger search budget. Neither policy hit a referee timeout.

| Greedy outcome | Team MAX win | Team MAX draw | Team MAX loss |
|---|---:|---:|---:|
| Win | 32 | 27 | 6 |
| Draw | 35 | 76 | 8 |
| Loss | 10 | 3 | 3 |

Compared with the earlier 339-point shared-tree policy in Section 7, the current version omits role-based root ordering. Results agreed in 196 of 200 games. Two wins became losses and two draws became wins, for a change of −2 points (95% interval −12 to +8).

The [match archive](../data/README.md) contains anonymized outcomes. Per-decision traces and private opponent code remain local.
