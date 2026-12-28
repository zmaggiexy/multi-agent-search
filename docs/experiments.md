# How much does the opponent model matter?

We revisited the [original team](https://github.com/zmaggiexy/multi-agent-capture/tree/04b9dae7ad2d50e5efd5dd36b5efbe58c7c23e23) after the course. Two questions guided the experiments. Could search alone deal with the positions previously handled by a rule-based planner? Could a probabilistic model of enemy moves break more draws without giving away too many wins?

## Protocol and interpretation

- The main comparison uses RANDOM901–950 and RANDOM1101–1150. Each policy plays both colors on every layout against the same private opponent, with environment seed 0. All 200 games count. The earlier 901–950 holdout became development data in this study.
- Food counts only after a successful return. Final score is the difference in deposited food. A normal 0–0 earns both teams one point. Our primary metric is **our own total match points**, 3 per win and 1 per draw. Tables with two totals list the evaluated team first.
- The referee allows 300 individual actions, 0.5 seconds per action and 180 seconds per match. The search has an eight-action horizon, a 5,200-node cap and a time check around 105 ms. Minimax uses alpha–beta pruning. Expectimax needs the chance branches to compute an average. The same budget can therefore yield different search coverage. On budget exhaustion the selected agent keeps its best completed root branch, or the first ordered move if none completed.
- For differences we pair by layout, seed and color, sum both colors, then resample 100 layout pairs with replacement 10,000 times using seed 3270. Intervals below are percentile intervals for the change in **our total points over 200 games**. They are exploratory, with no correction for multiple comparisons or reuse of the maps.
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
