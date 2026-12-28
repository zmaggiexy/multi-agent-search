# Match records

[reopened.csv](reopened.csv) contains **5,600** completed games from the follow-up experiments. Each row was reconstructed from a referee trace. The file omits names, private source code and raw observations. Use [analyze.py](../analyze.py) to check the food totals and color pairs.

| Split | Policies | Layout IDs | Games per policy | Opponent |
|---|---:|---|---:|---|
| comparison | 23 | RANDOM901–950 and RANDOM1101–1150 | 200 | Fixed private team |
| diagnostic | 9 | RANDOM901–950 | 100 | Same fixed team |
| direct | 1 | RANDOM1301–1350 | 100 | Original release, commit 04b9dae |

The key is (split, variant, layout, seed, side). Environment seed 0 is independent of the layout number. One pair contains a red and a blue game. The direct matchup shares neither opponent nor maps with the other two splits.

## Policy IDs

- `softmax-1` is the [selected team](../myTeam.py). The other `softmax-*` policies vary only the temperature. `search` uses fixed-weight minimax. `minimax` adds score-aware risk weights. `uniform` uses uniform Expectimax with those weights. `return` and `utility` each add one extension to `softmax-1`.
- `original` is the first release, `original-softmax` swaps its search model, and `original-return` adds the deadline rule to that swap.
- The [planner ablation table](../docs/experiments.md#5-planner-ablations) defines the other ten comparison policies. Each smaller diagnostic below disables a feature of the original planner. Compare these only to the matching 901–950 subset.

| Diagnostic ID | Disabled feature |
|---|---|
| no-recovery | Stall recovery and cross-region fallback |
| no-threat | Lane inference and short return search |
| no-stall | Releasing a target after stalled progress |
| no-cross | Cross-region fallback |
| no-gate | Interception at a visible carrier's exit |
| no-region | Upper/lower food partition |
| no-lane | Inference of the return lane |
| no-short | Short return search |
| no-hidden | Hidden defender hypotheses in the return search |

## Schema and archive

`side` is the evaluated team's color. `moves` counts individual actions across all four agents. The prefixes `team_` and `opponent_` remain fixed when the colors swap. For either side, `picked = score + lost + held`. Score counts deposited dots, lost counts dots dropped on capture, and held counts cargo at the end. A win depends on the difference in deposited food. Match points are derived separately.

[matches.csv](matches.csv) preserves the original 600 records, including 500 development games on RANDOM701–750 and 100 games labeled held-out at that time. Its `final` label means the original policy. The 901–950 results are also represented in the new original-policy comparison. Keep the two studies separate when counting games. The first study's [food chart](../docs/food.svg) and [write-up](https://github.com/zmaggiexy/multi-agent-capture/blob/04b9dae7ad2d50e5efd5dd36b5efbe58c7c23e23/README.md) remain available.
