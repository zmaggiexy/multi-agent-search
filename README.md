# Opponent modeling in Partially Observable Multi-Agent Games (Capture the Flag)

A two-agent team for the COMP3270 Capture environment. Both teammates act under partial visibility. Each can see enemies within five Manhattan steps, and the team has 300 individual actions across all four players to collect food and bring it home.

**Current policy · Team MAX with Softmax Expectimax, T = 1.** Both agents optimize the same team value in one eight-action search. Against a fixed opponent on 100 layouts, the team recorded [77 wins, 106 draws and 17 losses](data/current.csv), earning **337–157 match points** and banking **198–73 food**.

The [previous greedy policy](data/greedy.csv) earned 314 points. Team MAX turned 35 of its draws into wins and 8 into losses. The paired difference was +23 points (95% bootstrap interval −16 to +61). The search budget changed along with the teammate model, and the layouts were reused in development.

[Latest comparison](docs/experiments.md#12-team-max-without-role-assignment) · [Experiment report](docs/experiments.md) · [Match records](data/README.md) · [Team code](myTeam.py) · [Analysis](analyze.py)

## How a move is chosen

1. **Prepare the board.** The first call builds a shared graph and maze-distance table. Every turn reads the latest observation and sets weights from the score and remaining moves.
2. **Simulate up to eight actions.** The search runs on every turn. It skips hidden opponents and uses a cached maze-distance table. It models food pickup, deposits, captures and respawns.
3. **Search teammate actions.** Each teammate node expands all legal moves and uses the best continuation for the team. The first teammate turn has up to six of the original eight action slots left. Both agents share the same simulated state in this tree. Each real decision has a 300 ms search budget and no node cap.
4. **Weight opponent replies.** For action $a$, a one-step score $q_a$ determines its probability. The search averages the full continuation values under those probabilities. Our own agent chooses the highest expected return from its perspective.

$$
P(a\mid s)=\frac{\exp((q_a-\max_b q_b)/T)}{\sum_c \exp((q_c-\max_b q_b)/T)}
$$

In [myTeam.py](myTeam.py), follow `createTeam`, `Runner.chooseAction` and `_tactical_action`. The nested functions `estimate`, `opponent_distribution` and `solve` implement the evaluation and search. The score margin changes the team's appetite for risk. The model uses hand-set weights, with no training on the opponent's actions.

## Earlier opponent-model experiments

The following comparisons and temperature sweep use the earlier release. In the same score-aware search, minimax assumes the most damaging reply. Uniform Expectimax treats every legal reply as equally likely. The Softmax policy scores each move from the opponent's simulated perspective and uses a Softmax distribution over those scores. It still searches every legal reply, including Stop, subject to the compute budget.

| Opponent model | Wins | Draws | Losses | 0–0 | Match points | Food banked |
|---|---:|---:|---:|---:|---:|---:|
| Minimax | 40 | 159 | 1 | 157 | 279–162 | 101–8 |
| Uniform Expectimax | 30 | 89 | 81 | 72 | 179–332 | 137–277 |
| **Softmax Expectimax** | **70** | **118** | **12** | **115** | **328–154** | **168–51** |

Each row covers the same 200 games by layout, seed and color. Paired totals show our team first. Wins pay 3 points, draws 1 and losses 0. Turning a draw into a win gains two points. Turning one into a loss costs one.

Of the 157 games that ended 0–0 with minimax, the Softmax policy turned **53 into wins and 10 into losses**. Uniform Expectimax turned 23 into wins and 65 into losses. How the team broke a stalemate mattered more than how often it did so.

![Temperature sweep showing wins, draws, losses and total points on the fixed opponent](docs/temperature.svg)

T = 1 led the temperature sweep. A separate deadline rule reached 335 points but changed only three outcomes in 200 games. The [report](docs/experiments.md) includes the higher-scoring run, paired uncertainty estimates, planner ablations and the direct matchup.

## Reproduce the results

Python 3.12 and the standard library suffice for the data analysis and tests. Run `python3 chart.py` to regenerate the figure. From the repository root run

```sh
python3 analyze.py data/current.csv
python3 analyze.py data/greedy.csv
python3 analyze.py
python3 analyze.py --compare softmax-1 minimax
python3 analyze.py --compare softmax-1 original
python3 -m unittest discover -s tests -v
```

Use `--details` for side and food breakdowns. The first argument to `--compare` is the candidate. Run `python3 analyze.py data/matches.csv` for the [first study](https://github.com/zmaggiexy/multi-agent-capture/blob/04b9dae7ad2d50e5efd5dd36b5efbe58c7c23e23/README.md).

## Play locally

Live games need an authorized COMP3270 P7 course pack containing `runtime/`, `support/` and `projects/`. The default opponent is its public demonstration team. Run only team files you trust.

```sh
python3 play.py --course /path/to/course --first 901 --count 1
python3 analyze.py local/matches.csv
```

To play the current policy against the original team, extract the original policy from a full Git clone. The archived direct matchup used the earlier 328-point policy. Choose unused output paths.

```sh
mkdir -p local
git show 04b9dae:myTeam.py > local/original.py
python3 play.py --course /path/to/course --opponent local/original.py \
  --first 1301 --count 50 --output local/direct.csv
python3 analyze.py local/direct.csv
```

The course pack and private opponent are excluded. Replaying the fixed-opponent trials requires access to both. Wall-clock search limits can change individual decisions across runs.

## Credits

This is a post-course extension of a COMP3270 Capture project developed with AI coding assistance. The course environment builds on the [UC Berkeley Pacman AI projects](https://ai.berkeley.edu/) by John DeNero, Dan Klein, Pieter Abbeel and contributors. The course team provided the interface, referee and layout generator. Please respect course integrity and redistribution rules.
