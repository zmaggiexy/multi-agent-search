# Multi-agent search for Capture the Flag

Two teammates, partial visibility, and a 300-action clock. The team uses alpha–beta search to plan raids and predicts how its teammate will act when the two agents see different parts of the board.

**Held-out result** · 21 wins, 74 draws, 5 losses · **137–89 match points** against one fixed opponent on 50 new layouts, playing both colors on each.

![Food collected, banked, lost on capture and still carried at game end](docs/food.svg)

The opponent collected 78 more food items. Our team still scored 47 more because it returned a larger share of its pickups safely. Stalemates remain common. **69 of the 100 games ended 0–0.**

## Reproduce the analysis

Python 3.12 and its standard library are sufficient for the included data and tests.

```sh
python3 analyze.py
python3 -m unittest discover -s tests -v
```

[Match data](data/matches.csv) contains 500 development games and 100 held-out games. Each row records the team's color, the layout and seed, and food outcomes for each side. The [analysis](analyze.py) checks food accounting and pairs each red game with the corresponding blue game.

## How the team decides

1. **Assign tasks.** Both agents attack by default. A reported invasion triggers one defensive assignment. The planner favors an agent already home, then an unladen one, then the shorter maze route to the threat. When sight is lost, recent food losses and sightings help estimate the return lane.
2. **Choose a fallback.** Each agent reserves a food target or plans a return or interception. The teammates share their reservations and recent observations.
3. **Search the local game.** With a visible opponent, the agent simulates movement, pickups, deposits and captures for up to eight individual actions, usually two turns of its own. It skips unseen opponents. Alpha–beta pruning, cached evaluations and a 5,200-node budget limit the work. An internal time check at roughly 105 ms returns control to the fallback.
4. **Predict the teammate.** At a teammate node the search ranks legal successors by immediate reward plus the team's position evaluation. It follows one branch. The prediction uses only opponents visible in the simulated teammate's view among those known to the acting agent. The previous rule ordering breaks ties.

The [team module](myTeam.py) is the exact file evaluated in the final experiment. Its entry point is `createTeam`. Start with `_assign_response`, `_Arena.move` and `_tactical_action` to follow a decision.

## What changed across experiments?

Each development row covers the same 50 layouts (RANDOM701–750), once per color. A win earns 3 points and a draw earns 1. Points are shown as team–opponent.

| Variant | Change from previous row | W | D | L | Points |
|---|---|---:|---:|---:|---:|
| fixed | Initial attack and defense roles, optimal teammate in search | 24 | 52 | 24 | 124–124 |
| dual | Two attackers and one temporary responder during an invasion | 23 | 64 | 13 | 133–103 |
| rules | Predict one teammate action by rule priority | 12 | 86 | 2 | 122–92 |
| greedy | Rank teammate actions by one-step evaluation | 10 | 89 | 1 | 119–92 |
| final | Reduce the nearest-food distance weight from 0.65 to 0.20 | 25 | 68 | 7 | **143–89** |

The largest gain came from the last change. Across the same layouts, lowering the distance weight turned 18 draws into wins, but also turned 7 draws into losses. The weight affects both the acting agent and its prediction of its teammate. This experiment cannot separate those two effects.

## Held-out evaluation

The final policy was frozen before running RANDOM901–950. All 50 full layouts were new. They contained 32 distinct wall arrangements. Every game used environment seed 0, a 300-action limit and a 0.5-second referee limit per decision.

| Team color | Wins | Draws | Losses | Points | Food banked |
|---|---:|---:|---:|---:|---:|
| Red | 6 | 41 | 3 | 59–50 | 28–15 |
| Blue | 15 | 33 | 2 | 78–39 | 52–18 |
| **Total** | **21** | **74** | **5** | **137–89** | **80–33** |

Combining both colors on each layout gives **16 ahead, 31 tied, 3 behind** by match points. An exact two-sided sign test on the 19 non-tied layout pairs gives *p* = 0.00443 under equal chances of leading or trailing. The result is specific to this opponent and layout generator. The color imbalance and high draw rate are reasons to test more opponents and map families.

## Run a local match

The game requires the COMP3270 P7 course pack with `runtime/`, `support/` and `projects/` in their original locations. Use a local copy you have permission to run. The following command runs two games against the pack's public demonstration team.

```sh
python3 play.py --course /path/to/course --first 901 --count 1
python3 analyze.py local/matches.csv
```

For a different matchup, supply `--opponent /path/to/team.py` and an unused `--output local/other.csv`. Only run team modules you trust. To play both colors on all held-out layouts, set `--count 50`.

The course runtime, the private opponent, historical team modules and original submissions are excluded. The published CSV supports recomputing the results. Replaying the original matchup requires separate access to the opponent and course pack.

## Credits

This is a post-course extension of a COMP3270 Capture agent. The experiments and implementation were developed with AI coding assistance. The course environment builds on the [UC Berkeley Pacman AI projects](https://ai.berkeley.edu/) by John DeNero, Dan Klein, Pieter Abbeel and contributors. The course team provided the Capture interface, referee and layout generator. Please respect the course's academic integrity and redistribution rules.
