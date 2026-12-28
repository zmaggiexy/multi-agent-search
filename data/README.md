# Match records

The CSV is an anonymized extract from completed referee traces. It contains six blocks of 100 games. The five development policies reuse the same 50 layouts. Only the final policy was evaluated on the separate held-out set.

| Column | Meaning |
|---|---|
| `split` | Development, held-out, or local for a new run |
| `variant` | Policy label in the [experiment table](../README.md#what-changed-across-experiments) |
| `layout`, `seed` | Layout generator identifier and independent environment seed |
| `side` | Color controlled by the evaluated team |
| `moves` | Individual actions across all four agents |
| `*_score` | Food deposited on crossing home, reconstructed from score changes |
| `*_picked` | Food removed from the board by that side |
| `*_held` | Total carried by the two teammates at the end |
| `*_lost` | Picked minus scored minus held |

The prefixes `team_` and `opponent_` stay fixed when colors swap. Each color pair is one unit for the paired sign test. A pair of draws and a win plus a loss both yield zero match-point margin. The test excludes both kinds of ties.
