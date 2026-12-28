"""Validate paired Capture results and summarize them using only the standard library."""
import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "reopened.csv"
ARCHIVE = DATA.with_name("matches.csv")


def load(path=DATA):
    groups = defaultdict(list)
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            for key in row:
                if key not in ("split", "variant", "layout", "side"):
                    row[key] = int(row[key])
            for prefix in ("team", "opponent"):
                scored, picked, lost, held = (row[f"{prefix}_{k}"]
                                               for k in ("score", "picked", "lost", "held"))
                if min(scored, picked, lost, held) < 0 or picked != scored + lost + held:
                    raise ValueError(f"Food mismatch on {row['layout']}")
            groups[row["split"], row["variant"]].append(row)
    if not groups:
        raise ValueError("Expected at least one match pair")
    return groups


def result(row):
    a, b = row["team_score"], row["opponent_score"]
    return (a > b) - (a < b)


def paired_margins(rows):
    """Points difference on each layout and seed, keeping both colors together."""
    pairs = defaultdict(dict)
    for row in rows:
        key = row["layout"], row["seed"]
        side = row["side"]
        if side not in ("red", "blue") or side in pairs[key]:
            raise ValueError(f"Invalid or duplicate side for {key}")
        pairs[key][side] = 3 * result(row)
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Every layout and seed requires both sides")
    return [sum(pair.values()) for pair in pairs.values()]


def summary(rows):
    counts = Counter(map(result, rows))
    w, d, l = counts[1], counts[0], counts[-1]
    return w, d, l, 3*w + d, 3*l + d


def sign_test(margins):
    """Exact two-sided sign test conditional on non-tied pairs."""
    wins = sum(m > 0 for m in margins)
    losses = sum(m < 0 for m in margins)
    n = wins + losses
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n)


def points_by_layout(rows):
    """Pool the evaluated team's two color scores on each layout."""
    paired_margins(rows)  # Require one game of each color at the same seed.
    values = Counter()
    for row in rows:
        values[row["layout"], row["seed"]] += {1: 3, 0: 1, -1: 0}[result(row)]
    return values


def compare(candidate, baseline):
    """Paired delta in our own match points, preserving both sides of each map."""
    new, old = points_by_layout(candidate), points_by_layout(baseline)
    if new.keys() != old.keys():
        raise ValueError("Policies must cover identical layout and seed pairs")
    deltas = [new[k] - old[k] for k in sorted(old, key=lambda k: (len(k[0]), k))]
    rng = random.Random(3270)
    samples = sorted(sum(rng.choices(deltas, k=len(deltas))) for _ in range(10_000))
    return sum(deltas), samples[250], samples[9749]


def compare_policies(groups, candidate, baseline):
    def policy(name):
        return groups["comparison", name]

    new, old = policy(candidate), policy(baseline)
    delta, low, high = compare(new, old)
    print(f"{candidate} vs {baseline} in the comparison split")
    print(f"  Change in team points {delta:+d}, paired 95% bootstrap interval [{low:+d}, {high:+d}]")
    before = {(r["layout"], r["seed"], r["side"]): result(r) for r in old}
    transitions = Counter((before[r["layout"], r["seed"], r["side"]], result(r)) for r in new)
    print("  Outcomes     new W    D    L")
    for i, label in [(1, "W"), (0, "D"), (-1, "L")]:
        print(f"  old {label}         " + "".join(f"{transitions[i, j]:5}" for j in (1, 0, -1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=DATA)
    parser.add_argument("--compare", nargs=2, metavar=("CANDIDATE", "BASELINE"),
                        help="Compare two policies on the same fixed opponent and maps")
    parser.add_argument("--details", action="store_true", help="Include side and food breakdowns")
    args = parser.parse_args()
    groups = load(args.csv)
    if args.compare:
        if any(("comparison", name) not in groups for name in args.compare):
            parser.error("Use comparison policy IDs from data/reopened.csv")
        compare_policies(groups, *args.compare)
        return
    print("Split         Policy                W    D    L     Points   Food banked   0-0")
    for (split, variant), rows in groups.items():
        margins = paired_margins(rows)
        w, d, l, ours, theirs = summary(rows)
        food = sum(r["team_score"] for r in rows)
        opponent = sum(r["opponent_score"] for r in rows)
        blanks = sum(r["team_score"] == r["opponent_score"] == 0 for r in rows)
        print(f"{split:<13} {variant:<18} {w:4} {d:4} {l:4}  "
              f"{ours:4}–{theirs:<4}    {food:3}–{opponent:<5} {blanks:4}")
        if args.details or split in ("held-out", "direct", "local"):
            print("  Paired layouts (ahead / tied / behind):",
                  sum(x > 0 for x in margins), margins.count(0), sum(x < 0 for x in margins))
            p = sign_test(margins)
            if p is not None:
                print(f"  Two-sided sign test on non-ties: p = {p:.5f}")
            for side in ("red", "blue"):
                print(f"  {side} W / D / L:", *summary([r for r in rows if r["side"] == side])[:3])
            for prefix in ("team", "opponent"):
                values = [sum(r[f"{prefix}_{k}"] for r in rows)
                          for k in ("picked", "score", "lost", "held")]
                print(f"  {prefix} picked / banked / lost / held:", *values)


if __name__ == "__main__":
    main()
