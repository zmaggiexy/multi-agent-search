"""Run paired local games using an existing installation of the course pack."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def summarize(row, events, side, variant="softmax-1", split="local"):
    """Reconstruct both gross scores from referee events. The referee returns a net score."""
    if row["status"] != "ok" or row["fault"] or row["agent_timeout"]:
        raise RuntimeError(f"Unfinished match on {row['layout']}: {row['error']}")
    if side not in ("red", "blue"):
        raise ValueError(side)
    previous = events[0]
    picked, scored = [0, 0], [0, 0]
    for event in events:
        if event["kind"] != "state":
            continue
        team = event["actor"] % 2
        picked[team] += len(previous["food"]) - len(event["food"])
        scored[team] += abs(int(event["score"] - previous["score"]))
        previous = event
    if previous["moves"] != row["moves"] or scored[0] - scored[1] != row["score"]:
        raise ValueError("Inconsistent event trace")
    record = dict(split=split, variant=variant, layout=row["layout"], seed=row["seed"],
                  side=side, moves=row["moves"])
    ours = int(side == "blue")
    for prefix, i in (("team", ours), ("opponent", 1 - ours)):
        held = sum(previous["carried"][i::2])
        lost = picked[i] - scored[i] - held
        if lost < 0:
            raise ValueError("Inconsistent food accounting")
        record.update({f"{prefix}_score": scored[i], f"{prefix}_picked": picked[i],
                       f"{prefix}_lost": lost, f"{prefix}_held": held})
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, required=True, help="Directory containing runtime and support")
    p.add_argument("--opponent", type=Path, help="Trusted team module (default: course demo)")
    p.add_argument("--first", type=int, default=901, help="First RANDOM layout number")
    p.add_argument("--count", type=int, default=1, help="Number of paired layouts")
    p.add_argument("--output", type=Path, default=ROOT / "local" / "matches.csv")
    args = p.parse_args()
    course = args.course.resolve()
    demo = course / "projects/project7-capture/public_baseline.py"
    teams = {"agent": ROOT / "myTeam.py", "opponent": (args.opponent or demo).resolve()}
    referee = course / "support/capture_referee.py"
    for path in [referee, course / "runtime/pacman/capture.py", *teams.values()]:
        if not path.is_file():
            p.error(f"Missing file: {path}")
    if args.count < 1 or args.output.exists():
        p.error("Choose a positive count and an unused output path.")
    sys.path[:0] = [str(course / "runtime"), str(course)]
    from support.capture_match import Match, run_match

    rows = []
    for k in range(args.first, args.first + args.count):
        for side in ("red", "blue"):
            red, blue = ("agent", "opponent") if side == "red" else ("opponent", "agent")
            events = []
            game = Match(red, blue, f"RANDOM{k}", 1, 0)
            row = run_match(game, teams, course / "runtime", referee, 300, 180, 0.5, traces=events)
            record = summarize(row, events, side)
            rows.append(record)
            print(game.layout, side, record["team_score"], record["opponent_score"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} games to {args.output}")


if __name__ == "__main__":
    main()
