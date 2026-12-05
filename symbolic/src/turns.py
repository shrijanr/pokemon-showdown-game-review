#!/usr/bin/env python3

"""The played move and the engine's preferred move for every turn of a replay: the payload
the front end gets.

    python turns.py examples/game1.html examples/game1_p1_team.txt --out turns.jsonl
"""

import argparse
import json

from grade import grade_battle
from replay import load_battle
from paths import output_path


def turn_payload(replay, team, player=None, samples=4, ms=250):
    """[{"turn", "played", "preferred"}] for every turn whose choice shows in the log."""
    loaded = load_battle(replay, team, player)
    return [{"turn": r["turn"], "played": r["played"], "preferred": r["engine"]["pick"]}
            for r in grade_battle(loaded, samples, ms, kinds=("turn",))
            if r["engine"] is not None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", help="replay .html / .json / .log file, or replay URL")
    ap.add_argument("team", help="team sheet (Showdown export) for one of the players")
    ap.add_argument("--player", choices=["p1", "p2"])
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--ms", type=int, default=250)
    ap.add_argument("--out", default="turns.jsonl")
    args = ap.parse_args()

    with open(output_path(args.out), "w", encoding="utf-8") as f:
        for entry in turn_payload(args.replay, args.team, args.player, args.samples, args.ms):
            f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
