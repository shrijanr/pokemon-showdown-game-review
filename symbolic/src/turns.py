#!/usr/bin/env python3

from loader import load_battle
from decisions import iter_decisions
from evaluate import evaluate, match_choice
from laplace.agent.poke_engine_adapter import build_state
import json
import argparse

def main():
    ap = argparse.ArgumentParser(description="Takes a replay and a teamsheet and returns a dictionary containing the played move and the preferred move for every applicable turn.")
    ap.add_argument("replay", help="replay .html / .json / .log file, or replay URL")
    ap.add_argument("team", help="team sheet (Showdown export) for one of the players")
    args = ap.parse_args()

    r = load_battle(args.replay, args.team)
    moves = {}
    for d in iter_decisions(r.battle, r.lines, r.player, kinds=("turn",)):
        if d.engine_action is None:      # chosen move not shown in the log
            continue
        states = [build_state(d.battle, **d.build_kwargs) for _ in range(4)]
        scores = evaluate(states, ms=250)
        moves[d.turn] = {
            "played": match_choice(d.engine_action, scores),
            "preferred": max(scores, key=lambda m: scores[m]["visits"]),
        }

    with open("turns.jsonl", "w") as f:
        for turn, entry in moves.items():
            f.write(json.dumps({"turn": turn, **entry}) + "\n")

if __name__ == '__main__':
    main()