#!/usr/bin/env python3

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from decisions import iter_decisions
from evaluate import match_choice
from loader import load_battle
from rl_evaluator import DEFAULT_MODEL_PATH, PPOActionEvaluator, normalize_action_name


def normalize_played_action(engine_action: str, options: dict) -> tuple[str, bool]:
    """Match played action against evaluator options, normalizing -tera for 9-action PPO."""
    is_tera = engine_action.endswith("-tera")
    if engine_action in options:
        return engine_action, is_tera
    base = normalize_action_name(engine_action) if is_tera else engine_action
    return match_choice(base, options), is_tera


def main():
    ap = argparse.ArgumentParser(
        description="Takes a replay and a teamsheet and writes per-turn action evaluations to JSONL."
    )
    ap.add_argument("replay", help="replay .html / .json / .log file, or replay URL")
    ap.add_argument("team", help="team sheet (Showdown export) for one of the players")
    ap.add_argument("--player", choices=["p1", "p2"], default=None, help="player side to review")
    ap.add_argument(
        "--evaluator",
        choices=["ppo", "mcts"],
        default="ppo",
        help="action evaluation backend (default: ppo)",
    )
    ap.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="path to trained PPO checkpoint (.zip) when --evaluator=ppo",
    )
    ap.add_argument(
        "--include-switches",
        action="store_true",
        help="also evaluate forced-switch decisions (kind=switch)",
    )
    ap.add_argument("--out", default="turns.jsonl", help="output JSONL path (default: turns.jsonl)")
    args = ap.parse_args()

    r = load_battle(args.replay, args.team, player=args.player)
    kinds = ("turn", "switch") if args.include_switches else ("turn",)
    records = []

    if args.evaluator == "ppo":
        ppo_eval = PPOActionEvaluator(model_path=args.model)
        for d in iter_decisions(r.battle, r.lines, r.player, kinds=kinds):
            if d.engine_action is None:      # chosen move / revive not gradable
                continue
            res = ppo_eval.evaluate(d.battle)
            scores = res["action_scores"]
            played, is_tera = normalize_played_action(d.engine_action, scores)
            entry = {
                "turn": d.turn,
                "played": played,
                "preferred": res["best_action"],
                "state_win_prob": res["state_win_prob"],
                "action_scores": scores,
            }
            if args.include_switches:
                entry["kind"] = d.kind
            if is_tera:
                entry["tera"] = True
            records.append(entry)
    else:
        from evaluate import evaluate
        from laplace.agent.poke_engine_adapter import build_state

        for d in iter_decisions(r.battle, r.lines, r.player, kinds=kinds):
            if d.engine_action is None:
                continue
            states = [build_state(d.battle, **d.build_kwargs) for _ in range(4)]
            scores = evaluate(states, ms=250)
            played, is_tera = normalize_played_action(d.engine_action, scores)
            entry = {
                "turn": d.turn,
                "played": played,
                "preferred": max(scores, key=lambda m: scores[m]["visits"]),
            }
            if args.include_switches:
                entry["kind"] = d.kind
            if is_tera:
                entry["tera"] = True
            records.append(entry)

    with open(args.out, "w", encoding="utf-8") as f:
        for entry in records:
            f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
