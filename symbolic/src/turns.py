#!/usr/bin/env python3

"""The played move and preferred move/action scores for every turn of a replay:
the payload the front end gets.

    python turns.py examples/game1.html examples/game1_p1_team.txt --out turns.jsonl
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "legacy"))  # grade.py moved there

from decisions import iter_decisions
from grade import grade_battle, match_choice
from heuristics import compute_heuristics
from paths import output_path
from replay import load_battle
from rl_evaluator import DEFAULT_MODEL_PATH, PPOActionEvaluator, normalize_action_name


def normalize_played_action(engine_action: str, options: dict) -> tuple[str, bool]:
    """Match played action against evaluator options, normalizing -tera for 9-action PPO."""
    is_tera = engine_action.endswith("-tera")
    if engine_action in options:
        return engine_action, is_tera
    base = normalize_action_name(engine_action) if is_tera else engine_action
    return match_choice(base, options), is_tera

def safe(obj, attr, default=None):
    val = getattr(obj, attr, default)
    # a method slipped in: don't call it, drop it
    if callable(val): 
        return default
    # enums like Status / PokemonType
    if hasattr(val, "name"): 
        return val.name
    return val

def mon_to_dict(mon):
    if mon is None:
        return None
    return {
        "species": safe(mon, "species"),
        "hp": round(safe(mon, "current_hp_fraction", 0) or 0, 2),
        "status": safe(mon, "status"),
        "boosts": {k: v for k, v in (safe(mon, "boosts", {}) or {}).items() if v},
        "item": safe(mon, "item"),
        "ability": safe(mon, "ability"),
        "tera": safe(mon, "tera_type"),
        "terastallized": bool(safe(mon, "is_terastallized", False)),
        "known_moves": list((safe(mon, "moves", {}) or {}).keys()),
    }

def battle_to_dict(battle):
    return {
        "turn": battle.turn,
        "my_active": mon_to_dict(battle.active_pokemon),
        "opp_active": mon_to_dict(battle.opponent_active_pokemon),
        "my_bench": [mon_to_dict(m) for m in battle.team.values()
                     if not m.active and not m.fainted],
        "opp_revealed": [mon_to_dict(m) for m in battle.opponent_team.values()],
        "weather": [w.name for w in battle.weather],
        "fields": [f.name for f in battle.fields],
        "my_side": [s.name for s in battle.side_conditions],
        "opp_side": [s.name for s in battle.opponent_side_conditions],
    }

def turn_payload(
    replay,
    team,
    player=None,
    samples=4,
    ms=250,
    evaluator="ppo",
    model=str(DEFAULT_MODEL_PATH),
    include_switches=True,
):
    """Per-decision payload for every turn whose choice shows in the log."""
    loaded = load_battle(replay, team, player)
    kinds = ("turn", "switch") if include_switches else ("turn",)

    if evaluator == "ppo":
        ppo_eval = PPOActionEvaluator(model_path=model)
        out = []
        for d in iter_decisions(loaded.battle, loaded.lines, loaded.player):
            choice = d.point.action.engine_choice()
            if choice is None:
                continue
            res = ppo_eval.evaluate(d.battle)
            scores = res["action_scores"]
            played, is_tera = normalize_played_action(choice, scores)
            entry = {
                "turn": d.point.turn,
                "played": played,
                "preferred": res["best_action"],
                "state_win_prob": res["state_win_prob"],
                "action_scores": scores,
                "battle": battle_to_dict(d.battle),
                # derived features for the LLM feedback prompt (feedback.py)
                "heuristics": compute_heuristics(d.battle),
            }
            if include_switches:
                entry["kind"] = d.point.kind
            if is_tera:
                entry["tera"] = True
            out.append(entry)
        return out

    out = []
    for r in grade_battle(loaded, samples, ms, kinds=kinds):
        if r["engine"] is None:
            continue
        entry = {
            "turn": r["turn"],
            "played": r["played"],
            "preferred": r["engine"]["pick"],
        }
        if include_switches:
            entry["kind"] = r["kind"]
        out.append(entry)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", help="replay .html / .json / .log file, or replay URL")
    ap.add_argument("team", help="team sheet (Showdown export) for one of the players")
    ap.add_argument("--player", choices=["p1", "p2"])
    ap.add_argument("--evaluator", choices=["ppo", "mcts"], default="ppo")
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--include-switches", action="store_true")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--ms", type=int, default=250)
    ap.add_argument("--out", default="turns.jsonl")
    args = ap.parse_args()

    rows = turn_payload(
        args.replay,
        args.team,
        args.player,
        samples=args.samples,
        ms=args.ms,
        evaluator=args.evaluator,
        model=args.model,
        include_switches=args.include_switches,
    )
    with open(output_path(args.out), "w", encoding="utf-8") as f:
        for entry in rows:
            f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
