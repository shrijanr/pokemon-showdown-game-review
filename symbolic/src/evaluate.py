#!/usr/bin/env python3

r"""Grade a player's decisions in a replay with poke-engine.

    python replay_eval.py examples/game1.html examples/game1_p1_team.txt --turns 1-10

Pipeline
  replay_loader.load_battle   replay + team sheet -> empty poke-env Battle for that player
  engine_state.iter_decisions feeds the log; at every choice the player made, puts the Battle
                              in live-game form and says what the player did
  laplace build_state         Battle -> K poke-engine States, opponent's hidden info sampled
  evaluate (here)             MCTS on each State, pooled; played move vs the engine's pick

Only PUBLIC information about the opponent is used -- the same thing the player could see --
so the engine is judged on the same information the human had.
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from poke_env.data import GenData, to_id_str

from decisions import iter_decisions
from laplace.agent.poke_engine_adapter import build_state
from poke_engine import monte_carlo_tree_search
from loader import load_battle

GEN = 9
_DEX = GenData.from_gen(GEN).pokedex


def evaluate(states, ms):
    """Pool MCTS over several determinized worlds.

    Returns {move_choice: {"visits", "share", "value"}} where value = mean score per visit
    (roughly the engine's win expectation for that move, 0..1) and share = fraction of all
    visits. MCTS convention: the move with the most visits is the engine's pick."""
    pooled = {}
    total = 0
    for st in states:
        res = monte_carlo_tree_search(st, duration_ms=ms)
        total += res.total_visits
        for r in res.side_one:
            p = pooled.setdefault(r.move_choice, [0, 0.0])
            p[0] += r.visits
            p[1] += r.total_score
    return {m: {"visits": v, "share": v / total if total else 0.0,
                "value": s / v if v else 0.0} for m, (v, s) in pooled.items()}


def _base_species(species_id):
    entry = _DEX.get(species_id) or {}
    return to_id_str(entry.get("baseSpecies", species_id))


def match_choice(played, options):
    """The engine's name for the played action.

    Switch targets can differ by forme between the log and the team sheet: the log shows
    'Greninja' for a Greninja-Bond, and a Palafin that has gone Hero is 'Palafin-Hero' in the
    log but 'palafin' on the sheet. Fall back to matching on base species."""
    if played in options or not played.startswith("switch "):
        return played
    want = _base_species(played[7:])
    hits = [o for o in options if o.startswith("switch ") and _base_species(o[7:]) == want]
    return hits[0] if len(hits) == 1 else played


def _parse_turns(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def _summary(b):
    me, them = b.active_pokemon, b.opponent_active_pokemon
    return {
        "active": me.species if me else None,
        "active_hp": round(me.current_hp_fraction, 2) if me else None,
        "opp_active": them.species if them else None,
        "opp_hp": round(them.current_hp_fraction, 2) if them else None,
        "opp_revealed_moves": list(them.moves) if them else [],
        "opp_seen": [m.species for m in b.opponent_team.values()],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", help="replay .html / .json / .log file, or replay URL")
    ap.add_argument("team", help="team sheet (Showdown export format) for the evaluated player")
    ap.add_argument("--player", choices=["p1", "p2"], help="whose decisions to grade (default: guessed from team)")
    ap.add_argument("--samples", type=int, default=4, help="determinized opponent worlds per decision")
    ap.add_argument("--ms", type=int, default=250, help="MCTS time per world, in ms")
    ap.add_argument("--turns", help="e.g. '1-10' or '3,7,12'")
    ap.add_argument("--no-switches", action="store_true", help="skip forced-switch decisions")
    ap.add_argument("--top", type=int, default=3, help="how many engine options to print")
    ap.add_argument("--dump", help="write one JSON record per graded decision to this JSONL file")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.ERROR, format="%(message)s")

    r = load_battle(args.replay, args.team, args.player)
    wanted = _parse_turns(args.turns)
    kinds = ("turn",) if args.no_switches else ("turn", "switch")
    out = open(args.dump, "w", encoding="utf-8") if args.dump else None

    print(f"Evaluating {r.player}: {args.samples} worlds x {args.ms} ms per decision\n")
    for d in iter_decisions(r.battle, r.lines, r.player, kinds=kinds):
        if wanted and d.turn not in wanted:
            continue
        s = _summary(d.battle)
        label = {"turn": f"Turn {d.turn:>3}", "switch": f"Turn {d.turn:>3} (forced switch)",
                 "revive": f"Turn {d.turn:>3} (Revival Blessing)"}[d.kind]
        head = f"{label}  {s['active']} ({s['active_hp']:.0%}) vs {s['opp_active']} ({s['opp_hp']:.0%})"
        if not d.action["known"]:
            print(f"{head}\n      skipped: {d.action['reason']}\n")
            continue
        if d.engine_action is None:               # Revival Blessing pick: no engine option
            print(f"{head}\n      not graded: {d.kind} {d.action['target']}\n")
            continue

        states = [build_state(d.battle, **d.build_kwargs) for _ in range(args.samples)]
        scores = evaluate(states, args.ms)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1]["visits"])
        best, b = ranked[0]
        played = match_choice(d.engine_action, scores)
        p = scores.get(played)
        print(head)
        if p is None:
            print(f"      played  {played:<28} NOT among engine options {list(scores)}")
        else:
            verdict = "== engine pick" if played == best else f"value gap {b['value'] - p['value']:+.3f}"
            print(f"      played  {played:<28} value {p['value']:.3f}  share {p['share']:5.1%}   {verdict}")
        for m, v in ranked[:args.top]:
            print(f"      engine  {m:<28} value {v['value']:.3f}  share {v['share']:5.1%}")
        print()

        if out:
            out.write(json.dumps({
                "turn": d.turn, "kind": d.kind, "player": d.player,
                "action": d.action, "engine_action": played,
                "opponent_action": d.opponent_action, "summary": s,
                "pending": d.build_kwargs["pending"],
                "engine": {"pick": best, "scores": scores},
                "engine_states": [st.to_string() for st in states],
            }) + "\n")
    if out:
        out.close()
        print(f"wrote graded decisions to {args.dump}")


if __name__ == "__main__":
    main()
