#!/usr/bin/env python3

"""Grade a player's decisions in a replay against poke-engine.

    python grade.py examples/game1.html examples/game1_p1_team.txt --turns 1-10

Only public information about the opponent goes into the search, so the engine is judged
on what the player could see.
"""

import argparse
import json
import logging
from dataclasses import asdict

from paths import output_path

from poke_env.data import GenData, to_id_str
from poke_engine import monte_carlo_tree_search

from laplace.agent.poke_engine_adapter import build_state

from decisions import iter_decisions
from replay import load_battle

_DEX = GenData.from_gen(9).pokedex


def pool_mcts(states, ms):
    """Run MCTS on each determinized state and pool the root results.

    Returns {move_choice: {"visits", "share", "value"}}: share is the fraction of all
    visits, value the mean score per visit (roughly a 0..1 win expectation). The most
    visited move is the engine's pick."""
    pooled, total = {}, 0
    for state in states:
        result = monte_carlo_tree_search(state, duration_ms=ms)
        total += result.total_visits
        for r in result.side_one:
            visits, score = pooled.get(r.move_choice, (0, 0.0))
            pooled[r.move_choice] = (visits + r.visits, score + r.total_score)
    return {m: {"visits": v, "share": v / total if total else 0.0, "value": s / v if v else 0.0}
            for m, (v, s) in pooled.items()}


def _base_species(sid):
    return to_id_str((_DEX.get(sid) or {}).get("baseSpecies", sid))


def match_choice(played, options):
    """The engine's name for the played action. Switch targets can differ by forme between
    the log and the sheet (Greninja-Bond shows as Greninja, Palafin-Hero vs palafin), so
    fall back to the base species."""
    if played in options or not played.startswith("switch "):
        return played
    want = _base_species(played[len("switch "):])
    hits = [o for o in options if o.startswith("switch ") and _base_species(o[len("switch "):]) == want]
    return hits[0] if len(hits) == 1 else played


def summarize(battle):
    me, them = battle.active_pokemon, battle.opponent_active_pokemon
    return {
        "active": me.species if me else None,
        "active_hp": round(me.current_hp_fraction, 2) if me else None,
        "opp_active": them.species if them else None,
        "opp_hp": round(them.current_hp_fraction, 2) if them else None,
        "opp_revealed_moves": list(them.moves) if them else [],
        "opp_seen": [m.species for m in battle.opponent_team.values()],
    }


def grade_decision(decision, samples=4, ms=250, keep_states=False):
    """One record (a JSON-ready dict) for one Decision. "engine" is None when the played
    action can't be graded, with the reason in "skipped"."""
    point = decision.point
    record = {
        "turn": point.turn,
        "kind": point.kind,
        "player": point.player,
        "action": asdict(point.action),
        "opponent_action": asdict(point.opponent_action) if point.opponent_action else None,
        "summary": summarize(decision.battle),
        "pending": decision.build_kwargs["pending"],
        "played": None,
        "engine": None,
        "skipped": None,
    }
    choice = point.action.engine_choice()
    if choice is None:
        record["skipped"] = point.action.reason or f"{point.kind} {point.action.target} not graded"
        return record

    states = [build_state(decision.battle, **decision.build_kwargs) for _ in range(samples)]
    scores = pool_mcts(states, ms)
    record["played"] = match_choice(choice, scores)
    record["engine"] = {"pick": max(scores, key=lambda m: scores[m]["visits"]), "scores": scores}
    if keep_states:
        record["engine_states"] = [s.to_string() for s in states]
    return record


def grade_battle(loaded, samples=4, ms=250, kinds=("turn", "switch"), turns=None,
                 keep_states=False):
    """Yield a record for every decision in a LoadedReplay (optionally only some turns)."""
    for d in iter_decisions(loaded.battle, loaded.lines, loaded.player, kinds=kinds):
        if turns and d.point.turn not in turns:
            continue
        yield grade_decision(d, samples, ms, keep_states)


# command line

def _parse_turns(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def _pct(x):
    return "?" if x is None else f"{x:.0%}"


def format_record(rec, top=3):
    s = rec["summary"]
    label = {"turn": "", "switch": " (forced switch)", "revive": " (Revival Blessing)"}[rec["kind"]]
    out = [f"Turn {rec['turn']:>3}{label}  {s['active']} ({_pct(s['active_hp'])}) "
           f"vs {s['opp_active']} ({_pct(s['opp_hp'])})"]
    if rec["engine"] is None:
        out.append(f"      skipped: {rec['skipped']}")
        return "\n".join(out)

    scores, pick = rec["engine"]["scores"], rec["engine"]["pick"]
    played = scores.get(rec["played"])
    if played is None:
        out.append(f"      played  {rec['played']:<28} NOT among engine options {list(scores)}")
    else:
        verdict = ("== engine pick" if rec["played"] == pick
                   else f"value gap {scores[pick]['value'] - played['value']:+.3f}")
        out.append(f"      played  {rec['played']:<28} value {played['value']:.3f}  "
                   f"share {played['share']:5.1%}   {verdict}")
    ranked = sorted(scores.items(), key=lambda kv: -kv[1]["visits"])
    for move, v in ranked[:top]:
        out.append(f"      engine  {move:<28} value {v['value']:.3f}  share {v['share']:5.1%}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", help="replay .html / .json / .log file, or replay URL")
    ap.add_argument("team", help="team sheet (Showdown export) for the graded player")
    ap.add_argument("--player", choices=["p1", "p2"], help="default: guessed from the team sheet")
    ap.add_argument("--samples", type=int, default=4, help="determinized opponent worlds per decision")
    ap.add_argument("--ms", type=int, default=250, help="MCTS time per world, in ms")
    ap.add_argument("--turns", help="e.g. '1-10' or '3,7,12'")
    ap.add_argument("--no-switches", action="store_true", help="skip forced-switch decisions")
    ap.add_argument("--top", type=int, default=3, help="engine options to print")
    ap.add_argument("--dump", help="write one JSON record per decision to this JSONL file")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.ERROR, format="%(message)s")

    loaded = load_battle(args.replay, args.team, args.player)
    kinds = ("turn",) if args.no_switches else ("turn", "switch")
    print(f"Grading {loaded.player}: {args.samples} worlds x {args.ms} ms per decision\n")

    dump = open(output_path(args.dump), "w", encoding="utf-8") if args.dump else None
    try:
        for rec in grade_battle(loaded, args.samples, args.ms, kinds, _parse_turns(args.turns),
                                keep_states=bool(dump)):
            print(format_record(rec, args.top) + "\n")
            if dump and rec["engine"] is not None:
                dump.write(json.dumps(rec) + "\n")
    finally:
        if dump:
            dump.close()
            print(f"wrote graded decisions to {args.dump}")


if __name__ == "__main__":
    main()
