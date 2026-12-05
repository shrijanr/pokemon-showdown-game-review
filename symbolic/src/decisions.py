#!/usr/bin/env python3

"""Replay a battle and stop at every choice the player made, with the Battle in the form a
live game would have handed them.

    r = load_battle("examples/game1.html", "examples/game1_p1_team.txt")
    for d in iter_decisions(r.battle, r.lines, r.player):
        state = build_state(d.battle, **d.build_kwargs)  
        print(d.point.turn, d.point.kind, d.point.action.engine_choice())

It's the same Battle object every time, and it's only in live form inside the loop body:
read what you need there, or deepcopy it.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict

from poke_env.data import to_id_str

from actions import DecisionPoint, plan_decisions
from live import Tracker, live_view
from replay import feed_line

ALL_KINDS = ("turn", "switch", "revive")


@dataclass
class Decision:
    point: DecisionPoint
    battle: Any                     # poke-env Battle, in live form
    build_kwargs: Dict[str, Any]    # build_state(battle, **build_kwargs)


def iter_decisions(battle, lines, player, kinds=ALL_KINDS):
    """Feed lines into battle (from load_battle) and yield a Decision at every
    choice the player made, of the given kinds."""
    queue = deque(p for p in plan_decisions(lines, player) if p.kind in kinds)
    tracker = Tracker(battle, player)
    for i in range(len(lines) + 1):
        while queue and queue[0].line_index == i:
            point = queue.popleft()
            if point.kind == "revive":
                mon = battle.team.get(f"{player}: {point.action.target}")
                point.action.target = to_id_str(mon.species if mon else point.action.target)
            with live_view(battle, tracker, point):
                yield Decision(point, battle, tracker.build_kwargs())
        if i < len(lines):
            feed_line(battle, lines[i])
            tracker.observe(lines[i], lines[i + 1] if i + 1 < len(lines) else "")


def main():
    import argparse
    from replay import load_battle

    ap = argparse.ArgumentParser(description="List every decision point and its request fields.")
    ap.add_argument("replay")
    ap.add_argument("team")
    ap.add_argument("--player", choices=["p1", "p2"])
    args = ap.parse_args()

    r = load_battle(args.replay, args.team, args.player)
    for d in iter_decisions(r.battle, r.lines, r.player):
        b, a = d.battle, d.point.action
        played = a.engine_choice() or (f"revive {a.target}" if a.known else f"? ({a.reason})")
        flags = [f for f in ("force_switch", "trapped", "maybe_trapped") if getattr(b, f)]
        if d.build_kwargs["pending"]:
            flags.append(f"pending={d.build_kwargs['pending']}")
        active = b.active_pokemon.species if b.active_pokemon else "-"
        print(f"turn {d.point.turn:>3} {d.point.kind:6} {active:16} played {played:28} "
              f"legal={[m.id for m in b.available_moves]} {' '.join(flags)}")


if __name__ == "__main__":
    main()