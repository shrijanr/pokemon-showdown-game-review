"""Per-turn heuristics derived from a live-form poke-env Battle.

    from heuristics import compute_heuristics
    for d in iter_decisions(battle, lines, player):
        h = compute_heuristics(d.battle)     # JSON-safe dict, one key per heuristic

Each heuristic is its own module with `compute(battle) -> dict | None` (None when it doesn't
apply, e.g. no KO calc on a forced switch). Adding one is a new module plus a line in
HEURISTICS; feedback.py renders whichever keys are present. A heuristic that raises is
recorded as None so one odd battle state can't sink the whole review.

turns.py calls this inside the decision loop (the only place the Battle is in live form)
and writes the result to each record's "heuristics" field.
"""

import logging

from . import board, damage, speed, switches
from ._common import KNOWLEDGE, move_name, species_id, species_name

log = logging.getLogger(__name__)

HEURISTICS = {
    "board": board.compute,
    "speed": speed.compute,
    "damage": damage.compute,
    "switches": switches.compute,
}


def compute_heuristics(battle, names=None):
    out = {}
    for name, fn in HEURISTICS.items():
        if names is not None and name not in names:
            continue
        try:
            out[name] = fn(battle)
        except Exception as exc:  # noqa: BLE001
            log.warning("heuristic %s failed on turn %s: %s", name, battle.turn, exc)
            out[name] = None
    out["names"] = display_names(battle)
    return out


def display_names(battle):
    """id -> display name for every species and move the prompt might mention, so the
    server can render nice names without poke-env installed."""
    names = {}
    mons = list(battle.team.values()) + list(battle.opponent_team.values())
    for mon in mons:
        sid = species_id(mon)
        names[sid] = species_name(sid)
        for mid in mon.moves:
            names[mid] = move_name(mid)
    opp = battle.opponent_active_pokemon
    if opp is not None:
        for mid in KNOWLEDGE.move_probs(opp):
            names.setdefault(mid, move_name(mid))
    for mv in battle.available_moves:
        names.setdefault(mv.id, move_name(mv.id))
    return names
