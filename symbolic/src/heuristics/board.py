"""Heuristic: the board around the matchup.

Pokemon left on each side, the two actives' status and stat boosts, hazards and screens on
each side, weather and terrain, whether Tera is still available, and whether this is a forced
switch or we are trapped. Random Battles teams are always six.
"""

from ._common import hp_frac, species_id

TEAM_SIZE = 6


def compute(battle):
    me, opp = battle.active_pokemon, battle.opponent_active_pokemon
    opp_fainted = sum(1 for m in battle.opponent_team.values() if m.fainted)
    return {
        "my_remaining": sum(1 for m in battle.team.values() if not m.fainted),
        "opp_remaining": TEAM_SIZE - opp_fainted,
        "my_team_hp": round(sum(hp_frac(m) for m in battle.team.values()), 2),
        "my_active": _mon(me),
        "opp_active": _mon(opp),
        "my_side": sorted(_cond_name(c) for c in (battle.side_conditions or {})),
        "opp_side": sorted(_cond_name(c) for c in (battle.opponent_side_conditions or {})),
        "weather": [_cond_name(w) for w in (battle.weather or {})],
        "fields": [_cond_name(f) for f in (battle.fields or {})],
        "can_tera": bool(getattr(battle, "can_tera", False)),
        "forced_switch": bool(battle.force_switch),
        "trapped": bool(battle.trapped),
    }


def _mon(mon):
    if mon is None:
        return None
    status = getattr(mon, "status", None)
    return {
        "species": species_id(mon),
        "hp": hp_frac(mon),
        "status": status.name.lower() if status is not None else None,
        "boosts": {k: v for k, v in (mon.boosts or {}).items() if v},
        "terastallized": bool(getattr(mon, "is_terastallized", False)),
    }


def _cond_name(c):
    return c.name.lower().replace("_", " ") if hasattr(c, "name") else str(c)
