"""Heuristic: the KO calc for the current matchup.

For every move we can click: estimated damage to the opposing active, whether it KOs from
the HP it has now, and whether it lands before the opponent's biggest threat (priority, then
speed). For the opponent: its likely attacking moves (revealed, or carried by enough of the
randbats sets still consistent with what it has shown) and what each does to our active.
The summary answers "can I KO first?" and "can it KO me first?".

This script has not been yet extended to take into account weather effects, screens (aurora veil, light screen, reflect), or several items (life orb, choice items)
for the player active or opponent active. 
"""

from . import speed as speed_h
from ._common import (KNOWLEDGE, damage, get_move, hits_to_ko, hp_frac, is_attack,
                      ko_chance, safe_priority)

# An unrevealed opponent move is listed if at least this share of its possible sets run it.
MIN_MOVE_PROB = 0.3
MAX_OPP_MOVES = 4
_KO_YES = ("guaranteed", "likely")


def compute(battle):
    me, opp = battle.active_pokemon, battle.opponent_active_pokemon
    if me is None or opp is None or me.fainted or battle.force_switch:
        return None
    spd = speed_h.compute(battle) or {}
    faster = spd.get("faster", "tie")
    my_hp, opp_hp = hp_frac(me), hp_frac(opp)

    opp_moves = _opp_attacks(opp, me, my_hp)
    threat = _main_threat(opp_moves)
    threat_move = get_move(threat["move"]) if threat else None

    my_moves = []
    for mv in battle.available_moves:
        dmg = damage(me, mv, opp)
        first = speed_h.i_move_first(mv, threat_move, faster)
        entry = {
            "move": mv.id,
            "category": mv.category.name.lower(),
            "type": mv.type.name.lower() if mv.type is not None else None,
            "priority": safe_priority(mv),
            "damage": round(dmg, 3),
            "ko": ko_chance(dmg, opp_hp),
            "hits_to_ko": hits_to_ko(dmg, opp_hp),
            "moves_first": first,
        }
        if is_attack(mv):
            try:
                entry["effectiveness"] = float(opp.damage_multiplier(mv))
            except Exception:
                pass
        my_moves.append(entry)

    best = max(my_moves, key=lambda m: m["damage"], default=None)
    ko_moves = [m for m in my_moves if m["ko"] in _KO_YES]
    ko_first = [m for m in ko_moves if m["moves_first"]]
    opp_ko = bool(threat and threat["ko"] in _KO_YES)
    opp_first = None
    if threat:
        mine = get_move(best["move"]) if best else None
        f = speed_h.i_move_first(mine, threat_move, faster)
        opp_first = None if f is None else not f

    return {
        "my_hp": my_hp,
        "opp_hp": opp_hp,
        "my_moves": my_moves,
        "opp_moves": opp_moves,
        "summary": {
            "best_move": best["move"] if best and best["damage"] > 0 else None,
            "best_damage": best["damage"] if best else 0.0,
            "hits_to_ko_opp": best["hits_to_ko"] if best else None,
            "i_can_ko": bool(ko_moves),
            "i_ko_first": [m["move"] for m in ko_first],
            "opp_threat": threat["move"] if threat else None,
            "opp_threat_damage": threat["damage"] if threat else 0.0,
            "opp_can_ko": opp_ko,
            "opp_moves_first": opp_first,
            "hits_to_ko_me": threat["hits_to_ko"] if threat else None,
        },
    }


def _opp_attacks(opp, me, my_hp):
    revealed = set(opp.moves.keys())
    out = []
    for mid, p in KNOWLEDGE.move_probs(opp).items():
        if mid not in revealed and p < MIN_MOVE_PROB:
            continue
        mv = get_move(mid)
        if not is_attack(mv):
            continue
        dmg = damage(opp, mv, me)
        out.append({
            "move": mid,
            "revealed": mid in revealed,
            "prob": round(min(p, 1.0), 2),
            "priority": safe_priority(mv),
            "damage": round(dmg, 3),
            "ko": ko_chance(dmg, my_hp),
            "hits_to_ko": hits_to_ko(dmg, my_hp),
        })
    out.sort(key=lambda m: (-m["damage"] * (1.0 if m["revealed"] else m["prob"]), m["move"]))
    return out[:MAX_OPP_MOVES]


def _main_threat(opp_moves):
    """The hit to plan around: the hardest-hitting revealed or at-least-even-odds move,
    else the best probability-weighted one."""
    likely = [m for m in opp_moves if m["revealed"] or m["prob"] >= 0.5]
    pool = likely or opp_moves
    return max(pool, key=lambda m: m["damage"], default=None)
