"""Heuristic: who moves first.

Speed is compared on effective Speed (boosts, paralysis, a revealed Choice Scarf) and flipped
under Trick Room. The opponent's Speed is estimated from base stats and level with the
randbats spread, so an unrevealed Scarf can still beat it.
"""

from poke_env.battle.field import Field

from ._common import effective_speed, safe_priority


def compute(battle):
    me, opp = battle.active_pokemon, battle.opponent_active_pokemon
    if me is None or opp is None or me.fainted or battle.force_switch:
        return None
    my_spe, opp_spe = effective_speed(me), effective_speed(opp)
    trick_room = Field.TRICK_ROOM in (battle.fields or {})
    return {
        "my_speed": int(round(my_spe)),
        "opp_speed": int(round(opp_spe)),
        "trick_room": trick_room,
        "faster": faster_side(my_spe, opp_spe, trick_room),
    }


def faster_side(my_spe, opp_spe, trick_room=False):
    if abs(my_spe - opp_spe) < 1:
        return "tie"
    return "me" if (my_spe > opp_spe) != trick_room else "opp"


def i_move_first(my_move, opp_move, faster):
    """True / False / None (speed tie) for my_move against opp_move. A missing opp_move is
    treated as a priority-0 attack."""
    mine = safe_priority(my_move) if my_move is not None else 0
    theirs = safe_priority(opp_move) if opp_move is not None else 0
    if mine != theirs:
        return mine > theirs
    if faster == "tie":
        return None
    return faster == "me"
