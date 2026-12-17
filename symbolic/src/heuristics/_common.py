"""Shared helpers for the per-turn heuristics.

The damage and speed estimates are the ones the PPO feature extractor already uses
(rl_evaluator) so the prompt and the evaluator see the battle the same way. On top of that,
damage is zeroed when the randbats set data says the defender's ability certainly absorbs the
move (laplace KNOWLEDGE), which the extractor only checks against poke-env's ability list.

One deliberate difference: rl_evaluator._max_hp / knowledge._max_hp divide by poke-env's
max_hp, which for an OPPOSING Pokemon is 100 (it is tracked in percent), so damage dealt to
the opponent comes out ~3x too high there. damage() below divides by the estimated HP stat
for opponents instead. (Left alone in rl_evaluator: the PPO checkpoint was trained on it.)

Approximations: average damage roll, no crits, no items (except Choice Scarf on speed once
revealed), no weather/terrain boosts. Multi-hit moves count their expected hits (3 for
2-5 hit moves, 5 with Skill Link; Triple Axel/Kick as 6x base power for the escalation).
"""

import math

import paths  # noqa: F401  (puts symbolic/ on sys.path for laplace)

from poke_env.data import GenData, to_id_str

from laplace.agent.knowledge import KNOWLEDGE, _ability_absorbs, get_move, safe_priority
from rl_evaluator import _boost_multiplier, _effective_speed, _estimate_stat

GEN = 9
_DATA = GenData.from_gen(GEN)

# Damage rolls run 85-100% of max; the estimator returns the 92.5% midpoint.
_MIN_ROLL = 0.85 / 0.925
_MAX_ROLL = 1.00 / 0.925

__all__ = [
    "KNOWLEDGE", "get_move", "safe_priority", "effective_speed", "damage", "ko_chance",
    "hits_to_ko", "hp_frac", "species_id", "species_name", "move_name", "is_attack",
]


def effective_speed(mon):
    return _effective_speed(mon)


def damage(attacker, move, defender):
    """Average-roll damage as a fraction of the defender's max HP (0 if it can't hurt)."""
    if attacker is None or defender is None or move is None or not is_attack(move):
        return 0.0
    try:
        if _ability_absorbs(attacker, move, defender):
            return 0.0
    except Exception:
        pass
    try:
        return _damage(attacker, move, defender)
    except Exception:
        return 0.0


# Moves whose damage reads a different stat than the usual Atk/SpA vs Def/SpD.
_USES_OWN_DEF = {"bodypress"}
_TARGETS_DEF = {"psyshock", "psystrike", "secretsword"}
_USES_TARGET_ATK = {"foulplay"}


def true_max_hp(mon):
    """Real max HP for our side; estimated HP stat for the opponent (whose max_hp is 100)."""
    if (getattr(mon, "stats", None) or {}).get("hp") and getattr(mon, "max_hp", 0):
        return float(mon.max_hp)
    return float(_estimate_stat(mon, "hp"))


def _stat(mon, key):
    return _estimate_stat(mon, key) * _boost_multiplier((mon.boosts or {}).get(key, 0))


_ESCALATING = {"tripleaxel": 6, "triplekick": 6}


def _expected_hits(attacker, move):
    if move.id in _ESCALATING:
        return _ESCALATING[move.id]
    try:
        lo, hi = move.n_hit
    except Exception:
        return 1
    if hi <= 1:
        return 1
    if lo == hi:
        return hi
    return hi if "skilllink" in str(getattr(attacker, "ability", "") or "").lower().replace(" ", "") else 3


def _damage(attacker, move, defender):
    type_mult = float(defender.damage_multiplier(move))
    if type_mult <= 0:
        return 0.0
    physical = move.category.name == "PHYSICAL"
    if move.id in _USES_OWN_DEF:
        a = _stat(attacker, "def")
    elif move.id in _USES_TARGET_ATK:
        a = _stat(defender, "atk")
    else:
        a = _stat(attacker, "atk" if physical else "spa")
    d = _stat(defender, "def" if (physical or move.id in _TARGETS_DEF) else "spd")
    if d <= 0:
        return 0.0
    lvl = attacker.level or 80
    base = ((2 * lvl / 5 + 2) * move.base_power * a / d) / 50 + 2
    types = [t for t in (attacker.types or ()) if t is not None]
    stab = 1.5 if move.type in types else 1.0
    dmg = base * type_mult * stab * 0.925
    status = getattr(attacker, "status", None)
    if physical and status is not None and status.name == "BRN":
        dmg *= 0.5
    dmg *= _expected_hits(attacker, move)
    hp = true_max_hp(defender)
    return min(1.5, max(0.0, dmg / hp)) if hp > 0 else 0.0


def ko_chance(dmg, target_hp):
    """'guaranteed' if even the lowest roll KOs, 'likely' on an average roll, 'possible' on
    a high roll, else 'no'."""
    if target_hp <= 0 or dmg <= 0:
        return "no"
    if dmg * _MIN_ROLL >= target_hp:
        return "guaranteed"
    if dmg >= target_hp:
        return "likely"
    if dmg * _MAX_ROLL >= target_hp:
        return "possible"
    return "no"


def hits_to_ko(dmg, target_hp):
    if dmg <= 0 or target_hp <= 0:
        return None
    return max(1, math.ceil(round(target_hp / dmg, 6)))


def hp_frac(mon):
    if mon is None or mon.fainted:
        return 0.0
    return round(float(mon.current_hp_fraction or 0.0), 3)


def is_attack(move):
    try:
        return move is not None and (move.base_power or 0) > 0 and move.category.name != "STATUS"
    except Exception:
        return False


def species_id(mon):
    return to_id_str(mon.species) if mon is not None else ""


def species_name(sid):
    entry = _DATA.pokedex.get(to_id_str(sid or "")) or {}
    return entry.get("name") or str(sid)


def move_name(mid):
    entry = _DATA.moves.get(to_id_str(mid or "")) or {}
    return entry.get("name") or str(mid)
