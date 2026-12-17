"""Heuristic: how each available switch-in lines up against the opposing active.

Per option: HP, entry hazard damage it takes coming in, the worst probability-weighted hit
the opponent's likely moves do to it (probability x damage, as KNOWLEDGE.predicted_incoming
does but with the boost-aware estimator), its best known attack
back, and whether it outspeeds. Also names the safest and the hardest-hitting switch-in.
"""

from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle.side_condition import SideCondition

from . import speed as speed_h
from ._common import KNOWLEDGE, damage, effective_speed, get_move, hp_frac, is_attack, species_id

_SPIKES = {1: 1 / 8, 2: 1 / 6, 3: 1 / 4}


def compute(battle):
    opp = battle.opponent_active_pokemon
    if opp is None or not battle.available_switches:
        return None
    opp_spe = effective_speed(opp)
    trick_room = False
    try:
        from poke_env.battle.field import Field
        trick_room = Field.TRICK_ROOM in (battle.fields or {})
    except Exception:
        pass

    options = []
    for mon in battle.available_switches:
        best_move, best_dmg = None, 0.0
        for mv in (mon.moves or {}).values():
            d = damage(mon, mv, opp)
            if d > best_dmg:
                best_move, best_dmg = mv.id, d
        options.append({
            "species": species_id(mon),
            "hp": hp_frac(mon),
            "hazard_damage": round(entry_hazard_damage(battle, mon), 3),
            "worst_incoming": round(worst_incoming(opp, mon), 3),
            "best_move": best_move,
            "best_damage": round(best_dmg, 3),
            "outspeeds": speed_h.faster_side(effective_speed(mon), opp_spe, trick_room) == "me",
            "moves": sorted(mon.moves),          
        })

    # damage taken on the way in as a share of what it has left
    def cost(o):
        return (o["worst_incoming"] + o["hazard_damage"]) / max(o["hp"], 0.05)

    return {
        "options": options,
        "safest": min(options, key=cost)["species"],
        "strongest": max(options, key=lambda o: o["best_damage"])["species"],
    }


def worst_incoming(opp, mon):
    worst = 0.0
    for mid, p in KNOWLEDGE.move_probs(opp).items():
        mv = get_move(mid)
        if is_attack(mv):
            worst = max(worst, min(p, 1.0) * damage(opp, mv, mon))
    return worst


def entry_hazard_damage(battle, mon):
    sc = battle.side_conditions or {}
    total = 0.0
    if SideCondition.STEALTH_ROCK in sc:
        try:
            total += mon.damage_multiplier(PokemonType.ROCK) / 8
        except Exception:
            total += 1 / 8
    layers = sc.get(SideCondition.SPIKES, 0)
    grounded = PokemonType.FLYING not in (mon.types or ()) and (mon.ability or "") != "levitate"
    if layers and grounded:
        total += _SPIKES.get(min(int(layers), 3), 0.0)
    return total
