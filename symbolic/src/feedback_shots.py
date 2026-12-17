"""The five worked examples for the 5-shot feedback prompt (feedback.py).

Each shot is a record in the same shape turns.py writes (played / preferred / action_scores /
heuristics), so it goes through the same render_facts() as the real turn and the format the
model copies can't drift from the format it is then given. The answers are hand-written in the
style of data/sample-review.json: the code-written opening_statement() (the same sentence the
real answer is started with), then one or two sentences built only from the fact sheet's key
points. Each continuation has its own sentence shape and names every Pokemon it talks about
(never "it" across two Pokemon), because a 0.5B model copies an example's sentence and
swaps names in: a reusable template such as "takes about the same damage from X as Y,
outspeeds, and its Z threatens a KO" got copied onto turns where none of it was true.

They cover one of each verdict and each kind of comparison, with Pokemon that aren't in
examples/game1 so the example game doesn't leak into its own prompt:
  1. best         move = move      Garchomp's Earthquake KOs Heatran first
  2. mistake      move vs move     Calm Mind instead of a Moonblast KO
  3. blunder      move vs switch   stayed in to a faster Stone Edge KO
  4. inaccuracy   switch vs move   switched out of a KO when not threatened
  5. good         switch vs switch forced switch, close second-best choice

Right now, numbers are estimates for gen 9 Random Battles, not exact calcs.
"""

from feedback import opening_statement

KO_YES = ("guaranteed", "likely")


def mon(species, hp, status=None, boosts=None):
    return {"species": species, "hp": hp, "status": status, "boosts": boosts or {},
            "terastallized": False}


def board(me, opp, my_left, opp_left, forced=False, my_side=(), opp_side=()):
    return {"my_remaining": my_left, "opp_remaining": opp_left, "my_team_hp": None,
            "my_active": me, "opp_active": opp, "my_side": list(my_side),
            "opp_side": list(opp_side), "weather": [], "fields": [], "can_tera": True,
            "forced_switch": forced, "trapped": False}


def mv(move, category, damage, ko, first, effectiveness=1.0, priority=0):
    out = {"move": move, "category": category, "priority": priority, "damage": damage,
           "ko": ko, "moves_first": first}
    if category != "status":
        out["effectiveness"] = effectiveness
    return out


def foe(move, damage, ko, revealed=False, prob=1.0, priority=0):
    return {"move": move, "revealed": revealed, "prob": prob, "priority": priority,
            "damage": damage, "ko": ko}


def sw(species, hp, incoming, best_move, best_damage, outspeeds, hazard=0.0):
    return {"species": species, "hp": hp, "hazard_damage": hazard, "worst_incoming": incoming,
            "best_move": best_move, "best_damage": best_damage, "outspeeds": outspeeds}


def damage_block(me, opp, my_moves, opp_moves):
    """Same summary heuristics/damage.py computes."""
    likely = [m for m in opp_moves if m["revealed"] or m["prob"] >= 0.5] or opp_moves
    threat = max(likely, key=lambda m: m["damage"], default=None)
    best = max(my_moves, key=lambda m: m["damage"])
    return {
        "my_hp": me["hp"], "opp_hp": opp["hp"], "my_moves": my_moves, "opp_moves": opp_moves,
        "summary": {
            "best_move": best["move"], "best_damage": best["damage"], "hits_to_ko_opp": None,
            "i_can_ko": any(m["ko"] in KO_YES for m in my_moves),
            "i_ko_first": [m["move"] for m in my_moves if m["ko"] in KO_YES and m["moves_first"]],
            "opp_threat": threat["move"] if threat else None,
            "opp_threat_damage": threat["damage"] if threat else 0.0,
            "opp_can_ko": bool(threat and threat["ko"] in KO_YES),
            "opp_moves_first": not best["moves_first"],
            "hits_to_ko_me": None,
        },
    }


def record(turn, played, preferred, scores, brd, names, speed=None, dmg=None, switches=None):
    safest = strongest = None
    if switches:
        safest = min(switches, key=lambda o: (o["worst_incoming"] + o["hazard_damage"]) / o["hp"])["species"]
        strongest = max(switches, key=lambda o: o["best_damage"])["species"]
    return {
        "turn": turn, "played": played, "preferred": preferred,
        "state_win_prob": max(scores.values()), "action_scores": scores,
        "heuristics": {
            "board": brd, "speed": speed, "damage": dmg,
            "switches": {"options": switches, "safest": safest, "strongest": strongest} if switches else None,
            "names": names,
        },
    }


# --- 1. best: Earthquake KOs before Heatran moves ---------------------------------------------
_me, _opp = mon("garchomp", 0.8), mon("heatran", 0.6)
SHOT_BEST = record(
    14, "earthquake", "earthquake",
    {"earthquake": 0.88, "dragonclaw": 0.71, "stoneedge": 0.69, "swordsdance": 0.64,
     "switch corviknight": 0.62},
    board(_me, _opp, 4, 3),
    {"garchomp": "Garchomp", "heatran": "Heatran", "corviknight": "Corviknight",
     "earthquake": "Earthquake", "dragonclaw": "Dragon Claw", "stoneedge": "Stone Edge",
     "swordsdance": "Swords Dance", "magmastorm": "Magma Storm", "earthpower": "Earth Power",
     "bravebird": "Brave Bird"},
    speed={"my_speed": 289, "opp_speed": 215, "trick_room": False, "faster": "me"},
    dmg=damage_block(_me, _opp, [
        mv("earthquake", "physical", 1.5, "guaranteed", True, 4.0),
        mv("dragonclaw", "physical", 0.21, "no", True, 0.5),
        mv("stoneedge", "physical", 0.38, "no", True),
        mv("swordsdance", "status", 0.0, "no", True),
    ], [
        foe("earthpower", 0.55, "no"),
        foe("magmastorm", 0.31, "no", revealed=True),
    ]),
    switches=[sw("corviknight", 1.0, 0.45, "bravebird", 0.22, False)],
)
ANSWER_BEST = opening_statement(SHOT_BEST) + (
    " Garchomp outspeeds Heatran, so the super effective Earthquake lands first as a "
    "guaranteed KO and Heatran never gets a turn."
)

# --- 2. mistake: Calm Mind instead of the Moonblast KO -----------------------------------------
_me, _opp = mon("ironvaliant", 1.0), mon("dragonite", 0.35)
SHOT_MISSED_KO = record(
    9, "calmmind", "moonblast",
    {"moonblast": 0.83, "calmmind": 0.72, "closecombat": 0.61, "knockoff": 0.63,
     "switch kingambit": 0.58},
    board(_me, _opp, 5, 4),
    {"ironvaliant": "Iron Valiant", "dragonite": "Dragonite", "kingambit": "Kingambit",
     "moonblast": "Moonblast", "calmmind": "Calm Mind", "closecombat": "Close Combat",
     "knockoff": "Knock Off", "extremespeed": "Extreme Speed", "earthquake": "Earthquake",
     "ironhead": "Iron Head"},
    speed={"my_speed": 314, "opp_speed": 236, "trick_room": False, "faster": "me"},
    dmg=damage_block(_me, _opp, [
        mv("moonblast", "special", 1.5, "guaranteed", False, 2.0),
        mv("calmmind", "status", 0.0, "no", False),
        mv("closecombat", "physical", 0.22, "no", False, 0.5),
        mv("knockoff", "physical", 0.31, "no", False),
    ], [
        foe("extremespeed", 0.4, "no", revealed=True, priority=2),
        foe("earthquake", 0.27, "no", prob=0.5),
    ]),
    switches=[sw("kingambit", 0.9, 0.2, "ironhead", 0.3, False)],
)
ANSWER_MISSED_KO = opening_statement(SHOT_MISSED_KO) + (
    " Dragonite was down to 35%, and Iron Valiant's Moonblast KOs it outright even after "
    "Iron Valiant takes about 40% from Extreme Speed. Calm Mind does no damage, so Dragonite "
    "stays in to attack again."
)

# --- 3. blunder: stayed in to a faster Stone Edge -----------------------------------------------
_me, _opp = mon("volcarona", 0.7), mon("garchomp", 1.0)
SHOT_STAY_IN = record(
    6, "fierydance", "switch corviknight",
    {"switch corviknight": 0.61, "fierydance": 0.38, "bugbuzz": 0.33, "gigadrain": 0.34,
     "quiverdance": 0.31, "switch toxapex": 0.52},
    board(_me, _opp, 6, 6, opp_side=["stealth rock"]),
    {"volcarona": "Volcarona", "garchomp": "Garchomp", "corviknight": "Corviknight",
     "toxapex": "Toxapex", "fierydance": "Fiery Dance", "bugbuzz": "Bug Buzz",
     "gigadrain": "Giga Drain", "quiverdance": "Quiver Dance", "stoneedge": "Stone Edge",
     "earthquake": "Earthquake", "bravebird": "Brave Bird", "surf": "Surf"},
    speed={"my_speed": 280, "opp_speed": 296, "trick_room": False, "faster": "opp"},
    dmg=damage_block(_me, _opp, [
        mv("fierydance", "special", 0.45, "no", False),
        mv("bugbuzz", "special", 0.25, "no", False),
        mv("gigadrain", "special", 0.2, "no", False),
        mv("quiverdance", "status", 0.0, "no", False),
    ], [
        foe("stoneedge", 1.5, "guaranteed", revealed=True),
        foe("earthquake", 0.6, "no"),
    ]),
    switches=[sw("corviknight", 1.0, 0.18, "bravebird", 0.3, False),
              sw("toxapex", 0.6, 0.55, "surf", 0.15, False)],
)
ANSWER_STAY_IN = opening_statement(SHOT_STAY_IN) + (
    " Garchomp is faster than Volcarona and its Stone Edge KOs first, while Volcarona's "
    "Fiery Dance would only have done about 45% to Garchomp. Corviknight takes only about "
    "18% from Garchomp, which makes it the safe pivot."
)

# --- 4. inaccuracy: switched out of a KO when not threatened ------------------------------------
_me, _opp = mon("greattusk", 0.85), mon("ironmoth", 0.55)
SHOT_NEEDLESS_SWITCH = record(
    17, "switch corviknight", "headlongrush",
    {"headlongrush": 0.79, "switch corviknight": 0.73, "closecombat": 0.6, "icespinner": 0.55,
     "rapidspin": 0.57},
    board(_me, _opp, 4, 3),
    {"greattusk": "Great Tusk", "ironmoth": "Iron Moth", "corviknight": "Corviknight",
     "headlongrush": "Headlong Rush", "closecombat": "Close Combat", "icespinner": "Ice Spinner",
     "rapidspin": "Rapid Spin", "fierydance": "Fiery Dance", "sludgewave": "Sludge Wave",
     "dazzlinggleam": "Dazzling Gleam", "bravebird": "Brave Bird"},
    speed={"my_speed": 251, "opp_speed": 300, "trick_room": False, "faster": "opp"},
    dmg=damage_block(_me, _opp, [
        mv("headlongrush", "physical", 1.5, "guaranteed", False, 2.0),
        mv("closecombat", "physical", 0.25, "no", False, 0.5),
        mv("icespinner", "physical", 0.15, "no", False, 0.5),
        mv("rapidspin", "physical", 0.05, "no", False),
    ], [
        foe("dazzlinggleam", 0.5, "no", prob=0.5),
        foe("fierydance", 0.35, "no"),
        foe("sludgewave", 0.3, "no", revealed=True),
    ]),
    switches=[sw("corviknight", 1.0, 0.62, "bravebird", 0.25, False)],
)
ANSWER_NEEDLESS_SWITCH = opening_statement(SHOT_NEEDLESS_SWITCH) + (
    " Iron Moth's strongest likely hit only does about 50% to Great Tusk, so there was no "
    "need to leave, and Great Tusk's Headlong Rush KOs Iron Moth even moving second. "
    "Corviknight took about 62% coming in instead."
)

# --- 5. good: forced switch, close second best ---------------------------------------------------
_me, _opp = mon("toxapex", 0.0, status="fnt"), mon("kingambit", 0.7, boosts={"atk": 2})
SHOT_FORCED = record(
    21, "switch corviknight", "switch greattusk",
    {"switch greattusk": 0.66, "switch corviknight": 0.64, "switch ironvaliant": 0.41},
    board(_me, _opp, 3, 3, forced=True, my_side=["stealth rock"]),
    {"toxapex": "Toxapex", "kingambit": "Kingambit", "corviknight": "Corviknight",
     "greattusk": "Great Tusk", "ironvaliant": "Iron Valiant", "bravebird": "Brave Bird",
     "closecombat": "Close Combat", "moonblast": "Moonblast"},
    switches=[sw("corviknight", 0.8, 0.38, "bravebird", 0.2, False, hazard=0.125),
              sw("greattusk", 1.0, 0.36, "closecombat", 1.5, True, hazard=0.031),
              sw("ironvaliant", 1.0, 1.2, "moonblast", 0.1, True, hazard=0.125)],
)
ANSWER_FORCED = opening_statement(SHOT_FORCED) + (
    " Both take a similar hit from Kingambit, but Great Tusk's Close Combat can KO Kingambit "
    "and Corviknight's Brave Bird only does about 20%."
)

SHOTS = [
    (SHOT_BEST, ANSWER_BEST),
    (SHOT_MISSED_KO, ANSWER_MISSED_KO),
    (SHOT_STAY_IN, ANSWER_STAY_IN),
    (SHOT_NEEDLESS_SWITCH, ANSWER_NEEDLESS_SWITCH),
    (SHOT_FORCED, ANSWER_FORCED),
]
