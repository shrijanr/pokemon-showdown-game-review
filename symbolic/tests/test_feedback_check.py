#!/usr/bin/env python3

"""The fact check on generated sentences (src/feedback_check.py), on the bad outputs seen in
testing: copied example sentences with the wrong Pokemon, boosts, status moves and speed."""

import json
from pathlib import Path

import pytest

from feedback import _foreign_mons, key_points
from feedback_check import check_explanation
from feedback_shots import SHOTS, board, damage_block, foe, mon, mv, record, sw

CACHED = Path(__file__).resolve().parent.parent / "examples" / "turns.jsonl"

N = {"ninetalesalola": "Ninetales-Alola", "palossand": "Palossand", "dewgong": "Dewgong",
     "mewtwo": "Mewtwo", "volcanion": "Volcanion", "auroraveil": "Aurora Veil", "blizzard": "Blizzard",
     "moonblast": "Moonblast", "freezedry": "Freeze-Dry", "tripleaxel": "Triple Axel",
     "psystrike": "Psystrike", "shadowball": "Shadow Ball", "earthpower": "Earth Power",
     "focusblast": "Focus Blast", "sludgebomb": "Sludge Bomb", "steameruption": "Steam Eruption",
     "knockoff": "Knock Off", "surf": "Surf", "encore": "Encore", "flipturn": "Flip Turn"}


def sw2(species, hp, inc, bm, bd, out, moves):
    o = sw(species, hp, inc, bm, bd, out)
    o["moves"] = moves
    return o


# Rebuilt from two reported turns (numbers approximate).
# Ninetales-Alola vs full-HP Palossand, no boosts; played Aurora Veil, engine: switch Dewgong
me, opp = mon("ninetalesalola", 1.0), mon("palossand", 1.0)
PALOSSAND = record(1, "auroraveil", "switch dewgong",
    {"switch dewgong": 0.62, "auroraveil": 0.55, "blizzard": 0.58, "moonblast": 0.5, "freezedry": 0.57},
    board(me, opp, 6, 6), N,
    speed={"my_speed": 270, "opp_speed": 120, "trick_room": False, "faster": "me"},
    dmg=damage_block(me, opp, [mv("auroraveil", "status", 0.0, "no", True),
        mv("blizzard", "special", 0.66, "no", True, 2.0), mv("moonblast", "special", 0.3, "no", True),
        mv("freezedry", "special", 0.5, "no", True, 2.0)],
        [foe("shadowball", 0.55, "no"), foe("earthpower", 0.35, "no")]),
    switches=[sw2("dewgong", 1.0, 0.4, "tripleaxel", 1.1, True, ["tripleaxel", "knockoff", "surf", "encore"])])
# Dewgong vs Volcanion; played Triple Axel, engine: switch Mewtwo
me, opp = mon("dewgong", 0.8), mon("volcanion", 0.9)
VOLCANION = record(5, "tripleaxel", "switch mewtwo",
    {"switch mewtwo": 0.6, "tripleaxel": 0.45, "surf": 0.43, "knockoff": 0.44, "encore": 0.4},
    board(me, opp, 5, 5), N,
    speed={"my_speed": 190, "opp_speed": 220, "trick_room": False, "faster": "opp"},
    dmg=damage_block(me, opp, [mv("tripleaxel", "physical", 0.2, "no", False, 0.25),
        mv("surf", "special", 0.25, "no", False, 0.5), mv("knockoff", "physical", 0.3, "no", False),
        mv("encore", "status", 0.0, "no", False)],
        [foe("focusblast", 0.65, "no", prob=0.6), foe("steameruption", 0.3, "no", revealed=True),
         foe("sludgebomb", 0.4, "no")]),
    switches=[sw2("mewtwo", 1.0, 0.48, "psystrike", 0.95, True, ["psystrike", "earthpower", "shadowball", "flipturn"])])


def _check(rec, text):
    return check_explanation(text, rec, _foreign_mons(rec))


@pytest.mark.parametrize("rec, text, reason", [
    (PALOSSAND, "It takes about the same damage from the +2 Palossand as Ninetales-Alola, outspeeds, "
                "and its Triple Axel threatens a KO, while Ninetales-Alola's Blizzard only does about 66%.",
     "Palossand doesn't have +2"),
    (PALOSSAND, "Blizzard is super effective and a status move that does no damage, but it's a status "
                "move and doesn't KO Palossand.", "Blizzard is not a status move"),
    (PALOSSAND, "Aurora Veil does about 66% damage, more than Blizzard's about 66%.",
     "Aurora Veil is a status move and does no damage"),
    (PALOSSAND, "Blizzard is a guaranteed KO on the 100% Palossand.", "Blizzard doesn't KO by the calc"),
    (VOLCANION, "It takes about the same damage from Focus Blast as Triple Axel, outspeeds, and its "
                "Psystrike threatens a KO, while Mewtwo's Psystrike only does about 30%.", "30%"),
    (VOLCANION, "Dewgong is faster, and its Blizzard is a guaranteed KO, even moving first.",
     "Dewgong is not faster than Volcanion"),
    (VOLCANION, "Mewtwo's Surf does about 25%.", "Surf is not one of Mewtwo's moves"),
    (VOLCANION, "Corviknight takes about 18% from Volcanion.", "isn't in this battle"),
])
def test_bad_sentences_dropped(rec, text, reason):
    kept, dropped = _check(rec, text)
    assert kept == "" and any(reason in r for _, rs in dropped for r in rs), dropped


@pytest.mark.parametrize("rec, text", [
    (PALOSSAND, "Using Aurora Veil while Palossand can KO you is risky."),
    (PALOSSAND, "Dewgong outspeeds Palossand and its Triple Axel threatens a KO. "
                "Aurora Veil is a status move and does no damage."),
    (VOLCANION, "Volcanion is faster than Dewgong, and Dewgong's Triple Axel only does about 20%. "
                "Mewtwo takes about 48% and hits back hard with Psystrike."),
])
def test_true_sentences_kept(rec, text):
    kept, dropped = _check(rec, text)
    assert kept == text and not dropped


def test_example_answers_pass():
    for rec, answer in SHOTS:
        assert not _check(rec, answer)[1]


@pytest.mark.skipif(not CACHED.exists(), reason="needs examples/turns.jsonl")
def test_key_points_always_pass():
    """They are the fallback text, so they must never be dropped themselves."""
    with open(CACHED, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    for rec in records + [r for r, _ in SHOTS] + [PALOSSAND, VOLCANION]:
        assert not _check(rec, " ".join(key_points(rec)))[1], rec["turn"]
