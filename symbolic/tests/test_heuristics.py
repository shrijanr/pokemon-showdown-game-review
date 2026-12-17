#!/usr/bin/env python3

"""Per-turn heuristics (src/heuristics/) on the real example replay."""

import json
from pathlib import Path

import pytest

from conftest import real_packages

ROOT = Path(__file__).resolve().parent.parent
REPLAY, TEAM = ROOT / "examples" / "game1.html", ROOT / "examples" / "game1_p1_team.txt"

pytestmark = pytest.mark.skipif(not (real_packages() and REPLAY.exists() and TEAM.exists()),
                                reason="needs poke-env, poke-engine, laplace and examples/game1")


@pytest.fixture(scope="module")
def by_turn():
    from decisions import iter_decisions
    from heuristics import compute_heuristics
    from replay import load_battle

    r = load_battle(str(REPLAY), str(TEAM))
    out = {}
    for d in iter_decisions(r.battle, r.lines, r.player):
        out.setdefault((d.point.turn, d.point.kind), compute_heuristics(d.battle))
    return out


def test_json_safe_and_complete(by_turn):
    for key, h in by_turn.items():
        json.dumps(h)
        assert set(h) == {"board", "speed", "damage", "switches", "names"}, key
        if key[1] == "turn":
            assert h["damage"] is not None and h["speed"] is not None, key


def test_damage_in_range(by_turn):
    for h in by_turn.values():
        for m in (h["damage"] or {}).get("my_moves", []) + (h["damage"] or {}).get("opp_moves", []):
            assert 0.0 <= m["damage"] <= 1.5


def test_opponent_damage_uses_estimated_hp(by_turn):
    """poke-env gives the opponent max_hp 100 (percent); dividing by that read Exeggutor-Alola's
    Flamethrower as a 1.5x OHKO on full-HP Arceus-Bug. It's ~50%."""
    moves = {m["move"]: m for m in by_turn[(5, "turn")]["damage"]["my_moves"]}
    assert 0.3 < moves["flamethrower"]["damage"] < 0.8
    assert moves["flamethrower"]["ko"] == "no"


def test_forced_switch_has_no_calc(by_turn):
    h = by_turn[(10, "switch")]
    assert h["board"]["forced_switch"] and h["damage"] is None and h["speed"] is None
    assert h["switches"]["options"]


def test_known_situations(by_turn):
    t8 = {m["move"]: m for m in by_turn[(8, "turn")]["damage"]["my_moves"]}
    assert t8["dragonpulse"]["ko"] == "guaranteed"
    t22 = by_turn[(22, "turn")]["damage"]["summary"]
    assert t22["opp_can_ko"] and t22["opp_moves_first"]
    assert by_turn[(13, "turn")]["speed"]["faster"] == "me"
