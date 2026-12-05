#!/usr/bin/env python3

"""End-to-end checks on a real replay. Need the real packages and examples/game1.*."""

from pathlib import Path

import pytest

from conftest import real_packages

ROOT = Path(__file__).resolve().parent.parent
REPLAY, TEAM = ROOT / "examples" / "game1.html", ROOT / "examples" / "game1_p1_team.txt"

pytestmark = pytest.mark.skipif(not (real_packages() and REPLAY.exists() and TEAM.exists()),
                                reason="needs poke-env, poke-engine, laplace and examples/game1")


def test_played_moves_are_legal():
    from decisions import iter_decisions
    from replay import load_battle

    r = load_battle(str(REPLAY), str(TEAM))
    seen = 0
    for d in iter_decisions(r.battle, r.lines, r.player, kinds=("turn",)):
        a = d.point.action
        if a.known and a.type == "move":
            assert a.target in {m.id for m in d.battle.available_moves}, (d.point.turn, a)
            seen += 1
    assert seen > 0


def test_grade_one_decision():
    from decisions import iter_decisions
    from grade import grade_decision
    from replay import load_battle

    r = load_battle(str(REPLAY), str(TEAM))
    d = next(d for d in iter_decisions(r.battle, r.lines, r.player, kinds=("turn",))
             if d.point.action.known)
    rec = grade_decision(d, samples=1, ms=20)
    assert rec["engine"]["pick"] in rec["engine"]["scores"]
    assert rec["played"] in rec["engine"]["scores"]
