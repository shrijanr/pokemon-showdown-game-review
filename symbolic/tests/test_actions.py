#!/usr/bin/env python3

from actions import Action, plan_decisions, read_action


def turn(n, *body):
    return [f"|turn|{n}", *body]


def points_of(lines, kind=None):
    return [p for p in plan_decisions(lines, "p1") if kind is None or p.kind == kind]


def test_engine_choice():
    assert Action("move", "flamethrower").engine_choice() == "flamethrower"
    assert Action("move", "flamethrower", tera=True).engine_choice() == "flamethrower-tera"
    assert Action("switch", "magnezone").engine_choice() == "switch magnezone"
    assert Action("revive", "magnezone").engine_choice() is None
    assert Action("move", "struggle", reason="Struggle").engine_choice() is None


def test_plain_turn():
    lines = turn(1,
                 "|move|p2a: Azelf|Psychic|p1a: Garchomp",
                 "|-damage|p1a: Garchomp|60/100",
                 "|move|p1a: Garchomp|Earthquake|p2a: Azelf",
                 "|upkeep") + ["|turn|2"]
    (first, second) = points_of(lines)
    assert (first.kind, first.turn, first.line_index) == ("turn", 1, 1)
    assert first.action == Action("move", "earthquake")
    assert first.opponent_action == Action("move", "psychic")
    assert second.turn == 2 and not second.action.known


def test_tera_and_switch():
    lines = turn(1, "|-terastallize|p1a: Garchomp|Steel",
                 "|move|p1a: Garchomp|Iron Head|p2a: Azelf", "|upkeep")
    assert points_of(lines)[0].action.engine_choice() == "ironhead-tera"

    lines = turn(1, "|switch|p1a: Rotom|Rotom-Wash, L84|100/100", "|upkeep")
    (p,) = points_of(lines)
    assert p.action.engine_choice() == "switch rotomwash"


def test_unrecoverable_turns():
    cant = turn(1, "|cant|p1a: Garchomp|par", "|upkeep")
    assert "par" in points_of(cant)[0].action.reason

    locked = turn(1, "|move|p1a: Garchomp|Outrage|p2a: Azelf|[from]lockedmove", "|upkeep")
    p = points_of(locked)[0]
    assert not p.action.known and p.locked == "outrage"

    recharge = turn(1, "|cant|p1a: Regigigas|recharge", "|upkeep")
    assert points_of(recharge)[0].locked == "recharge"

    struggle = turn(1, "|move|p1a: Garchomp|Struggle|p2a: Azelf", "|upkeep")
    assert points_of(struggle)[0].action.engine_choice() is None


def test_called_moves_are_skipped():
    lines = turn(1,
                 "|move|p2a: Oricorio|Quiver Dance|p2a: Oricorio",
                 "|move|p1a: Lilligant|Quiver Dance|p1a: Lilligant|[from]ability: Dancer",
                 "|move|p1a: Lilligant|Petal Dance|p2a: Oricorio",
                 "|upkeep")
    assert points_of(lines)[0].action.target == "petaldance"


def test_faint_replacement_is_taken_at_upkeep():
    lines = turn(1,
                 "|move|p2a: Azelf|Psychic|p1a: Garchomp",
                 "|-damage|p1a: Garchomp|0 fnt",
                 "|faint|p1a: Garchomp",
                 "|upkeep",
                 "|switch|p2a: Weavile|Weavile, L84|100/100",
                 "|switch|p1a: Rotom|Rotom-Wash, L84|100/100")
    (t, s) = points_of(lines)
    assert t.kind == "turn" and "fainted" in t.action.reason
    assert s.kind == "switch" and s.line_index == 5    # just after |upkeep|
    assert s.action.target == "rotomwash"


def test_pivot_switch_is_taken_at_the_switch_line():
    lines = turn(1,
                 "|move|p1a: Scizor|U-turn|p2a: Azelf",
                 "|switch|p1a: Rotom|Rotom-Wash, L84|100/100",
                 "|upkeep")
    (t, s) = points_of(lines)
    assert t.action.target == "uturn"
    assert (s.kind, s.line_index) == ("switch", 2)


def test_eject_button_switch_is_forced():
    lines = turn(1,
                 "|move|p2a: Azelf|Psychic|p1a: Garchomp",
                 "|-enditem|p1a: Garchomp|Eject Button",
                 "|switch|p1a: Rotom|Rotom-Wash, L84|100/100",
                 "|upkeep")
    t, s = points_of(lines)
    assert not t.action.known and "forced out" in t.action.reason
    assert s.kind == "switch" and s.action.target == "rotomwash"


def test_revival_blessing():
    lines = turn(3,
                 "|move|p1a: Pawmot|Revival Blessing|p1a: Pawmot",
                 "|-heal|p1: Garchomp|50/100|[from] move: Revival Blessing",
                 "|upkeep")
    t, r = points_of(lines)
    assert t.action.target == "revivalblessing"
    assert (r.kind, r.line_index, r.action.target) == ("revive", 2, "Garchomp")


def test_read_action_reports_switch_index():
    lines = turn(1, "|switch|p1a: Rotom|Rotom-Wash, L84|100/100", "|upkeep")
    action, idx, locked = read_action(lines, 1, len(lines), "p1")
    assert (action.type, idx, locked) == ("switch", 1, None)
