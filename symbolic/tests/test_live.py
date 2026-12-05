#!/usr/bin/env python3

from types import SimpleNamespace

import live
from live import Tracker, legal_moves, real_hp


def shown(cur, max_hp=100, fainted=False):
    return SimpleNamespace(_current_hp=cur, _max_hp=max_hp, fainted=fainted)


def test_real_hp():
    assert real_hp(shown(0, 0), 300) == 300          # never been out
    assert real_hp(shown(100), 300) == 300
    assert real_hp(shown(99), 300) == 297
    assert real_hp(shown(50), 300) == 148             # middle of the 49.x-50% band
    assert real_hp(shown(1), 300) == 2
    assert real_hp(shown(0, fainted=True), 300) == 0
    assert real_hp(shown(150, 300), 300) == 150       # already absolute


def tracker_at(turn, after_upkeep=False):
    t = Tracker(SimpleNamespace(turn=turn), "p1")
    t.after_upkeep = after_upkeep
    return t


def test_wish_heals_on_the_turn_after():
    t = tracker_at(5)
    t.wish["p1"] = (5, 150)
    assert t.pending() == {}
    t.after_upkeep = True                            # end of turn 5 has passed
    assert t.pending() == {"p1_wish": (5, 150)}
    t.battle.turn, t.after_upkeep = 6, False
    assert t.pending() == {"p1_wish": (6, 150)}
    t.after_upkeep = True
    assert t.pending() == {}


def test_future_sight_countdown():
    t = tracker_at(3)
    t.future_sight["p2"] = 3
    assert t.pending() == {"p2_fs": 4}               # 2 turns left (engine caps at 2)
    t.battle.turn = 4
    assert t.pending() == {"p2_fs": 5}
    t.battle.turn = 5
    assert t.pending() == {"p2_fs": 5}               # hits this turn
    t.battle.turn = 6
    assert t.pending() == {}


def test_observe_tracks_opponent_moves_and_disable():
    t = tracker_at(1)
    t.observe("|move|p2a: Mew|Psychic|p1a: Azelf")
    t.observe("|move|p2a: Mew|Calm Mind|p2a: Mew")
    assert t.build_kwargs()["opp_used_since_switch"] == ["psychic", "calmmind"]
    t.observe("|switch|p2a: Weavile|Weavile, L84|100/100")
    assert t.used["p2"] == []

    t.observe("|-start|p1a: Azelf|Disable|Psychic")
    assert t.disabled == "psychic"
    t.observe("|-end|p1a: Azelf|move: Disable")
    assert t.disabled is None


def move(mid, pp=10, category="SPECIAL", flags=()):
    return SimpleNamespace(id=mid, current_pp=pp, category=SimpleNamespace(name=category), flags=flags)


def active(moves, item="", last=None, effects=None):
    return SimpleNamespace(moves={m.id: m for m in moves}, item=item, ability="",
                           last_move=last, effects=effects or {}, transformed=False)


def test_legal_moves():
    moves = [move("psychic"), move("fireblast", pp=0), move("nastyplot", category="STATUS")]
    tracker = SimpleNamespace(player="p1", used={"p1": []}, disabled=None)

    battle = SimpleNamespace(active_pokemon=active(moves))
    assert [m.id for m in legal_moves(battle, tracker)] == ["psychic", "nastyplot"]

    battle = SimpleNamespace(active_pokemon=active(moves, item="Assault Vest"))
    assert [m.id for m in legal_moves(battle, tracker)] == ["psychic"]

    tracker.used["p1"] = ["nastyplot"]
    battle = SimpleNamespace(active_pokemon=active(moves, item="Choice Specs"))
    assert [m.id for m in legal_moves(battle, tracker)] == ["nastyplot"]

    tracker.used["p1"], tracker.disabled = [], "psychic"
    battle = SimpleNamespace(active_pokemon=active(moves, effects={live.Effect.TAUNT: 0}))
    legal = legal_moves(battle, tracker)
    assert len(legal) == 1 and legal[0] not in moves          # nothing left but Struggle
