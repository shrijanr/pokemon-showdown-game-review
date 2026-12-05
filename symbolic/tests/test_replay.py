#!/usr/bin/env python3

from types import SimpleNamespace

from replay import _hp_pct, guess_player, unmask_own_illusion


def sheet(nickname, species, ability, moves, level=84):
    return SimpleNamespace(nickname=nickname, species=species, ability=ability,
                           moves=moves, level=level)


TEAM = [
    sheet("Zoroark", "Zoroark", "Illusion", ["Night Daze", "Flamethrower", "Sludge Bomb"]),
    sheet("Azelf", "Azelf", "Levitate", ["Psychic", "Fire Blast", "Nasty Plot"]),
]


def test_hp_pct():
    assert _hp_pct("33/100 par") == 33
    assert _hp_pct("0 fnt") == 0
    assert _hp_pct("Azelf, L84") is None


def test_guess_player():
    lines = ["|switch|p1a: Azelf|Azelf, L84|100/100", "|switch|p2a: Mew|Mew, L80|100/100"]
    assert guess_player(lines, TEAM) == "p1"


def test_no_zoroark_leaves_log_alone():
    lines = ["|switch|p1a: Azelf|Azelf, L84|100/100"]
    assert unmask_own_illusion(lines, "p1", TEAM[1:]) is lines


def test_illusion_broken_by_replace():
    lines = [
        "|switch|p1a: Azelf|Azelf, L84|100/100",
        "|move|p2a: Mew|Psychic|p1a: Azelf",
        "|replace|p1a: Zoroark|Zoroark, L84",
        "|-end|p1a: Zoroark|Illusion",
    ]
    out = unmask_own_illusion(lines, "p1", TEAM)
    assert out[0] == "|switch|p1a: Zoroark|Zoroark, L84|100/100"
    assert out[1] == "|move|p2a: Mew|Psychic|p1a: Zoroark"
    assert out[2].startswith("|-message|")
    assert out[3] == lines[3]


def test_illusion_told_by_move():
    lines = ["|switch|p1a: Azelf|Azelf, L84|100/100",
             "|move|p1a: Azelf|Sludge Bomb|p2a: Mew"]
    out = unmask_own_illusion(lines, "p1", TEAM)
    assert out[1] == "|move|p1a: Zoroark|Sludge Bomb|p2a: Mew"


def test_illusion_told_by_hp():
    lines = [
        "|switch|p1a: Zoroark|Zoroark, L84|100/100",
        "|-damage|p1a: Zoroark|40/100",
        "|switch|p1a: Azelf|Azelf, L84|100/100",     # the real Azelf
        "|switch|p1a: Azelf|Azelf, L84|40/100",      # Zoroark's HP, not Azelf's
    ]
    out = unmask_own_illusion(lines, "p1", TEAM)
    assert out[2] == lines[2]
    assert out[3] == "|switch|p1a: Zoroark|Zoroark, L84|40/100"
