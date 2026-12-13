#!/usr/bin/env python3

from types import SimpleNamespace

from replay import _hp_pct, guess_player, unmask_own_illusion, load_battle

import pytest
import os

def sheet(nickname, species, ability, moves, level=84):
    return SimpleNamespace(nickname=nickname, species=species, ability=ability,
                           moves=moves, level=level)


TEAM = [
    sheet("Zoroark", "Zoroark", "Illusion", ["Night Daze", "Flamethrower", "Sludge Bomb"]),
    sheet("Azelf", "Azelf", "Levitate", ["Psychic", "Fire Blast", "Nasty Plot"]),
]


def test_replay_links(monkeypatch):
    import io
    import json
    import replay

    base = "https://replay.pokemonshowdown.com/gen9randombattle-2212345678"
    log = "|player|p1|alice|1\n|player|p2|bob|2\n|turn|1\nnot a protocol line\n"
    fetched = []

    def fake_urlopen(url, *args, **kwargs):
        url = getattr(url, "full_url", url)            
        fetched.append(url.split("#")[0])              
        body = log if fetched[-1].endswith(".log") else json.dumps({"log": log})
        return io.BytesIO(body.encode("utf-8"))

    monkeypatch.setattr(replay.urllib.request, "urlopen", fake_urlopen)

    cases = {
        base: base + ".json",
        base + "/": base + ".json",
        base + "?p2": base + ".json",
        base + "#turn-5": base + ".json",
        base + ".json": base + ".json",
        base + ".log": base + ".log",
        base + "-a1b2c3pw": base + "-a1b2c3pw.json",   # private upload keeps its password
    }
    for link, want in cases.items():
        fetched.clear()
        lines = replay.load_log(link)
        assert fetched == [want], link
        assert lines == ["|player|p1|alice|1", "|player|p2|bob|2", "|turn|1"], link   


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


@pytest.mark.skipif(not os.environ.get("REPLAY_URL"), reason="set REPLAY_URL to test a real link")
def test_real_replay_link():
    import replay
    lines = replay.load_log(os.environ["REPLAY_URL"])
    assert any(line.startswith("|player|p1|") for line in lines)
    assert any(line.startswith("|player|p2|") for line in lines)
    assert any(line.startswith("|turn|") for line in lines)
    assert any(line.startswith(("|win|", "|tie")) for line in lines), "replay has no ending"