#!/usr/bin/env python3

"""Load a Showdown replay and a team sheet into an empty poke-env Battle for one player.

    r = load_battle("examples/game1.html", "examples/game1_p1_team.txt")
    r.player    # 'p1' or 'p2', whose sheet it is
    r.battle    # our team pre-loaded from the sheet, no log lines fed yet
    r.lines     # protocol lines, fed one at a time with feed_line(r.battle, line)
"""

import html
import json
import logging
import re
import urllib.request
from collections import namedtuple

from poke_env.battle import Battle, Pokemon
from poke_env.data import to_id_str
from poke_env.teambuilder import Teambuilder

from actions import species_id

GEN = 9
log = logging.getLogger(__name__)

LoadedReplay = namedtuple("LoadedReplay", "battle lines player team")

_LOG_RE = re.compile(r'<script[^>]*class="battle-log-data"[^>]*>(.*?)</script>', re.S)


def load_log(source):
    """Protocol lines from a saved replay page (.html), the replay server's .json, a raw
    log, or a replay URL."""
    if source.startswith("http"):
        url = source.split("?")[0].split("#")[0].rstrip("/")
        if "replay.pokemonshowdown.com" in url and not url.endswith((".json", ".log")):
            url += ".json"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (replay-review)"})
        with urllib.request.urlopen(req) as r:
            text = r.read().decode("utf-8")
        name = url
    else:
        with open(source, encoding="utf-8") as f:
            text = f.read()
        name = source

    if name.endswith(".json") or text.lstrip().startswith("{"):
        text = json.loads(text)["log"]
    elif "<script" in text:
        m = _LOG_RE.search(text)
        if not m:
            raise ValueError("HTML has no <script class='battle-log-data'> block")
        text = html.unescape(m.group(1))
    return [line for line in text.splitlines() if line.startswith("|")]


def load_team(path):
    """Team sheet in Showdown export format -> [TeambuilderPokemon]."""
    with open(path, encoding="utf-8") as f:
        text = "\n".join(line.rstrip() for line in f.read().splitlines())
    # poke-env reads "(M)" as part of the name when there's no item; gender doesn't matter
    text = re.sub(r" \((?:M|F)\)(?=\s*(?:@|$))", "", text, flags=re.M)
    team = Teambuilder.parse_showdown_team(text)
    for tb in team:
        tb.level = tb.level or 100      # the export leaves out "Level: 100"
    return team


def guess_player(lines, team):
    """The side whose switch-ins match the team sheet best."""
    sheet = {to_id_str(tb.species or tb.nickname) for tb in team}
    seen = {"p1": set(), "p2": set()}
    for line in lines:
        p = line.split("|")
        if len(p) > 3 and p[1] in ("switch", "drag"):
            seen[p[2][:2]].add(species_id(p[3]))
    hits = {side: len(species & sheet) for side, species in seen.items()}
    if hits["p1"] == hits["p2"]:
        raise ValueError(f"can't tell whose team sheet this is ({hits}); pass player='p1' or 'p2'")
    return max(hits, key=hits.get)


def _hp_pct(field):
    """'33/100 par' -> 33, '0 fnt' -> 0, None if it isn't an HP field."""
    hp = field.split(" ")[0]
    if hp == "0":
        return 0
    if "/" in hp:
        try:
            return int(hp.split("/")[0])
        except ValueError:
            return None
    return None


def _track_hp(line, player, hp):
    """Update hp (our nickname id -> last HP% shown) from one log line."""
    p = line.split("|")
    if len(p) < 4 or not p[2].startswith(player):
        return
    name = to_id_str(p[2].split(": ", 1)[-1])
    if p[1] == "faint":
        hp[name] = 0
    elif p[1] in ("switch", "drag", "-damage", "-heal", "-sethp"):
        field = p[4] if p[1] in ("switch", "drag") and len(p) > 4 else p[3]
        pct = _hp_pct(field)
        if pct is not None:
            hp[name] = pct


def unmask_own_illusion(lines, player, team):
    """Rewrite the log so our own Zoroark never appears under its disguise.

    Otherwise poke-env credits Zoroark's moves and HP to the teammate it's copying. The
    player knew what was really out, so this is fair. A switch-in counts as Zoroark if the
    Illusion breaks during it, the 'teammate' uses a move only Zoroark has, it comes in at
    Zoroark's HP rather than the teammate's, or the teammate has already fainted. A Zoroark
    at the same HP as its disguise that does nothing telling goes undetected."""
    zoro = next((tb for tb in team if to_id_str(tb.ability or "") == "illusion"), None)
    if zoro is None:
        return lines
    zname = zoro.nickname or zoro.species
    zid = to_id_str(zname)
    zdetails = f"{zoro.species or zoro.nickname}, L{zoro.level or 100}"
    zmoves = {to_id_str(m) for m in zoro.moves}
    sheet = {to_id_str(tb.nickname or tb.species): tb for tb in team}

    out = list(lines)
    hp = {}
    tracked = 0
    starts = [i for i, line in enumerate(lines)
              if (p := line.split("|")) and len(p) > 2
              and p[1] in ("switch", "drag") and p[2][:2] == player]
    for a, b in zip(starts, starts[1:] + [len(lines)]):
        for line in out[tracked:a]:          # earlier segments are already rewritten
            _track_hp(line, player, hp)
        tracked = a

        shown = lines[a].split("|")[2][5:]   # 'p1a: Azelf' -> 'Azelf'
        mate_id = to_id_str(shown)
        if mate_id == zid:
            continue
        mate = sheet.get(mate_id)
        tag = f"{player}a: {shown}"

        end, is_zoro = b, False
        for j in range(a, b):
            p = lines[j].split("|")
            if len(p) < 3:
                continue
            if p[1] == "replace" and p[2][:2] == player:
                end, is_zoro = j, True
                break
            if p[1] == "move" and p[2] == tag and "[from]" not in lines[j]:
                move = to_id_str(p[3])
                if mate and move in zmoves and move not in {to_id_str(m) for m in mate.moves}:
                    is_zoro = True

        if not is_zoro:
            p = lines[a].split("|")
            shown_hp = _hp_pct(p[4]) if len(p) > 4 else None
            mate_hp, zoro_hp = hp.get(mate_id, 100), hp.get(zid, 100)
            regen = mate is not None and to_id_str(mate.ability or "") == "regenerator"
            if mate_hp == 0 and zoro_hp > 0:
                is_zoro = True                # can't disguise as a fainted teammate
            elif shown_hp is not None and not regen and shown_hp == zoro_hp and shown_hp != mate_hp:
                is_zoro = True
        if not is_zoro:
            continue

        for j in range(a, end):
            out[j] = out[j].replace(tag, f"{player}a: {zname}")
        p = out[a].split("|")
        p[3] = zdetails
        out[a] = "|".join(p)
        if end < b:
            out[end] = "|-message|illusion broken (rewritten)"
    return out


def make_battle(lines, player, team):
    """Empty Battle from `player`'s side, with the whole team loaded from the sheet so the
    bench has real stats, items and moves before it's revealed."""
    names = {p[2]: p[3] for p in (line.split("|") for line in lines)
             if len(p) > 3 and p[1] == "player"}
    battle = Battle("replay", names.get(player, player), log, gen=GEN, save_replays=False)
    battle._player_role = player
    for tb in team:
        battle._team[f"{player}: {tb.nickname or tb.species}"] = Pokemon(gen=GEN, teambuilder=tb)
    return battle


def load_battle(replay, team_path, player=None):
    lines = load_log(replay)
    team = load_team(team_path)
    player = player or guess_player(lines, team)
    lines = unmask_own_illusion(lines, player, team)
    return LoadedReplay(make_battle(lines, player, team), lines, player, team)


def feed_line(battle, line):
    """Feed one protocol line, skipping ones poke-env doesn't handle."""
    try:
        battle.parse_message(line.split("|"))
    except NotImplementedError:
        log.debug("poke-env ignores %s", line)
    except Exception as e:
        log.warning("%r: %s", line, e)
