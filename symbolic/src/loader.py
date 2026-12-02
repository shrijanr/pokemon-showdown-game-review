#!/usr/bin/env python3

r"""Load a gen9 randbats replay + team sheet and set up a poke-env Battle for one player.

    python replay_loader.py examples/game1.html examples/game1_p1_team.txt

    from replay_loader import load_battle
    r = load_battle("examples/game1.html", "examples/game1_p1_team.txt")
    r.player        # 'p1' / 'p2' -- whose team sheet this is
    r.battle        # poke-env Battle, our team pre-loaded from the sheet, NO log lines fed yet
    r.lines         # protocol lines to feed it:  r.battle.parse_message(line.split("|"))
    r.team          # [TeambuilderPokemon] parsed from the sheet

The Battle comes back empty on purpose: the caller decides how far to step through the log
(e.g. stop at every "|turn|N" to take a snapshot). feed_lines() does the stepping if you just
want the position at some point.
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

GEN = 9
log = logging.getLogger("replay_loader")

LoadedReplay = namedtuple("LoadedReplay", "battle lines player team")


# --- replay ---------------------------------------------------------------------------

_LOG_RE = re.compile(r'<script[^>]*class="battle-log-data"[^>]*>(.*?)</script>', re.S)


def load_log(source):
    """Protocol lines ('|move|p1a: X|Tackle|p2a: Y', ...) from a replay in any common form:
    saved replay .html page, the replay server's .json, a raw .log, or a replay URL.

    The HTML page is just a wrapper -- the battle is the text inside
    <script class="battle-log-data">, so no real HTML parsing is needed."""
    if source.startswith("http"):
        url = source.split("?")[0].rstrip("/")
        if "replay.pokemonshowdown.com" in url and not url.endswith((".json", ".log")):
            url += ".json"          # the replay server returns {"log": "...", ...} for this
        with urllib.request.urlopen(url) as r:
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
    return [ln for ln in text.splitlines() if ln.startswith("|")]


# --- team sheet -----------------------------------------------------------------------

def load_team(path):
    """[TeambuilderPokemon] from a Showdown export ("Name @ Item / Ability: / - move")."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    # poke-env misreads the gender marker as part of the name when a Pokemon has no item
    # ("Jumpluff (M)" -> species 'jumplufff'). Gender doesn't matter to the engine; drop it.
    text = "\n".join(ln.rstrip() for ln in text.splitlines())     # exports pad lines with spaces
    text = re.sub(r" \((?:M|F)\)(?=\s*(?:@|$))", "", text, flags=re.M)
    team = Teambuilder.parse_showdown_team(text)
    for tb in team:
        # Showdown's export leaves out "Level: 100", and poke-env only computes stats when a
        # level is set -- without this every level-100 mon gets no stats and 100 max HP.
        tb.level = tb.level or 100
    return team


# --- player ---------------------------------------------------------------------------

def side_of(ident):
    """'p1a: Exeggutor' -> 'p1'."""
    return ident[:2]


def species_id(details):
    """'Exeggutor-Alola, L89, M' -> 'exeggutoralola'."""
    return to_id_str(details.split(",")[0])


def guess_player(lines, team):
    """'p1' or 'p2': the side whose switched-in species best match the team sheet.

    Raises if neither side shares a single species with the sheet (wrong sheet / replay)."""
    sheet = {to_id_str(tb.species or tb.nickname) for tb in team}
    seen = {"p1": set(), "p2": set()}
    for ln in lines:
        p = ln.split("|")
        if len(p) > 3 and p[1] in ("switch", "drag"):
            seen[side_of(p[2])].add(species_id(p[3]))
    hits = {side: len(sp & sheet) for side, sp in seen.items()}
    if hits["p1"] == hits["p2"]:
        raise ValueError(f"can't tell whose team sheet this is (matches per side: {hits}); "
                         "pass player='p1' or 'p2'")
    return max(hits, key=hits.get)


# --- our own Zoroark ------------------------------------------------------------------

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


def unmask_own_illusion(lines, player, team):
    """Rewrite the log so OUR Zoroark is never shown under its disguise.

    The replay shows a disguised Zoroark as the teammate it copies ('p1a: Azelf') until the
    Illusion breaks, so poke-env would hand Zoroark's moves and HP to the real Azelf. The
    player knew which Pokemon was really out, so undoing that from the team sheet is fair.

    A stint on the field (switch-in to next switch-in) is Zoroark if
      * a '|replace|' line breaks the Illusion during it,
      * the 'disguise' uses a move only Zoroark has, or
      * the switch-in shows Zoroark's HP rather than the disguise's (the HP in a switch line
        is always the real Pokemon's), or the disguised teammate has already fainted.
    A Zoroark at the same HP% as its disguise that leaves without doing anything telling
    can't be detected."""
    zoros = [tb for tb in team if to_id_str(tb.ability or "") == "illusion"]
    if not zoros:
        return lines
    zb = zoros[0]
    zname = zb.nickname or zb.species
    zdetails = f"{zb.species or zb.nickname}, L{zb.level or 100}"
    zmoves = {to_id_str(m) for m in zb.moves}
    by_name = {to_id_str(tb.nickname or tb.species): tb for tb in team}

    out = list(lines)
    hp = {}                          # our name -> last HP% seen, read off the rewritten log
    seen = 0

    def track(upto):
        nonlocal seen
        for ln in out[seen:upto]:
            p = ln.split("|")
            if len(p) < 4 or not p[2].startswith(player):
                continue
            name = p[2].split(": ", 1)[-1]
            field = p[4] if p[1] in ("switch", "drag") and len(p) > 4 else p[3]
            if p[1] in ("switch", "drag", "-damage", "-heal", "-sethp"):
                pct = _hp_pct(field)
                if pct is not None:
                    hp[to_id_str(name)] = pct
            elif p[1] == "faint":
                hp[to_id_str(name)] = 0
        seen = upto

    starts = [i for i, ln in enumerate(lines)
              if ln.split("|")[1] in ("switch", "drag") and ln.split("|")[2][:2] == player]
    for a, b in zip(starts, starts[1:] + [len(lines)]):
        track(a)
        disp = lines[a].split("|")[2][5:]          # 'p1a: Azelf' -> 'Azelf'
        did = to_id_str(disp)
        if did == to_id_str(zname):
            continue
        tag = f"{player}a: {disp}"
        end, is_zoro = b, False
        for j in range(a, b):
            p = lines[j].split("|")
            if p[1] == "replace" and p[2][:2] == player:
                end, is_zoro = j, True
                break
            if p[1] == "move" and p[2] == tag and "[from]" not in lines[j]:
                mid = to_id_str(p[3])
                sheet = by_name.get(did)
                if sheet and mid not in {to_id_str(m) for m in sheet.moves} and mid in zmoves:
                    is_zoro = True
        if not is_zoro:
            shown = _hp_pct(lines[a].split("|")[4]) if len(lines[a].split("|")) > 4 else None
            disp_hp, zoro_hp = hp.get(did, 100), hp.get(to_id_str(zname), 100)
            regen = to_id_str((by_name.get(did).ability if by_name.get(did) else "") or "") \
                == "regenerator"
            if disp_hp == 0 and zoro_hp > 0:
                is_zoro = True                     # can't disguise as a fainted teammate
            elif shown is not None and not regen and shown == zoro_hp and shown != disp_hp:
                is_zoro = True
        if not is_zoro:
            continue
        for j in range(a, end):
            out[j] = out[j].replace(tag, f"{player}a: {zname}")
        p = out[a].split("|")
        p[3] = zdetails
        out[a] = "|".join(p)
        if end < b:                                  # the |replace| itself is now a no-op
            out[end] = "|-message|illusion broken (rewritten)"
    return out


# --- Battle ---------------------------------------------------------------------------

def make_battle(lines, player, team):
    """Empty poke-env Battle seen from `player`'s side, our team pre-loaded from the sheet.

    Pre-loading means the whole bench has real stats / items / moves / tera types from the
    start, not just what the log has revealed. poke-env matches the log's nicknames to these
    Pokemon when they switch in."""
    names = {p[2]: p[3] for p in (ln.split("|") for ln in lines)
             if len(p) > 3 and p[1] == "player"}
    battle = Battle("replay", names.get(player, player), log, gen=GEN, save_replays=False)
    battle._player_role = player
    for tb in team:
        battle._team[f"{player}: {tb.nickname or tb.species}"] = Pokemon(gen=GEN, teambuilder=tb)
    return battle


def feed_line(battle, line):
    """Feed one protocol line. Lines poke-env doesn't handle are skipped, not fatal."""
    try:
        battle.parse_message(line.split("|"))
    except NotImplementedError:
        log.debug("poke-env ignores %s", line)
    except Exception as e:
        log.warning("%r: %s", line, e)


def feed_lines(battle, lines, until_turn=None):
    """Feed lines in order; with until_turn=N, stop right after '|turn|N' (start of turn N)."""
    for ln in lines:
        feed_line(battle, ln)
        if until_turn is not None and ln == f"|turn|{until_turn}":
            break
    return battle


def iter_turns(battle, lines, until_turn=None):
    """Feed lines in order and yield the battle at the start of every turn.

        for b in iter_turns(r.battle, r.lines):
            print(b.turn, b.active_pokemon.species)

    It's the SAME Battle object each time, updated in place -- poke-env keeps no history.
    Read what you need inside the loop; to keep a whole position for later, copy.deepcopy(b)."""
    for ln in lines:
        feed_line(battle, ln)
        if ln.startswith("|turn|"):
            yield battle
            if until_turn is not None and battle.turn >= until_turn:
                return


# --- dumping a position -----------------------------------------------------------------

# Properties left out of battle_to_dict. Everything else poke-env exposes is included.
_SKIP_BATTLE = {
    # come from the server's per-turn request, which a replay doesn't have: always empty
    "available_moves", "available_switches", "valid_orders", "last_request", "can_tera",
    "force_switch", "trapped", "maybe_trapped", "wait",
    # mechanics that don't exist in gen 9, or ladder / team-preview info
    "can_dynamax", "can_mega_evolve", "can_z_move", "used_dynamax", "used_mega_evolve",
    "used_z_move", "opponent_used_dynamax", "opponent_used_mega_evolve",
    "opponent_used_z_move", "dynamax_turns_left", "opponent_dynamax_turns_left",
    "teampreview", "teampreview_team", "teampreview_opponent_team", "rating",
    "rating_before", "opponent_rating", "opponent_rating_before", "max_team_size",
    "all_active_pokemons",          # same as active_pokemon + opponent_active_pokemon
}
_SKIP_POKEMON = {
    "learnset", "available_z_moves", "is_dynamaxed", "pokeball", "shiny", "height",
    "weight", "selected_in_teampreview", "base_moves", "hp_status",
}
# A Move's other ~50 properties are its fixed dex entry, not battle state.
_MOVE_FIELDS = ("id", "current_pp", "max_pp", "type", "category", "base_power", "priority")


def _plain(v):
    """Convert poke-env values (enums, Pokemon, Move, sets...) to JSON-friendly ones."""
    from poke_env.battle import Move
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Pokemon):
        return pokemon_to_dict(v)
    if isinstance(v, Move):
        return {f: _plain(getattr(v, f, None)) for f in _MOVE_FIELDS}
    if hasattr(v, "name") and hasattr(v, "value"):          # enum: Status.BRN -> 'BRN'
        return v.name
    if isinstance(v, dict):
        return {(_plain(k) if not isinstance(k, str) else k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted(_plain(x) for x in v)
    return str(v)


def _public_props(obj, skip):
    out = {}
    for name in dir(type(obj)):
        if name.startswith("_") or name in skip:
            continue
        if isinstance(getattr(type(obj), name), property):
            try:
                out[name] = getattr(obj, name)
            except Exception:                 # a few properties raise when not applicable
                continue
    return out


def pokemon_to_dict(mon):
    """Every public property of a poke-env Pokemon, minus the static/irrelevant ones."""
    d = {k: _plain(v) for k, v in _public_props(mon, _SKIP_POKEMON).items() if k != "moves"}
    d["moves"] = {mid: _plain(mv) for mid, mv in mon.moves.items()}
    return d


def battle_to_dict(battle):
    """The whole position as a plain dict (JSON-serializable). Snapshot of the moment it's
    called -- safe to keep, unlike the Battle itself which keeps changing."""
    return {k: _plain(v) for k, v in _public_props(battle, _SKIP_BATTLE).items()}


def load_battle(replay, team_path, player=None):
    """Everything above in one call. See the module docstring."""
    lines = load_log(replay)
    team = load_team(team_path)
    player = player or guess_player(lines, team)
    lines = unmask_own_illusion(lines, player, team)
    return LoadedReplay(make_battle(lines, player, team), lines, player, team)


def _print_turn(b):
    print(f"start of turn {b.turn}:")
    print(f"  us:   {b.active_pokemon.species} {b.active_pokemon.current_hp_fraction:.0%}")
    print(f"  them: {b.opponent_active_pokemon.species} "
          f"{b.opponent_active_pokemon.current_hp_fraction:.0%}")
    print(f"  our team:        {[m.species for m in b.team.values()]}")
    print(f"  opponent seen:   {[m.species for m in b.opponent_team.values()]}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Load a replay + team sheet and show the position.")
    ap.add_argument("replay", help="replay .html / .json / .log file, or replay URL")
    ap.add_argument("team", help="team sheet (Showdown export) for one of the players")
    ap.add_argument("--player", choices=["p1", "p2"])
    ap.add_argument("--turn", type=int, help="stop at the start of this turn (default: whole game)")
    ap.add_argument("--iterate", action="store_true",
                    help="print every turn up to --turn, not just --turn itself")
    ap.add_argument("--dump", help="write the full position for every turn to this JSONL file (one turn per line)")
    args = ap.parse_args()

    r = load_battle(args.replay, args.team, args.player)
    print(f"{len(r.lines)} log lines, team sheet is {r.player} "
          f"({r.battle.player_username}), {len(r.team)} Pokemon")
    out = open(args.dump, "w", encoding="utf-8") if args.dump else None
    n = 0
    for b in iter_turns(r.battle, r.lines, until_turn=args.turn):
        if args.iterate or b.turn == args.turn:
            _print_turn(b)
        if out:
            out.write(json.dumps(battle_to_dict(b)) + "\n")   # one turn per line
            n += 1
    if out:
        out.close()
        print(f"wrote {n} turns to {args.dump}")
