#!/usr/bin/env python3

"""Make a replayed Battle look like what a live server request would have left it as.

Before every choice a live client gets a private request: real HP, legal moves and
switches, trapping, force-switch, whether it can still tera. A replay only has the public
log, so live_view rebuilds those fields from the team sheet and the log. Tracker keeps the
cross-turn state build_state expects from its caller.
"""

from contextlib import contextmanager

import paths

from poke_env.battle import Move
from poke_env.battle.effect import Effect
from poke_env.battle.field import Field
from poke_env.data import GenData, to_id_str
from poke_env.stats import compute_raw_stats

from laplace.agent.knowledge import _estimate_stat
from laplace.agent.poke_engine_adapter import _CHOICE_ITEMS

from actions import species_id

GEN = 9
_DATA = GenData.from_gen(GEN)
_STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")

_PARTIAL_TRAPS = {Effect.BIND, Effect.WRAP, Effect.FIRE_SPIN, Effect.CLAMP, Effect.WHIRLPOOL,
                  Effect.SAND_TOMB, Effect.MAGMA_STORM, Effect.INFESTATION, Effect.SNAP_TRAP,
                  Effect.THUNDER_CAGE, Effect.PARTIALLY_TRAPPED}
_TRAPS = _PARTIAL_TRAPS | {Effect.TRAPPED, Effect.OCTOLOCK, Effect.NO_RETREAT, Effect.INGRAIN}
_NO_REPEAT = {"gigatonhammer", "bloodmoon"}
_DELAYED_ATTACKS = {"futuresight", "doomdesire"}

# Battle attributes a live request sets; live_view saves and restores them.
_REQUEST_FIELDS = ("_available_moves", "_available_switches", "_force_switch",
                   "_trapped", "_maybe_trapped", "_can_tera", "_reviving")


class Tracker:
    """Follows the log alongside poke-env for what build_state wants passed in."""

    def __init__(self, battle, player):
        self.battle = battle
        self.player = player
        self.opp = "p2" if player == "p1" else "p1"
        self.used = {player: [], self.opp: []}  # move ids used since switch-in
        self.disabled = None                    # our active's Disabled move
        self.wish = {}                          # side -> (turn used, heal amount)
        self.future_sight = {}                  # side -> turn used
        self.forme = {}                         # "p1: Name" -> species after |detailschange|
        self.after_upkeep = False

    def observe(self, line, next_line=""):
        p = line.split("|")
        kind = p[1] if len(p) > 1 else ""
        if kind == "upkeep":
            self.after_upkeep = True
        elif kind == "turn":
            self.after_upkeep = False
        if len(p) < 3 or p[2][:2] not in self.used:
            return
        side = p[2][:2]
        ours = side == self.player

        if kind == "detailschange" and ours and len(p) > 3:
            # permanent forme change (Terapagos-Terastal...); poke-env doesn't apply it
            self.forme[f"{side}: {p[2][5:]}"] = species_id(p[3])

        # A Choice lock starts over on a switch or a new item (Trick, Knock Off...).
        item_changed = kind == "-enditem" or (kind == "-item" and "[from] move:" in line)
        if kind in ("switch", "drag") or item_changed:
            self.used[side] = []
            if ours and kind in ("switch", "drag"):
                self.disabled = None
        elif kind == "move" and "[from]" not in line and len(p) > 3:
            move = to_id_str(p[3])
            self.used[side].append(move)
            failed = line.endswith(("[still]", "[notarget]")) or next_line.startswith(f"|-fail|{p[2]}")
            if move == "wish" and not failed:
                user = self.battle.get_pokemon(p[2])
                # same max HP build_state will use for this mon
                self.wish[side] = (self.battle.turn, int(_estimate_stat(user, "hp")) // 2)
        elif kind == "-start" and len(p) > 3:
            effect = to_id_str(p[3].replace("move: ", ""))
            if effect in _DELAYED_ATTACKS:     # only printed when it actually starts
                self.future_sight[side] = self.battle.turn
            elif effect == "disable" and ours and len(p) > 4:
                self.disabled = to_id_str(p[4])
        elif kind == "-end" and len(p) > 3 and ours \
                and to_id_str(p[3].replace("move: ", "")) == "disable":
            self.disabled = None

    def pending(self):
        """Wish / Future Sight in the form build_state's _delayed() reads.

        poke-engine counts both down at each end of turn: Wish starts at 2 and heals at 1,
        Future Sight starts at 3 and hits at 1. Work out the engine's counter now, then
        encode it so _delayed() decodes it back (wish heals iff wish_turn == now; future
        sight turns left = fs_turn - now + 1, capped at 2)."""
        now = self.battle.turn

        def turn_ends_since(used_on):
            return now - used_on + (1 if self.after_upkeep else 0)

        out = {}
        for side, (used_on, amount) in self.wish.items():
            if 2 - turn_ends_since(used_on) == 1:
                out[f"{side}_wish"] = (now, amount)
        for side, used_on in self.future_sight.items():
            left = 3 - turn_ends_since(used_on)
            if left >= 1:
                out[f"{side}_fs"] = now + min(left, 2) - 1
        return out

    def build_kwargs(self):
        return {"opp_used_since_switch": list(self.used[self.opp]), "pending": self.pending()}


# --- request fields ------------------------------------------------------------------------

def legal_moves(battle, tracker):
    """The moves the request would offer our active on an unlocked turn."""
    me = battle.active_pokemon
    if me is None:
        return []
    last = me.last_move.id if me.last_move is not None else None
    used = tracker.used[tracker.player]
    item = to_id_str(me.item or "")
    choice_locked = bool(used) and (item in _CHOICE_ITEMS
                                    or to_id_str(me.ability or "") == "gorillatactics")
    fx = me.effects

    def ok(mv):
        # poke-env doesn't track PP reliably on moves copied by Transform
        if not me.transformed and mv.current_pp is not None and mv.current_pp <= 0:
            return False
        if choice_locked and mv.id != used[0]:
            return False
        if Effect.ENCORE in fx and last is not None and mv.id != last:
            return False
        if mv.id == tracker.disabled:
            return False
        if mv.category.name == "STATUS" and (Effect.TAUNT in fx or item == "assaultvest"):
            return False
        if Effect.TORMENT in fx and mv.id == last:
            return False
        if mv.id in _NO_REPEAT and mv.id == last and used:
            return False
        flags = mv.flags or ()
        if Effect.HEAL_BLOCK in fx and "heal" in flags:
            return False
        if Effect.THROAT_CHOP in fx and "sound" in flags:
            return False
        return True

    return [mv for mv in me.moves.values() if ok(mv)] or [Move("struggle", gen=GEN)]


def _has_type(mon, name):
    return any(t is not None and t.name == name for t in mon.types)


def _grounded(mon):
    if _has_type(mon, "FLYING"):
        return False
    if to_id_str(mon.ability or "") == "levitate" or to_id_str(mon.item or "") == "airballoon":
        return False
    return Effect.MAGNET_RISE not in mon.effects


def _trap_ability_applies(ability, me):
    if ability == "shadowtag":
        return to_id_str(me.ability or "") != "shadowtag"
    if ability == "arenatrap":
        return _grounded(me)
    if ability == "magnetpull":
        return _has_type(me, "STEEL")
    return False


def trap_status(battle):
    """(trapped, maybe_trapped) for our active. Like Showdown, maybe_trapped is set when
    some other ability the opponent's species could have would trap us, so the request
    doesn't give away which ability it really has."""
    me, foe = battle.active_pokemon, battle.opponent_active_pokemon
    if me is None or to_id_str(me.item or "") == "shedshell" or _has_type(me, "GHOST"):
        return False, False
    trapped = bool(_TRAPS & set(me.effects)) or Field.FAIRY_LOCK in battle.fields
    maybe = False
    if foe is not None:
        revealed = to_id_str(foe.ability) if foe.ability else None
        if revealed and _trap_ability_applies(revealed, me):
            trapped = True
        others = {to_id_str(a) for a in (foe.possible_abilities or [])} - {revealed}
        maybe = any(_trap_ability_applies(a, me) for a in others)
    return trapped, maybe and not trapped


def real_hp(mon, max_hp):
    """Absolute HP from the replay's HP%. Showdown rounds the percentage up (and shows 99
    for anything short of full), so take the middle of the band below the shown value."""
    cur, shown_max = mon._current_hp or 0, mon._max_hp
    if mon.fainted:
        return 0
    if not shown_max:                    # never been out
        return max_hp
    if cur <= 0:
        return 0
    if shown_max != 100:                 # not a percentage
        return max(1, round(max_hp * cur / shown_max))
    if cur >= 100:
        return max_hp
    frac = 0.99 if cur == 99 else (cur - 0.5) / 100
    return min(max_hp - 1, max(1, round(max_hp * frac)))


def _set_real_hp(mon, species):
    """Recompute stats for the current forme, then turn HP% into real HP."""
    if mon.evs is not None and not mon.transformed:
        try:
            values = compute_raw_stats(species, list(mon.evs), list(mon.ivs or [31] * 6),
                                       mon.level, (mon.nature or "serious").lower(), _DATA)
            mon._stats = dict(zip(_STAT_KEYS, values))
        except Exception:      # forme missing from the dex: keep the sheet's stats
            pass
    max_hp = mon._stats["hp"]
    mon._current_hp, mon._max_hp = real_hp(mon, max_hp), max_hp


def _add_transformed_move(battle, point):
    """After Transform the replay only shows the copied moves that were used, while the
    request listed all four. Add the one the player picked. Returns (mon, move) or None."""
    me, action = battle.active_pokemon, point.action
    if (me is None or not me.transformed or point.kind != "turn" or not action.known
            or action.type != "move" or action.target in me.moves):
        return None
    me._moves[action.target] = Move(action.target, gen=GEN)
    return me, action.target


def _apply_request(battle, tracker, point):
    me = battle.active_pokemon
    if point.kind in ("switch", "revive"):
        reviving = point.kind == "revive"
        battle._force_switch, battle._trapped, battle._maybe_trapped = True, False, False
        battle._can_tera = False
        battle._reviving = reviving
        battle._available_moves = []
        battle._available_switches = [m for m in battle.team.values()
                                      if (m.fainted if reviving else not m.active and not m.fainted)]
    elif point.locked:
        move = me.moves.get(point.locked) if me is not None else None
        battle._available_moves = [move or Move(point.locked, gen=GEN)]
        battle._available_switches = []
        battle._force_switch, battle._trapped, battle._maybe_trapped = False, True, False
        battle._can_tera = False
    else:
        trapped, maybe = trap_status(battle)
        battle._force_switch, battle._trapped, battle._maybe_trapped = False, trapped, maybe
        battle._available_moves = legal_moves(battle, tracker)
        battle._available_switches = [] if trapped else [
            m for m in battle.team.values() if not m.active and not m.fainted]
        # Showdown withdraws tera when Struggle is all that's left
        battle._can_tera = not battle.used_tera and any(
            m.id != "struggle" for m in battle._available_moves)


@contextmanager
def live_view(battle, tracker, point):
    """The battle in live form for `point`, put back on exit so the log can keep being fed."""
    saved_fields = {f: getattr(battle, f) for f in _REQUEST_FIELDS}
    ours = [(ident, mon) for ident, mon in battle.team.items() if (mon.stats or {}).get("hp")]
    saved_mons = [(mon, mon._current_hp, mon._max_hp, dict(mon._stats)) for _, mon in ours]
    added = None
    try:
        for ident, mon in ours:
            _set_real_hp(mon, tracker.forme.get(ident, mon.species))
        added = _add_transformed_move(battle, point)
        _apply_request(battle, tracker, point)
        yield battle
    finally:
        for f, value in saved_fields.items():
            setattr(battle, f, value)
        for mon, cur, max_hp, stats in saved_mons:
            mon._current_hp, mon._max_hp, mon._stats = cur, max_hp, stats
        if added:
            mon, move = added
            mon._moves.base_moves.pop(move, None)   # a transformed mon's moves are the foe's
