#!/usr/bin/env python3

r"""Turn a replayed Battle into what a LIVE game would have handed the player, at every point
where the player had to make a choice.

    from replay_loader import load_battle
    from engine_state import iter_decisions
    from laplace.agent.poke_engine_adapter import build_state

    r = load_battle("examples/game1.html", "examples/game1_p1_team.txt")
    for d in iter_decisions(r.battle, r.lines, r.player):
        state = build_state(d.battle, **d.build_kwargs)     # same call a live bot makes
        print(d.turn, d.kind, d.engine_action)              # what the player actually did

What a live game has that a replay doesn't (and what this module fills in)
--------------------------------------------------------------------------
On a live server, poke-env's Battle is updated by the public log AND by a private "request"
the server sends the player before every decision. A replay only has the public log, so:

  request field          live source                    here
  ---------------------  -----------------------------  -------------------------------------
  our real HP / max HP   request ("234/314")            team sheet stats x replay HP%; stats
                                                        recomputed after forme changes
  available_moves        request (legal moves only)     rebuilt: Choice lock, Encore, Disable,
                                                        Taunt, Torment, Assault Vest, Heal Block,
                                                        Throat Chop, Gigaton Hammer, 0 PP;
                                                        locked turns (Outrage, 2nd turn of a
                                                        charge move, recharge) get just that
                                                        move; Struggle if nothing is left
  available_switches     request                        living bench (none if trapped; fainted
                                                        mons for Revival Blessing)
  force_switch           request "forceSwitch"          faint replacements, U-turn / Volt
                                                        Switch / Eject Button / Emergency Exit
                                                        switches, Revival Blessing
  trapped                request "trapped"              Mean Look-type trap, partial trap,
                                                        Octolock, No Retreat, Ingrain, Fairy
                                                        Lock, revealed trapping ability, locked
                                                        moves; never for Ghosts / Shed Shell
  maybe_trapped          request "maybeTrapped"         the opponent's species could have Shadow
                                                        Tag / Arena Trap / Magnet Pull and it
                                                        would apply to our active
  can_tera               request "canTerastallize"      until we've terastallized (not on
                                                        locked turns)

Plus the two things laplace's build_state wants passed in because a live bot tracks them
across turns: `opp_used_since_switch` (opponent Choice-lock inference) and `pending`
(Wish / Future Sight timing). Both are in d.build_kwargs.

Checked against the real requests Showdown sent in 150 simulated games (both players); see
the README for what still can't match.

Decision points
---------------
  kind="turn"    start of every turn (after "|turn|N"): both players pick a move or switch.
  kind="switch"  a forced switch: replacing a fainted Pokemon (snapshot at "|upkeep|", before
                 the opponent's simultaneous replacement is visible), or the mid-turn switch-in
                 after a pivot move / Eject Button / Emergency Exit.
  kind="revive"  picking which fainted Pokemon Revival Blessing brings back.

The battle is put in "live" form only while your loop body runs, and put back before the
next log line is fed, so replaying keeps working. Like iter_turns, it's the same Battle
object every time: read what you need inside the loop (or copy.deepcopy it).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from poke_env.battle import Move
from poke_env.battle.effect import Effect
from poke_env.battle.field import Field
from poke_env.data import GenData, to_id_str
from poke_env.stats import compute_raw_stats

from laplace.agent.knowledge import _estimate_stat     # same estimate build_state uses
from loader import feed_line, species_id

GEN = 9
_DATA = GenData.from_gen(GEN)
_STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")

_CHOICE_ITEMS = {"choiceband", "choicespecs", "choicescarf"}
_PARTIAL_TRAPS = {Effect.BIND, Effect.WRAP, Effect.FIRE_SPIN, Effect.CLAMP, Effect.WHIRLPOOL,
                  Effect.SAND_TOMB, Effect.MAGMA_STORM, Effect.INFESTATION, Effect.SNAP_TRAP,
                  Effect.THUNDER_CAGE, Effect.PARTIALLY_TRAPPED}
_TRAPS = _PARTIAL_TRAPS | {Effect.TRAPPED, Effect.OCTOLOCK, Effect.NO_RETREAT, Effect.INGRAIN}
_NO_REPEAT = {"gigatonhammer", "bloodmoon"}       # gen 9: can't be used twice in a row
_DELAYED_ATTACKS = {"futuresight", "doomdesire"}
# Lines that mean "this Pokemon is being forced out right now" (the switch that follows is
# a forced one, even if it's the first thing our side did this turn).
_FORCED_OUT = ("Eject Button", "Eject Pack", "ability: Emergency Exit", "ability: Wimp Out")


@dataclass
class Decision:
    kind: str                         # "turn", "switch" or "revive"
    turn: int
    player: str                       # "p1" / "p2"
    action: Dict[str, Any]            # what the player did, see _read_action
    engine_action: Optional[str]      # same thing in poke-engine's move_choice format
    opponent_action: Optional[Dict[str, Any]]   # turn decisions only
    line_index: int                   # snapshot is taken just before lines[line_index]
    locked: Optional[str] = None      # move id the active was locked into ("recharge" too)
    battle: Any = None                # the Battle, in live form while you hold it
    build_kwargs: Dict[str, Any] = field(default_factory=dict)  # build_state(battle, **this)


# --- what the player did ----------------------------------------------------------------

def _engine_choice(action):
    """'flamethrower', 'flamethrower-tera', 'switch magnezone' -- poke-engine's names."""
    if not action.get("known"):
        return None
    if action["type"] == "switch":
        return f"switch {action['target']}"
    return action["target"] + ("-tera" if action.get("tera") else "")


def _forced_out_before(lines, j, who):
    """True if lines just before the switch at j force `who`'s active out."""
    for ln in reversed(lines[max(0, j - 4):j]):
        p = ln.split("|")
        if len(p) > 3 and p[2][:2] == who and p[1] in ("-enditem", "-activate") \
                and any(t in ln for t in _FORCED_OUT):
            return True
    return False


def _read_action(lines, start, end, who):
    """(action, index of the switch line if the action was a switch, locked move id) for
    `who` at the start of the turn whose lines are lines[start:end].

    The log shows what HAPPENED, not what was CHOSEN, so some turns can't be recovered:
      * |cant| (full paralysis, sleep, flinch...) -- the chosen move never appears
      * fainted, or forced out by Eject Button / Emergency Exit, before moving
      * locked turns (Outrage continuation, 2nd turn of a charge move, recharge) and
        Struggle -- no choice was made. Peeking at the lock is fair: the live request
        would have told the player."""
    action = {"known": False, "tera": False, "reason": "no action found (fainted before moving?)"}
    for j in range(start, end):
        p = lines[j].split("|")
        kind = p[1] if len(p) > 1 else ""
        if kind == "upkeep":
            break
        if len(p) < 3 or p[2][:2] != who:
            continue
        if kind == "-terastallize":
            action["tera"] = True
        elif kind == "switch":
            if _forced_out_before(lines, j, who):
                action["reason"] = "forced out (Eject Button / Emergency Exit) before moving"
                return action, None, None
            action.update(known=True, type="switch", target=species_id(p[3]), reason="")
            return action, j, None
        elif kind == "move":
            tags = "|".join(p[4:])
            if "lockedmove" in tags:      # written "[from] lockedmove"
                action["reason"] = "locked into a multi-turn move (no choice made)"
                return action, None, to_id_str(p[3])
            if "[from]" in tags:          # called by another move / Dancer / Magic Bounce
                continue
            action.update(known=True, type="move", target=to_id_str(p[3]), reason="")
            if action["target"] == "struggle":
                action.update(known=False, reason="Struggle (no choice made)")
            return action, None, None
        elif kind == "cant":
            why = p[3] if len(p) > 3 else ""
            if why == "recharge":
                action["reason"] = "recharging (no choice made)"
                return action, None, "recharge"
            action["reason"] = f"|cant| ({why}) -- chosen move never shown"
            return action, None, None
    return action, None, None


def plan_decisions(lines, player):
    """{line_index: [Decision without battle]} -- where every decision of `player` happens."""
    opp = "p2" if player == "p1" else "p1"
    turns = [i for i, ln in enumerate(lines) if ln.startswith("|turn|")]
    plan = {}
    for t, end in zip(turns, turns[1:] + [len(lines)]):
        n = int(lines[t].split("|")[2])
        action, chosen_switch, locked = _read_action(lines, t + 1, end, player)
        opp_action, _, _ = _read_action(lines, t + 1, end, opp)
        plan.setdefault(t + 1, []).append(Decision(
            "turn", n, player, action, _engine_choice(action), opp_action, t + 1, locked))

        upkeep = next((i for i in range(t + 1, end) if lines[i].startswith("|upkeep")), end)
        for j in range(t + 1, end):
            p = lines[j].split("|")
            if len(p) < 4:
                continue
            if p[1] == "switch" and p[2][:2] == player and j != chosen_switch:
                act = {"known": True, "tera": False, "reason": "", "type": "switch",
                       "target": species_id(p[3])}
                # A faint replacement is picked at the same time as the opponent's, so
                # snapshot at |upkeep| -- before either replacement shows up in the log.
                at = upkeep + 1 if j > upkeep else j
                plan.setdefault(at, []).append(Decision(
                    "switch", n, player, act, _engine_choice(act), None, at))
            elif p[1] == "-heal" and p[2].startswith(f"{player}: ") \
                    and "[from] move: Revival Blessing" in lines[j]:
                act = {"known": True, "tera": False, "reason": "", "type": "revive",
                       "target": p[2][4:]}          # nickname; resolved to species later
                plan.setdefault(j, []).append(Decision("revive", n, player, act, None, None, j))
    return plan


# --- state a live bot tracks across turns ------------------------------------------------

class _Tracker:
    """Reads the log alongside poke-env for the things build_state wants from the caller."""

    def __init__(self, battle, player):
        self.battle, self.player = battle, player
        self.opp = "p2" if player == "p1" else "p1"
        self.used = {player: [], self.opp: []}      # move ids used since switch-in
        self.disabled = None                        # our active's Disabled move id
        self.wish = {}                              # side -> (turn used, heal amount)
        self.fs = {}                                # side -> turn used
        self.after_upkeep = False
        self.forme = {}                             # "p1: Name" -> species after |detailschange|

    def observe(self, ln, nxt):
        p = ln.split("|")
        kind = p[1] if len(p) > 1 else ""
        if kind == "upkeep":
            self.after_upkeep = True
        elif kind == "turn":
            self.after_upkeep = False
        if len(p) < 3 or len(p[2]) < 2 or p[2][:2] not in self.used:
            return
        side = p[2][:2]
        if kind == "detailschange" and side == self.player and len(p) > 3:
            # permanent forme change (Terapagos-Terastal...); poke-env doesn't apply it
            self.forme[f"{side}: {p[2][5:]}"] = species_id(p[3])
        # A Choice lock only starts with a move used WHILE holding the item, so a new item
        # (Trick / Switcheroo / Knock Off) restarts the count just like a switch does.
        item_changed = kind == "-enditem" or (kind == "-item" and "[from] move:" in ln)
        if kind in ("switch", "drag") or item_changed:
            self.used[side] = []
            if side == self.player and kind in ("switch", "drag"):
                self.disabled = None
        elif kind == "move" and "[from]" not in ln and len(p) > 3:
            mid = to_id_str(p[3])
            self.used[side].append(mid)
            failed = ln.endswith(("[still]", "[notarget]")) or nxt.startswith(f"|-fail|{p[2]}")
            if mid == "wish" and not failed:
                user = self.battle.get_pokemon(p[2])
                self.wish[side] = (self.battle.turn, self._max_hp(user, side) // 2)
        elif kind == "-start" and len(p) > 3:
            what = to_id_str(p[3].replace("move: ", ""))
            if what in _DELAYED_ATTACKS:            # only printed when it actually started
                self.fs[side] = self.battle.turn
            elif what == "disable" and side == self.player and len(p) > 4:
                self.disabled = to_id_str(p[4])
        elif kind == "-end" and len(p) > 3 and side == self.player \
                and to_id_str(p[3].replace("move: ", "")) == "disable":
            self.disabled = None

    def _max_hp(self, mon, side):
        if side == self.player and (mon.stats or {}).get("hp"):
            return mon.stats["hp"]
        return int(_estimate_stat(mon, "hp"))      # what build_state will use for them

    def pending(self):
        """Wish / Future Sight in the {'p1_wish': (turn, amt), 'p1_fs': turn} form that
        build_state's _delayed() reads.

        poke-engine counts these down at every end of turn: Wish is set to 2 when used and
        heals when it's at 1; Future Sight is set to 3 and hits at 1. We work out the
        engine's counter for right now, then encode it the way _delayed() decodes it
        (wish heals this turn iff wish_turn == now; future sight turns left =
        fs_turn - now + 1, at most 2)."""
        now = self.battle.turn

        def ends_since(used_on):
            # end-of-turn countdowns that have happened since the move was used
            return now - used_on + (1 if self.after_upkeep else 0)

        out = {}
        for side, (used_on, amount) in self.wish.items():
            if 2 - ends_since(used_on) == 1:
                out[f"{side}_wish"] = (now, amount)
        for side, used_on in self.fs.items():
            left = 3 - ends_since(used_on)
            if left >= 1:
                out[f"{side}_fs"] = now + min(left, 2) - 1
        return out


# --- live request fields ----------------------------------------------------------------

def _legal_moves(battle, tracker):
    """The move list the server's request would have offered our active (unlocked turn)."""
    me = battle.active_pokemon
    if me is None:
        return []
    moves = list(me.moves.values())
    last = me.last_move.id if me.last_move is not None else None
    used = tracker.used[tracker.player]
    item = to_id_str(me.item or "")
    fx = me.effects

    def ok(mv):
        # poke-env doesn't track PP on moves copied by Transform reliably
        if not me.transformed and mv.current_pp is not None and mv.current_pp <= 0:
            return False
        if used and (item in _CHOICE_ITEMS or to_id_str(me.ability or "") == "gorillatactics") \
                and mv.id != used[0]:
            return False
        if Effect.ENCORE in fx and last is not None and mv.id != last:
            return False
        if mv.id == tracker.disabled:
            return False
        status = mv.category.name == "STATUS"
        if status and (Effect.TAUNT in fx or item == "assaultvest"):
            return False
        if Effect.TORMENT in fx and mv.id == last:
            return False
        if mv.id in _NO_REPEAT and mv.id == last and used:
            return False
        if Effect.HEAL_BLOCK in fx and "heal" in (mv.flags or ()):
            return False
        if Effect.THROAT_CHOP in fx and "sound" in (mv.flags or ()):
            return False
        return True

    legal = [m for m in moves if ok(m)]
    return legal or [Move("struggle", gen=GEN)]


def _grounded(mon):
    if any(t is not None and t.name == "FLYING" for t in mon.types):
        return False
    if to_id_str(mon.ability or "") == "levitate" or to_id_str(mon.item or "") == "airballoon":
        return False
    return Effect.MAGNET_RISE not in mon.effects


def _trap_ability_applies(ability, me):
    """Showdown's conditions for each trapping ability to hold `me`."""
    if ability == "shadowtag":
        return to_id_str(me.ability or "") != "shadowtag"
    if ability == "arenatrap":
        return _grounded(me)
    if ability == "magnetpull":
        return any(t is not None and t.name == "STEEL" for t in me.types)
    return False


def _trapped(battle):
    """(trapped, maybe_trapped) as the server would report them for our active.

    maybe_trapped follows Showdown: it's set if any OTHER ability the opponent's species can
    have would trap us -- so the request doesn't leak which ability it really has."""
    me, foe = battle.active_pokemon, battle.opponent_active_pokemon
    if me is None:
        return False, False
    if to_id_str(me.item or "") == "shedshell" or any(t is not None and t.name == "GHOST"
                                                       for t in me.types):
        return False, False
    trapped = bool(_TRAPS & set(me.effects)) or Field.FAIRY_LOCK in battle.fields
    maybe = False
    if foe is not None:
        revealed = to_id_str(foe.ability) if foe.ability else None
        if revealed and _trap_ability_applies(revealed, me):
            trapped = True
        others = {to_id_str(a) for a in (foe.possible_abilities or [])} - {revealed}
        maybe = any(_trap_ability_applies(a, me) for a in others)
    return trapped, (maybe and not trapped)


def _real_hp(mon, real_max):
    """Absolute HP from the replay's percentage. Showdown ROUNDS UP when it shows HP% (and
    shows 99, not 100, for anything short of full), so the true HP is somewhere in the band
    below the shown number -- take the middle of it."""
    cur, mx = mon._current_hp or 0, mon._max_hp
    if mon.fainted:
        return 0
    if not mx:                                   # never been out -> full HP
        return real_max
    if cur <= 0:
        return 0
    if mx != 100:                                # not a percentage; plain ratio
        return max(1, round(real_max * cur / mx))
    if cur >= 100:
        return real_max
    frac = 0.99 if cur == 99 else (cur - 0.5) / 100
    return min(real_max - 1, max(1, round(real_max * frac)))


class _LiveView:
    """Put the Battle in the form a live request would have left it in; undo on exit."""

    def __init__(self, battle, tracker, decision):
        self.b, self.t, self.d = battle, tracker, decision

    def __enter__(self):
        b, d = self.b, self.d
        self.saved_fields = (b._available_moves, b._available_switches, b._force_switch,
                             b._trapped, b._maybe_trapped, b._can_tera, b._reviving)
        self.saved_mons = []
        for ident, mon in b.team.items():
            if not (mon.stats or {}).get("hp"):
                continue
            self.saved_mons.append((mon, mon._current_hp, mon._max_hp, dict(mon._stats)))
            # forme changes (Terapagos-Terastal, Palafin-Hero...) change the stats
            if mon.evs is not None and not mon.transformed:
                species = self.t.forme.get(ident, mon.species)
                try:
                    vals = compute_raw_stats(species, list(mon.evs), list(mon.ivs or [31] * 6),
                                             mon.level, (mon.nature or "serious").lower(), _DATA)
                    mon._stats = dict(zip(_STAT_KEYS, vals))
                except Exception:
                    pass
            real = mon._stats["hp"]
            mon._current_hp, mon._max_hp = _real_hp(mon, real), real

        me = b.active_pokemon
        # After Transform our moves are the opponent's, and the replay only shows the ones it
        # has used. The live request listed all four; we can at least add the one the player
        # picked (same reasoning as peeking at a lock).
        self.added_move = None
        if me is not None and me.transformed and d.kind == "turn" and d.action.get("known") \
                and d.action.get("type") == "move" and d.action["target"] not in me.moves:
            self.added_move = (me, d.action["target"])
            me._moves[d.action["target"]] = Move(d.action["target"], gen=GEN)
        if d.kind in ("switch", "revive"):
            b._force_switch, b._trapped, b._maybe_trapped, b._can_tera = True, False, False, False
            b._available_moves = []
            b._reviving = d.kind == "revive"
            b._available_switches = [m for m in b.team.values()
                                     if (m.fainted if d.kind == "revive"
                                         else not m.active and not m.fainted)]
        elif d.locked:
            mv = me.moves.get(d.locked) if me is not None else None
            b._available_moves = [mv or Move(d.locked, gen=GEN)]
            b._force_switch, b._trapped, b._maybe_trapped, b._can_tera = False, True, False, False
            b._available_switches = []
        else:
            trapped, maybe = _trapped(b)
            b._force_switch, b._trapped, b._maybe_trapped = False, trapped, maybe
            b._available_moves = _legal_moves(b, self.t)
            b._available_switches = [] if trapped else [
                m for m in b.team.values() if not m.active and not m.fainted]
            # Showdown withdraws the Tera option when Struggle is the only move left
            b._can_tera = not b.used_tera and any(m.id != "struggle" for m in b._available_moves)
        return b

    def __exit__(self, *exc):
        b = self.b
        (b._available_moves, b._available_switches, b._force_switch,
         b._trapped, b._maybe_trapped, b._can_tera, b._reviving) = self.saved_fields
        for mon, cur, mx, stats in self.saved_mons:
            mon._current_hp, mon._max_hp, mon._stats = cur, mx, stats
        if self.added_move:
            mon, mid = self.added_move
            mon._moves.base_moves.pop(mid, None)   # (a transformed mon's moves are the foe's)


def iter_decisions(battle, lines, player, kinds=("turn", "switch", "revive")):
    """Feed the log into `battle` and yield a Decision at every choice `player` made.

    `battle` and `lines` are what replay_loader.load_battle returns (battle not fed yet).
    kinds=("turn",) skips forced switches and Revival Blessing picks."""
    plan = plan_decisions(lines, player)
    tracker = _Tracker(battle, player)
    for i in range(len(lines) + 1):
        for d in plan.get(i, []):
            if d.kind not in kinds:
                continue
            if d.kind == "revive":                  # nickname in the log -> species
                mon = battle.team.get(f"{player}: {d.action['target']}")
                d.action["target"] = to_id_str(mon.species) if mon else to_id_str(d.action["target"])
            with _LiveView(battle, tracker, d) as live:
                d.battle = live
                d.build_kwargs = {
                    "opp_used_since_switch": list(tracker.used[tracker.opp]),
                    "pending": tracker.pending(),
                }
                yield d
            d.battle = None                      # the live form is gone once we move on
        if i < len(lines):
            feed_line(battle, lines[i])
            tracker.observe(lines[i], lines[i + 1] if i + 1 < len(lines) else "")


if __name__ == "__main__":
    import argparse
    from loader import load_battle

    ap = argparse.ArgumentParser(description="List every decision point with its live-request fields.")
    ap.add_argument("replay")
    ap.add_argument("team")
    ap.add_argument("--player", choices=["p1", "p2"])
    args = ap.parse_args()
    r = load_battle(args.replay, args.team, args.player)
    for d in iter_decisions(r.battle, r.lines, r.player):
        b = d.battle
        played = d.engine_action or (f"revive {d.action['target']}" if d.kind == "revive"
                                     else f"? ({d.action['reason']})")
        flags = [name for name in ("force_switch", "trapped", "maybe_trapped") if getattr(b, name)]
        if d.build_kwargs["pending"]:
            flags.append(f"pending={d.build_kwargs['pending']}")
        moves = [m.id for m in b.available_moves]
        print(f"turn {d.turn:>3} {d.kind:6} {b.active_pokemon.species:16} played {played:28} "
              f"legal={moves} {' '.join(flags)}")
