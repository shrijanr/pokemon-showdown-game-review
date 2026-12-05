#!/usr/bin/env python3

"""Find every decision a player made in a protocol log, and what they chose.

Text only, no Battle involved, so all of this can be tested on hand-written log lines.
"""

from dataclasses import dataclass
from typing import Optional

from poke_env.data import to_id_str

# A switch right after one of these is forced, even if it's our first action of the turn.
_FORCED_OUT = ("Eject Button", "Eject Pack", "ability: Emergency Exit", "ability: Wimp Out")


def species_id(details):
    """'Exeggutor-Alola, L89, M' -> 'exeggutoralola'."""
    return to_id_str(details.split(",")[0])


@dataclass
class Action:
    type: Optional[str] = None      # "move", "switch" or "revive"
    target: Optional[str] = None    # move id, or species id for switches
    tera: bool = False
    reason: str = ""                # why the choice can't be read from the log, if it can't

    @property
    def known(self):
        return not self.reason

    def engine_choice(self):
        """poke-engine's name for the action ('flamethrower', 'flamethrower-tera',
        'switch magnezone'), or None if it's unknown or not something the engine picks."""
        if not self.known or self.type == "revive":
            return None
        if self.type == "switch":
            return f"switch {self.target}"
        return self.target + ("-tera" if self.tera else "")


@dataclass
class DecisionPoint:
    kind: str                       # "turn", "switch" or "revive"
    turn: int
    player: str
    line_index: int                 # the position is taken just before lines[line_index]
    action: Action
    opponent_action: Optional[Action] = None    # turn decisions only
    locked: Optional[str] = None    # move the active was locked into, or "recharge"


def _forced_out_before(lines, j, who):
    for line in reversed(lines[max(0, j - 4):j]):
        p = line.split("|")
        if (len(p) > 3 and p[2][:2] == who and p[1] in ("-enditem", "-activate")
                and any(t in line for t in _FORCED_OUT)):
            return True
    return False


def read_action(lines, start, end, who):
    """What `who` chose at the start of the turn whose lines are lines[start:end].

    Returns (action, index of the switch line if it was a switch, locked move id).
    The log shows what happened rather than what was chosen, so the action is unknown when
    the Pokemon couldn't move (|cant|), fainted or was forced out first, or had no choice
    to make (locked move, recharge, Struggle). The lock itself is fair to report: the live
    request would have shown it."""
    tera = False
    for j in range(start, end):
        p = lines[j].split("|")
        kind = p[1] if len(p) > 1 else ""
        if kind == "upkeep":
            break
        if len(p) < 3 or p[2][:2] != who:
            continue
        if kind == "-terastallize":
            tera = True
        elif kind == "switch":
            if _forced_out_before(lines, j, who):
                return Action(tera=tera, reason="forced out before moving"), None, None
            return Action("switch", species_id(p[3]), tera), j, None
        elif kind == "move":
            tags = "|".join(p[4:])
            if "lockedmove" in tags:
                return Action(tera=tera, reason="locked into a move"), None, to_id_str(p[3])
            if "[from]" in tags:        # called by another move, Dancer, Magic Bounce...
                continue
            move = to_id_str(p[3])
            return Action("move", move, tera, "Struggle" if move == "struggle" else ""), None, None
        elif kind == "cant":
            why = p[3] if len(p) > 3 else ""
            if why == "recharge":
                return Action(tera=tera, reason="recharging"), None, "recharge"
            return Action(tera=tera, reason=f"couldn't move ({why})"), None, None
    return Action(tera=tera, reason="no action found (fainted before moving?)"), None, None


def plan_decisions(lines, player):
    """Every decision `player` made, sorted by line_index."""
    opp = "p2" if player == "p1" else "p1"
    starts = [i for i, line in enumerate(lines) if line.startswith("|turn|")]
    points = []
    for t, end in zip(starts, starts[1:] + [len(lines)]):
        turn = int(lines[t].split("|")[2])
        action, chosen_switch, locked = read_action(lines, t + 1, end, player)
        opp_action, _, _ = read_action(lines, t + 1, end, opp)
        points.append(DecisionPoint("turn", turn, player, t + 1, action, opp_action, locked))

        upkeep = next((i for i in range(t + 1, end) if lines[i].startswith("|upkeep")), end)
        for j in range(t + 1, end):
            p = lines[j].split("|")
            if len(p) < 4 or j == chosen_switch:
                continue
            if p[1] == "switch" and p[2][:2] == player:
                # A faint replacement is picked at the same time as the opponent's, so take
                # the position at |upkeep|, before either one shows up.
                at = upkeep + 1 if j > upkeep else j
                points.append(DecisionPoint("switch", turn, player, at,
                                            Action("switch", species_id(p[3]))))
            elif (p[1] == "-heal" and p[2].startswith(f"{player}: ")
                  and "[from] move: Revival Blessing" in lines[j]):
                # target is a nickname here; decisions.py resolves it to a species
                points.append(DecisionPoint("revive", turn, player, j, Action("revive", p[2][4:])))
    points.sort(key=lambda d: d.line_index)
    return points
