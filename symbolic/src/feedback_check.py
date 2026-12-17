"""Check the model's sentences against the turn's facts; drop the ones that contradict them.

The 0.5B model copies sentences from the five examples and swaps names in, so it says things
like "the +2 Palossand" (no boosts), "Blizzard is ... a status move", "Aurora Veil does about
66% damage", or pins one Pokemon's move or speed on another. Every claim checked here is
something the record states outright, so a sentence is only dropped when it is wrong:

  numbers     each "N%" must match a figure for a Pokemon or move named in the sentence
  boosts      "+2 Palossand" needs Palossand to have +2 in something
  status      a status move never does damage; an attacking move is never "a status move"
  KOs         "Blizzard KOs ..." needs Blizzard to KO (guaranteed or likely) by the calc
  speed       "X outspeeds Y" / "X is faster than Y" must agree with the speed heuristic
  ownership   "Dewgong's Blizzard" needs Blizzard to be one of Dewgong's moves (when known)
  leaks       Pokemon that only exist in the five examples can't appear at all

    from feedback_check import check_explanation
    kept, dropped = check_explanation(text, record)

Claims it can't check (no data either way) are let through.
"""

import re

KO_YES = ("guaranteed", "likely")
_NEGATION = re.compile(r"\b(not|n't|no|never|only|without|can't|cannot|fails?)\b", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
_CLAUSE = re.compile(r"[;,]|\b(?:while|but|and|so|whereas)\b")


def _names(record):
    return ((record.get("heuristics") or {}).get("names")) or {}


def _n(names, ident):
    return names.get(ident) or (ident or "").replace("-", " ").title()


class Facts:
    """What the record says, keyed by display name."""

    def __init__(self, record):
        names = _names(record)
        h = record.get("heuristics") or {}
        board = h.get("board") or {}
        dmg = h.get("damage") or {}
        sw = h.get("switches") or {}
        spd = h.get("speed") or {}

        me = (board.get("my_active") or {})
        opp = (board.get("opp_active") or {})
        self.me = _n(names, me.get("species")) if me.get("species") else None
        self.opp = _n(names, opp.get("species")) if opp.get("species") else None
        self.mons = {m for m in (self.me, self.opp) if m}
        self.numbers = []
        self.moves = {}
        self.owner_moves = {}
        self.boosts = {}
        self.faster = {}

        for mon, name in ((me, self.me), (opp, self.opp)):
            if name and mon.get("hp") is not None:
                self.numbers.append((frozenset([name]), mon["hp"]))
            if name:
                self.boosts[name] = {f"{v:+d}" for v in (mon.get("boosts") or {}).values() if v}

        mine = set()
        for m in dmg.get("my_moves", []):
            mv = _n(names, m["move"])
            mine.add(mv)
            status = m["category"] == "status"
            self.moves[mv] = {"status": status, "ko": None if status else m["ko"]}
            if not status:
                self.numbers.append((frozenset([mv, self.me, self.opp]) - {None}, m["damage"]))
        if self.me and dmg:
            self.owner_moves[self.me] = mine
        for m in dmg.get("opp_moves", []):
            mv = _n(names, m["move"])
            self.moves.setdefault(mv, {"status": False, "ko": m["ko"]})
            self.numbers.append((frozenset([mv, self.opp, self.me]) - {None}, m["damage"]))
        summary = dmg.get("summary") or {}
        if summary.get("opp_threat"):
            self.numbers.append((frozenset([self.opp, self.me]) - {None}, summary["opp_threat_damage"]))

        opp_hp = opp.get("hp") or 0
        for o in sw.get("options") or []:
            mon = _n(names, o["species"])
            self.mons.add(mon)
            self.numbers.append((frozenset([mon]), o["hp"]))
            self.numbers.append((frozenset([mon, self.opp]) - {None}, o["worst_incoming"]))
            if o.get("hazard_damage"):
                self.numbers.append((frozenset([mon]), o["hazard_damage"]))
            if o.get("best_move"):
                mv = _n(names, o["best_move"])
                ko = "likely" if opp_hp and o["best_damage"] >= opp_hp else "no"
                self.moves.setdefault(mv, {"status": False, "ko": ko})
                self.numbers.append((frozenset([mv, mon, self.opp]) - {None}, o["best_damage"]))
            if o.get("moves"):
                self.owner_moves[mon] = {_n(names, x) for x in o["moves"]}
            if self.opp:
                self.faster[(mon, self.opp)] = bool(o.get("outspeeds"))
                self.faster[(self.opp, mon)] = not o.get("outspeeds")

        if spd and self.me and self.opp and spd.get("faster") in ("me", "opp"):
            self.faster[(self.me, self.opp)] = spd["faster"] == "me"
            self.faster[(self.opp, self.me)] = spd["faster"] == "opp"

        # win chances, if quoted
        for score in (record.get("action_scores") or {}).values():
            self.numbers.append((frozenset(), score))

        self.all_names = self.mons | set(self.moves)


def _mentions(sentence, names):
    """Names in the sentence, longest first so 'Iron Valiant' wins over 'Valiant'."""
    found = []
    for n in sorted(names, key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w-]){re.escape(n)}(?![\w-])", sentence):
            if not any(a <= m.start() < b for _, a, b in found):
                found.append((n, m.start(), m.end()))
    return sorted(found, key=lambda x: x[1])


def problems(sentence, facts, foreign_mons=()):
    """Reasons this sentence contradicts the facts (empty list if none)."""
    out = []
    ment = _mentions(sentence, facts.all_names)
    named = {n for n, _, _ in ment}

    for mon in foreign_mons:
        if re.search(rf"(?<![\w-]){re.escape(mon)}(?![\w-])", sentence):
            out.append(f"mentions {mon}, which isn't in this battle")

    # numbers
    for m in re.finditer(r"(over\s+)?(\d{1,3})\s*%", sentence):
        val = int(m.group(2)) / 100
        over = bool(m.group(1)) or val >= 1.0
        ok = False
        for subj, v in facts.numbers:
            if v is None:
                continue
            match = v >= 0.995 if over else abs(v - val) <= 0.025
            if match and (not subj or not named or subj & named):
                ok = True
                break
        if not ok:
            out.append(f"{m.group(0).strip()} matches nothing about {', '.join(sorted(named)) or 'this turn'}")

    # boosts: any +N/-N when nobody has boosts
    all_boosts = set().union(*facts.boosts.values()) if facts.boosts else set()
    for m in re.finditer(r"(?<![\w%])([+-]\d)(?!\d|%)", sentence):
        tag = m.group(1)
        after = [n for n, a, _ in ment if a > m.end() and a - m.end() <= 3 and n in facts.mons]
        if after and tag not in facts.boosts.get(after[0], set()):
            out.append(f"{after[0]} doesn't have {tag}")
        elif not after and tag not in all_boosts:
            out.append(f"nobody has {tag}")

    # "X is ... a status move": the nearest move named before it, anywhere in the sentence
    for sm in re.finditer(r"\bstatus move\b", sentence):
        before = [n for n, a, _ in ment if a < sm.start() and n in facts.moves]
        if before and not facts.moves[before[-1]]["status"]:
            out.append(f"{before[-1]} is not a status move")

    for clause in _clauses(sentence):
        cm = _mentions(clause, facts.all_names)
        # status moves: no damage; attacking moves aren't status moves
        for n, a, _ in cm:
            info = facts.moves.get(n)
            if info and info["status"] and re.search(
                    rf"{re.escape(n)}('s)?\b[^.!?]*?\b(do|does|did|deal|deals|would do|hits? for)\b[^.!?]*?(\d+%|damage)",
                    clause) and not _NEGATION.search(clause[a:]):
                out.append(f"{n} is a status move and does no damage")
        # KO claims
        for km in re.finditer(r"\b(KOs?|knocks? out)\b", clause):
            before = [(n, a) for n, a, _ in cm if a < km.start() and n in facts.moves]
            if not before:
                continue
            mv, a = before[-1]
            if _NEGATION.search(clause[a:km.start()]) or _NEGATION.search(clause[km.end():km.end() + 12]):
                continue
            if facts.moves[mv]["ko"] not in KO_YES and not facts.moves[mv]["status"]:
                if facts.moves[mv]["ko"] is not None:
                    out.append(f"{mv} doesn't KO by the calc")
        # speed claims
        for sp in re.finditer(r"\b(outspeeds?|(?:is |are )?faster(?: than)?|moves? first)\b", clause):
            before = [n for n, a, _ in cm if a < sp.start() and n in facts.mons]
            after = [n for n, a, _ in cm if a > sp.end() and n in facts.mons]
            if not before or _NEGATION.search(clause[:sp.start()][-25:]):
                continue
            a_mon = before[-1]
            b_mon = after[0] if after else (facts.opp if a_mon != facts.opp else facts.me)
            known = facts.faster.get((a_mon, b_mon))
            if known is False and "first" not in sp.group(0):
                out.append(f"{a_mon} is not faster than {b_mon}")

    # ownership: "Dewgong's Blizzard"
    for m in re.finditer(r"([A-Z][\w-]*(?:[ -][A-Z][\w-]*)*)'s ([A-Z][\w-]*(?: [A-Z][\w-]*)*)", sentence):
        mon = next((n for n in facts.mons if m.group(1).endswith(n)), None)
        mv = next((n for n in facts.moves if m.group(2).startswith(n)), None)
        if mon and mv and mon in facts.owner_moves and mv not in facts.owner_moves[mon]:
            out.append(f"{mv} is not one of {mon}'s moves")
    return out


def _clauses(sentence):
    parts, last = [], 0
    for m in _CLAUSE.finditer(sentence):
        parts.append(sentence[last:m.start()])
        last = m.end()
    parts.append(sentence[last:])
    return [p for p in parts if p.strip()]


def check_explanation(text, record, foreign_mons=()):
    """(kept text, [(dropped sentence, reasons)])."""
    facts = Facts(record)
    kept, dropped = [], []
    for sentence in _SENTENCES.split(text or ""):
        if not sentence.strip():
            continue
        why = problems(sentence, facts, foreign_mons)
        if why:
            dropped.append((sentence, why))
        else:
            kept.append(sentence)
    return " ".join(kept), dropped
