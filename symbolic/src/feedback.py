#!/usr/bin/env python3

"""Per-turn coaching feedback from Qwen2.5-Instruct, 5-shot.

Input is one turns.py record: what was played, the engine's preferred action and scores, and
the "heuristics" computed from the live Battle (heuristics/). Each record is rendered into the
same short fact sheet, and the model sees five worked examples (feedback_shots.py) rendered
the same way before the real one, so all it has to do is turn facts into two or three
sentences of advice.

  verdict      from the engine's score gap between the preferred and the played action
  key points   rules comparing the played and preferred actions on the heuristics
               (KO vs no KO, who moves first, damage taken by a switch-in, ...)
The model is told to use only those facts.

    from feedback import add_explanations
    decisions = add_explanations(decisions, tok, model)   # sets "explanation" and "verdict"

    python feedback.py output/turns.jsonl --turn 8          # print the prompt for one turn
"""

import json
import re

SYSTEM_PROMPT = (
    "You are a Pokemon Showdown coach reviewing one decision from a player's Random Battle. "
    "You get a fact sheet: the turn, what the player did, the engine's best action, a verdict, "
    "damage and speed estimates, and key points. Your reply always starts with one sentence "
    "saying the engine's best action was the better choice (or the best choice, if the player "
    "made it). Continue with 1 or 2 sentences to the player, in second person, explaining why "
    "with the key points, and what was wrong with their choice when it differs. Use only "
    "Pokemon, moves and numbers from the fact sheet. Plain prose: no lists, headings or "
    "verdict labels."
)

# Score gap (engine's preferred minus played, both win probabilities) -> verdict.
VERDICTS = ((0.03, "good"), (0.08, "inaccuracy"), (0.15, "mistake"), (float("inf"), "blunder"))

VERDICT_LABELS = {"best": "Best", "good": "Good", "inaccuracy": "Inaccuracy",
                  "mistake": "Mistake", "blunder": "Blunder"}

GEN_KWARGS = dict(max_new_tokens=120, do_sample=False, repetition_penalty=1.05)


def assess(record):
    scores = record.get("action_scores") or {}
    played, best = record.get("played"), record.get("preferred")
    p, b = scores.get(played), scores.get(best)
    gap = round(max(0.0, b - p), 4) if p is not None and b is not None else None
    if played == best:
        verdict = "best"
    elif gap is None:
        verdict = "unknown"
    else:
        verdict = next(label for limit, label in VERDICTS if gap < limit)
    return {"verdict": verdict, "gap": gap, "played_score": p, "best_score": b}


def _names(record):
    return ((record.get("heuristics") or {}).get("names")) or {}


def _name(names, ident):
    if not ident:
        return "?"
    return names.get(ident) or ident.replace("-", " ").title()


def action_phrase(names, action):
    """How an action reads at the start of a sentence: 'switching into Dewgong',
    'playing Dragon Pulse', 'playing Dragon Pulse with Tera'."""
    if action.startswith("switch "):
        return f"switching into {_name(names, action[7:])}"
    if action.endswith("-tera"):
        return f"playing {_name(names, action[:-5])} with Tera"
    return f"playing {_name(names, action)}"


def opening_statement(record):
    """The answer's first sentence, written by code so the model can't get the direction
    wrong: the engine's preferred action was the better (or, if played, the best) choice.
    Empty if the record has no preferred action."""
    best = record.get("preferred")
    if not best:
        return ""
    names = _names(record)
    sentence = action_phrase(names, best)
    played = record.get("played") or ""
    active = _active_name(record)
    if played.startswith("switch ") and not best.startswith("switch ") and active:
        # the engine's move is for the Pokemon that was in, not the one switched to
        sentence = f"staying in with {active} and {sentence}"
    sentence = sentence[0].upper() + sentence[1:]
    if best == played:
        return f"{sentence} was the best choice."
    # name what the player did too, with who did it
    theirs = action_phrase(names, played) if played else ""
    if theirs and not played.startswith("switch ") and active:
        theirs += f" with {active}"
    return f"{sentence} was the better choice than {theirs}." if theirs else f"{sentence} was the better choice."


def _active_name(record):
    board = (record.get("heuristics") or {}).get("board") or {}
    mon = board.get("my_active") or {}
    if not mon.get("species") or board.get("forced_switch"):
        return ""
    return _name(_names(record), mon["species"])


def action_name(names, action, active=""):
    """'switch to Mewtwo', or a move with who uses it: 'Triple Axel with Dewgong'."""
    if action and action.startswith("switch "):
        return f"switch to {_name(names, action[7:])}"
    if action and action.endswith("-tera"):
        name = f"{_name(names, action[:-5])} with Tera"
    else:
        name = _name(names, action)
    return f"{name} with {active}" if active else name


def pct(x, cap=False):
    """0.42 -> '42%'. cap=True (damage) prints anything at or over 100% as '100%+'."""
    if x is None:
        return "?"
    if cap and x >= 1.0:
        return "100%+"
    return f"{int(round(x * 100))}%"


def amt(x):
    """Damage as prose: 'about 45%', or 'over 100%'."""
    return "over 100%" if x is not None and x >= 1.0 else f"about {pct(x)}"


def _ko_phrase(ko):
    return {"guaranteed": "guaranteed KO", "likely": "likely KO", "possible": "possible KO"}.get(ko, "no KO")


def render_facts(record):
    names = _names(record)
    h = record.get("heuristics") or {}
    board, spd, dmg, sw = h.get("board"), h.get("speed"), h.get("damage"), h.get("switches")
    a = assess(record)
    lines = []

    me = (board or {}).get("my_active") or {}
    opp = (board or {}).get("opp_active") or {}
    forced = bool((board or {}).get("forced_switch"))
    head = f"Turn {record.get('turn')}"
    if forced:
        head += f" (forced switch: your {_name(names, me.get('species'))} fainted)"
    if opp:
        mine = "" if forced or not me else f"Your {_name(names, me.get('species'))} ({pct(me.get('hp'))} HP) vs "
        lines.append(f"{head}. {mine}{"foe" if mine else "Foe"} {_name(names, opp.get('species'))} ({pct(opp.get('hp'))} HP).")
    else:
        lines.append(f"{head}.")

    played, best = record.get("played"), record.get("preferred")
    active = "" if forced or not me else _name(names, me.get("species"))
    line = f"You chose: {action_name(names, played, active)}"
    if a["played_score"] is not None:
        line += f" (engine win chance {pct(a['played_score'])})"
    best_txt = action_name(names, best, active)
    if (played or "").startswith("switch ") and best and not best.startswith("switch ") and active:
        best_txt = f"stay in with {active} and use {action_name(names, best)}"
    line += f". Engine best: {best_txt}"
    if a["best_score"] is not None:
        line += f" ({pct(a['best_score'])})"
    lines.append(line + f". Verdict: {a['verdict']}.")

    me_n = _name(names, me.get("species")) if me else "your active"
    opp_n = _name(names, opp.get("species")) if opp else "the foe"
    if spd:
        who = {"me": f"your {me_n} is faster than {opp_n}", "opp": f"the foe's {opp_n} is faster than your {me_n}",
               "tie": f"{me_n} and {opp_n} tie on speed"}[spd["faster"]]
        tr = " (Trick Room)" if spd.get("trick_room") else ""
        lines.append(f"Speed: {who}{tr} ({spd['my_speed']} vs about {spd['opp_speed']}).")

    if dmg:
        lines.append(f"Your {me_n}'s moves:")
        for m in dmg["my_moves"]:
            nm = _name(names, m["move"])
            if m["category"] == "status":
                lines.append(f"- {nm}: status move, no damage")
                continue
            order = {True: "you move first", False: "you move second", None: "speed tie"}[m["moves_first"]]
            eff = m.get("effectiveness")
            tag = " super effective," if eff and eff > 1 else " resisted," if eff is not None and 0 < eff < 1 else " no effect," if eff == 0 else ""
            lines.append(f"- {nm}:{tag} {amt(m['damage'])} damage, {_ko_phrase(m['ko'])}, {order}")
        if dmg["opp_moves"]:
            lines.append(f"{opp_n}'s likely attacks on your {me_n}:")
            for m in dmg["opp_moves"][:3]:
                seen = "seen" if m["revealed"] else "on all its sets" if m["prob"] >= 0.99 else f"on {pct(m['prob'])} of its sets"
                prio = ", priority" if m["priority"] > 0 else ""
                lines.append(f"- {_name(names, m['move'])} ({seen}{prio}): {amt(m['damage'])}, {_ko_phrase(m['ko'])}")

    if sw:
        wanted = [s[7:] for s in (played, best) if s and s.startswith("switch ")] + [sw["safest"]]
        shown = [o for o in sw["options"] if o["species"] in wanted]
        if shown:
            lines.append("Switch options:")
            for o in shown:
                txt = f"- {_name(names, o['species'])} ({pct(o['hp'])} HP): takes {amt(o['worst_incoming'])}"
                if o.get("hazard_damage"):
                    txt += f" plus {pct(o['hazard_damage'])} from hazards"
                if o.get("best_move"):
                    txt += f", hits back with {_name(names, o['best_move'])} for {amt(o['best_damage'])}"
                if o.get("outspeeds"):
                    txt += ", outspeeds"
                if o["species"] == sw["safest"]:
                    txt += " (safest switch)"
                lines.append(txt)

    if board:
        bits = [f"you have {board['my_remaining']} Pokemon left, the foe {board['opp_remaining']}"]
        for who, mon in (("your", me), ("the foe's", opp)):
            if mon and mon.get("status") and mon["status"] != "fnt":
                bits.append(f"{who} active is {mon['status']}")
            if mon and mon.get("boosts"):
                bits.append(f"{who} boosts: " + ", ".join(f"{k} {v:+d}" for k, v in mon["boosts"].items()))
        if board.get("my_side"):
            bits.append("on your side: " + ", ".join(board["my_side"]))
        if board.get("opp_side"):
            bits.append("on the foe's side: " + ", ".join(board["opp_side"]))
        lines.append("Board: " + "; ".join(bits) + ".")

    points = key_points(record)
    if points:
        lines.append("Key points:")
        lines.extend(f"- {p}" for p in points)
    return "\n".join(lines)


def key_points(record):
    names = _names(record)
    h = record.get("heuristics") or {}
    dmg, sw = h.get("damage"), h.get("switches")
    played, best = record.get("played") or "", record.get("preferred") or ""
    opp = _name(names, ((h.get("board") or {}).get("opp_active") or {}).get("species"))
    moves = {m["move"]: m for m in (dmg or {}).get("my_moves", [])}
    switches = {o["species"]: o for o in (sw or {}).get("options", [])}
    s = (dmg or {}).get("summary") or {}
    threat = _name(names, s.get("opp_threat")) if s.get("opp_threat") else None
    me = _active_name(record) or "your active"
    kos = ("guaranteed", "likely")
    out = []

    def ko_first(m):
        return m and m["ko"] in kos and m["moves_first"]

    p_sw, b_sw = played.startswith("switch "), best.startswith("switch ")
    p_mv, b_mv = moves.get(played), moves.get(best)
    p_opt, b_opt = switches.get(played[7:]) if p_sw else None, switches.get(best[7:]) if b_sw else None

    # what the foe threatens this turn
    if threat and s.get("opp_can_ko"):
        when = "before you can act" if s.get("opp_moves_first") else "after you move"
        out.append(f"{opp}'s {threat} can KO your {me} {when} ({amt(s['opp_threat_damage'])}).")
    elif threat and dmg:
        out.append(f"Your {me} is not in KO range: {opp}'s strongest likely hit, {threat}, does {amt(s['opp_threat_damage'])}.")

    if played == best:
        if p_mv and p_mv["category"] != "status":
            pn = f"{me}'s {_name(names, played)}"
            if ko_first(p_mv):
                out.append(f"{pn} KOs {opp} before {opp} can move.")
            elif p_mv["ko"] in kos:
                out.append(f"{pn} KOs {opp}.")
            elif s.get("best_move") == played:
                out.append(f"{pn} is its strongest hit on {opp} ({amt(p_mv['damage'])}).")
        elif p_opt:
            out.append(f"{_name(names, p_opt['species'])} takes only {amt(p_opt['worst_incoming'])} from {opp}'s attacks.")
        return out[:3]

    # move vs move
    if p_mv and b_mv:
        pn, bn = _name(names, played), _name(names, best)
        if b_mv["ko"] in kos and p_mv["ko"] not in kos:
            first = f" before {opp} moves" if b_mv["moves_first"] else ""
            what = "is a status move and does no damage" if p_mv["category"] == "status" else f"only does {amt(p_mv['damage'])}"
            out.append(f"{me}'s {bn} would KO {opp}{first} ({_ko_phrase(b_mv['ko'])}); {pn} {what}.")
        elif b_mv["ko"] == "guaranteed" and p_mv["ko"] in ("likely", "possible"):
            out.append(f"{bn} is a guaranteed KO, while {pn} is only a {_ko_phrase(p_mv['ko'])}.")
        elif b_mv["ko"] in kos and p_mv["ko"] in kos:
            out.append(f"Both {pn} and {bn} KO {opp}; the engine slightly prefers {bn}.")
        elif p_mv["category"] == "status" and b_mv["category"] != "status":
            out.append(f"{me}'s {bn} does {amt(b_mv['damage'])} to {opp}; {pn} is a status move and does no damage.")
        elif b_mv["damage"] > p_mv["damage"] + 0.1:
            out.append(f"{me}'s {bn} does {amt(b_mv['damage'])} to {opp}, more than {pn}'s {amt(p_mv['damage'])}.")
        if p_mv["category"] == "status" and s.get("opp_can_ko"):
            out.append(f"Using {pn} while {opp} can KO your {me} is risky.")

    # stayed in, should have switched
    elif p_mv and b_opt:
        bn, pn = _name(names, b_opt["species"]), _name(names, played)
        safe = f"switching into {bn} takes only {amt(b_opt['worst_incoming'])} from {opp}"
        if p_mv["category"] == "status":
            out.append(f"{me}'s {pn} is a status move and does no damage, while {safe}.")
        elif p_mv["ko"] not in kos:
            out.append(f"{me}'s {pn} does {amt(p_mv['damage'])} to {opp} and doesn't KO, while {safe}.")
        else:
            out.append(safe[0].upper() + safe[1:] + ".")

    # switched, should have attacked
    elif p_opt and b_mv:
        bn = _name(names, best)
        if b_mv["ko"] in kos:
            out.append(f"Staying in with {me} and using {bn} would KO {opp} ({_ko_phrase(b_mv['ko'])}).")
        else:
            out.append(f"Staying in with {me} and using {bn} would do {amt(b_mv['damage'])} to {opp}.")
        out.append(f"Your switch-in {_name(names, p_opt['species'])} takes {amt(p_opt['worst_incoming'])} coming in.")

    # switch vs switch (including forced switches)
    elif p_opt and b_opt:
        pn, bn = _name(names, p_opt["species"]), _name(names, b_opt["species"])
        if abs(b_opt["worst_incoming"] - p_opt["worst_incoming"]) >= 0.05:
            out.append(f"{bn} takes {amt(b_opt['worst_incoming'])} from {opp}'s attacks; {pn} takes {amt(p_opt['worst_incoming'])}.")
        else:
            out.append(f"{bn} and {pn} take similar damage from {opp} ({amt(b_opt['worst_incoming'])}).")
        if b_opt["best_damage"] > p_opt["best_damage"] + 0.1:
            out.append(f"{bn} hits {opp} harder ({amt(b_opt['best_damage'])} vs {amt(p_opt['best_damage'])}).")
        elif b_opt["outspeeds"] and not p_opt["outspeeds"]:
            out.append(f"{bn} outspeeds {opp}; {pn} does not.")

    return out[:3]


def build_messages(record, shots=None):
    """system + 5 (user facts, assistant feedback) pairs + the real user turn."""
    if shots is None:
        from feedback_shots import SHOTS
        shots = SHOTS
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_record, answer in shots:
        messages.append({"role": "user", "content": render_facts(shot_record)})
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": render_facts(record)})
    return messages


def clean_output(text, max_sentences=3):
    text = re.sub(r"[*#`]+", "", text or "").strip()
    text = re.sub(r"^(feedback|coach|answer|verdict)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = [s for s in sentences[:max_sentences] if s]
    if kept and not kept[-1].endswith((".", "!", "?")):
        # drop a sentence cut off by max_new_tokens
        kept = kept[:-1] or [kept[-1] + "."]
    return " ".join(kept)


def status_move_names(record):
    names = _names(record)
    dmg = (record.get("heuristics") or {}).get("damage") or {}
    return [_name(names, m["move"]) for m in dmg.get("my_moves", []) if m["category"] == "status"]


def drop_status_damage_claims(text, status_names):
    """Remove sentences that say a status move does damage ('Aurora Veil does about 66%
    damage'). Small models copy numbers onto the wrong move; status moves never do damage."""
    if not text or not status_names:
        return text
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        bad = False
        for nm in status_names:
            if nm in sentence and re.search(
                    rf"{re.escape(nm)}('s)?\b[^.!?]*?\b(do|does|did|deal|deals|hits?|would do)\b[^.!?]*?(\d+%|damage)",
                    sentence) or re.search(rf"{re.escape(nm)}'s (about )?\d+%", sentence):
                bad = True
        if not bad:
            kept.append(sentence)
    return " ".join(kept)


def generate(tok, model, message_lists, batch_size=4, prefills=None, **gen_kwargs):
    """Greedy-decode a reply for each message list, batched with left padding. prefills[i],
    if given, is placed at the start of reply i and the model continues from it (the
    returned text is only the continuation)."""
    import torch

    kwargs = {**GEN_KWARGS, **gen_kwargs}
    if not kwargs.get("do_sample"):
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    old_side, tok.padding_side = tok.padding_side, "left"
    outputs = []
    try:
        for i in range(0, len(message_lists), batch_size):
            prompts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                       + (prefills[i + j] if prefills else "")
                       for j, m in enumerate(message_lists[i:i + batch_size])]
            inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, pad_token_id=pad_id, **kwargs)
            new = out[:, inputs["input_ids"].shape[-1]:]
            outputs.extend(tok.batch_decode(new, skip_special_tokens=True))
    finally:
        tok.padding_side = old_side
    return outputs


def generate_with_prefix(tok, model, prefix_messages, user_contents, prefills=None, **gen_kwargs):
    """Greedy-decode a reply for each user message, all sharing prefix_messages (system
    prompt + 5 shots). The prefix is run through the model once and its KV cache copied
    into every turn, so each turn only processes its own fact sheet. Same prompt, same
    greedy output as generate(); just no repeated work on the ~1.7k shared tokens.

    Returns None if the prefix can't be split off cleanly (different chat template or
    tokenization across the boundary); the caller then falls back to generate().
    prefills works as in generate()."""
    import copy
    import inspect

    import torch
    from transformers import DynamicCache

    kwargs = {**GEN_KWARGS, **gen_kwargs}
    if not kwargs.get("do_sample"):
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    prefix_text = tok.apply_chat_template(prefix_messages, tokenize=False)
    prefix_ids = tok(prefix_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    n = prefix_ids.shape[-1]

    full_ids = []
    for i, content in enumerate(user_contents):
        msgs = prefix_messages + [{"role": "user", "content": content}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        text += prefills[i] if prefills else ""
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if not text.startswith(prefix_text) or not torch.equal(ids[0, :n], prefix_ids[0]):
            return None
        full_ids.append(ids)

    # transformers renamed past_key_values -> cache (requirements pin 5.27.1, which takes
    # `cache`); use whichever this version's model accepts
    params = inspect.signature(model.forward).parameters
    cache_arg = "cache" if "cache" in params else "past_key_values"

    prefix_cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=prefix_ids.to(model.device), use_cache=True, **{cache_arg: prefix_cache})

    outputs = []
    for ids in full_ids:
        ids = ids.to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 pad_token_id=pad_id,
                                 **{cache_arg: copy.deepcopy(prefix_cache)}, **kwargs)
        outputs.append(tok.decode(out[0, ids.shape[-1]:], skip_special_tokens=True))
    return outputs


def add_explanations(decisions, tok=None, model=None, batch_size=4, use_prefix_cache=True,
                     remote=None, **gen_kwargs):
    """Set "explanation", "verdict", "label" (the verdict as the side panel shows it) and
    "feedback_check" on every decision (in place) and return the list.

    remote: a feedback_remote.RemoteBackend (Ollama, Colab, ...) instead of tok/model.
    use_prefix_cache (local only, default): process the system prompt + 5 shots once and reuse
    it for every turn. Set False to send each full prompt separately, batched by batch_size."""
    messages = [build_messages(d) for d in decisions]
    openers = [opening_statement(d) for d in decisions]
    texts = None
    if remote is not None:
        try:
            texts = remote.generate(messages, prefills=openers, **gen_kwargs)
        # server down: still give the code-written text
        except Exception as exc: 
            print(f"[feedback] {remote} failed ({exc}); using the key points only")
            texts = [""] * len(messages)
    elif use_prefix_cache and messages:
        try:
            texts = generate_with_prefix(tok, model, messages[0][:-1],
                                         [m[-1]["content"] for m in messages],
                                         prefills=openers, **gen_kwargs)
        except Exception as exc:  
            print(f"[feedback] prefix cache unavailable ({exc}); generating without it")
    if texts is None:
        texts = generate(tok, model, messages, batch_size=batch_size, prefills=openers, **gen_kwargs)
    n_dropped = n_fallback = 0
    for d, opener, text in zip(decisions, openers, texts):
        d["verdict"] = assess(d)["verdict"]
        if d["verdict"] in VERDICT_LABELS:
            d["label"] = VERDICT_LABELS[d["verdict"]]
        body, check = checked_body(d, text)
        n_dropped += len(check["dropped"])
        n_fallback += check["fallback"]
        d["feedback_check"] = check
        explanation = " ".join(t for t in (opener, body) if t)
        d["explanation"] = explanation or "No feedback generated for this turn."
    if decisions:
        print(f"[feedback] {len(decisions)} turns: {n_dropped} generated sentences dropped by the "
              f"fact check, {n_fallback} turns fell back to the key points")
    return decisions


def checked_body(record, text):
    """Clean the model's continuation, drop sentences that contradict the facts
    (feedback_check), and fall back to the code-written key points if nothing is left.
    Returns (body, {"dropped": [{"sentence", "reasons"}], "fallback": bool})."""
    from feedback_check import check_explanation

    body = clean_output(text)
    body, dropped = check_explanation(body, record, foreign_mons=_foreign_mons(record))
    body = drop_status_damage_claims(body, status_move_names(record))
    fallback = False
    if not body.strip():
        body = " ".join(key_points(record)[-2:])
        fallback = bool(body)
    return body, {"dropped": [{"sentence": s, "reasons": r} for s, r in dropped],
                  "fallback": fallback}


def _foreign_mons(record):
    """Pokemon that only appear in the five examples: if the model names one, it copied."""
    from feedback_shots import SHOTS
    here = set(_names(record).values())
    out = set()
    for shot, _ in SHOTS:
        brd = shot["heuristics"]["board"]
        ids = [brd["my_active"]["species"], brd["opp_active"]["species"]]
        ids += [o["species"] for o in (shot["heuristics"]["switches"] or {}).get("options", [])]
        out |= {shot["heuristics"]["names"][i] for i in ids}
    return out - here


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Print the 5-shot prompt for one turn of a turns.jsonl.")
    ap.add_argument("jsonl")
    ap.add_argument("--turn", type=int, required=True)
    ap.add_argument("--facts-only", action="store_true", help="print just the fact sheet")
    args = ap.parse_args()
    with open(args.jsonl, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    record = next(r for r in records if r["turn"] == args.turn)
    if args.facts_only:
        print(render_facts(record))
        return
    for m in build_messages(record):
        print(f"--- {m['role']} ---\n{m['content']}\n")


if __name__ == "__main__":
    main()
