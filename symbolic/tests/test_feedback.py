#!/usr/bin/env python3

"""The 5-shot feedback prompt (src/feedback.py). No model download: generation runs against a
fake tokenizer/model, so these check the prompt and the plumbing, not Qwen's prose."""

import json
from pathlib import Path

import pytest

from feedback import (add_explanations, assess, build_messages, clean_output, key_points,
                      opening_statement, render_facts)
from feedback_shots import SHOTS

ROOT = Path(__file__).resolve().parent.parent
CACHED = ROOT / "examples" / "turns.jsonl"


def _cached():
    with open(CACHED, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_five_shots_one_per_verdict():
    assert len(SHOTS) == 5
    assert sorted(assess(r)["verdict"] for r, _ in SHOTS) == sorted(
        ["best", "good", "inaccuracy", "mistake", "blunder"])


def test_prompt_shape():
    record = SHOTS[0][0]
    msgs = build_messages(record)
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 5 + ["user"]
    assert msgs[-1]["content"] == render_facts(record)


@pytest.mark.parametrize("i", range(5))
def test_shot_answers_only_name_what_their_facts_show(i):
    record, answer = SHOTS[i]
    facts = render_facts(record)
    for display in record["heuristics"]["names"].values():
        if display in answer:
            assert display in facts, f"shot {i + 1} answer mentions {display}, facts don't"
    assert key_points(record), f"shot {i + 1} has no key points"


def test_opening_statement():
    names = {"dewgong": "Dewgong", "mewtwo": "Mewtwo", "dragonpulse": "Dragon Pulse",
             "calmmind": "Calm Mind", "tripleaxel": "Triple Axel"}

    def rec(played, best, active="dewgong"):
        return {"played": played, "preferred": best, "heuristics": {
            "names": names, "board": {"my_active": {"species": active}, "forced_switch": False}}}

    assert opening_statement(rec("switch mewtwo", "switch dewgong", None)) \
        == "Switching into Dewgong was the better choice than switching into Mewtwo."
    assert opening_statement(rec("tripleaxel", "switch mewtwo")) \
        == "Switching into Mewtwo was the better choice than playing Triple Axel with Dewgong."
    assert opening_statement(rec("calmmind", "dragonpulse")) \
        == "Playing Dragon Pulse was the better choice than playing Calm Mind with Dewgong."
    assert opening_statement(rec("dragonpulse", "dragonpulse")) == "Playing Dragon Pulse was the best choice."
    assert opening_statement(rec("calmmind", "dragonpulse-tera")).startswith(
        "Playing Dragon Pulse with Tera was the better choice")
    assert opening_statement({"played": "a"}) == ""


def test_move_suggested_after_a_switch_names_who_stays_in():
    """Played a switch, engine preferred a move: the move is for the Pokemon that was in."""
    record = SHOTS[3][0]                        # Great Tusk switched to Corviknight
    assert opening_statement(record) == ("Staying in with Great Tusk and playing Headlong Rush "
                                         "was the better choice than switching into Corviknight.")
    facts = render_facts(record)
    assert "Engine best: stay in with Great Tusk and use Headlong Rush" in facts
    assert "Your Great Tusk's moves:" in facts


def test_status_moves_never_get_damage():
    from feedback import drop_status_damage_claims
    record = SHOTS[1][0]                        # played Calm Mind
    assert "Calm Mind: status move, no damage" in render_facts(record)
    assert not any("Calm Mind's" in p for p in key_points(record))
    text = ("Blizzard is a guaranteed KO. Aurora Veil does about 66% damage, more than "
            "Blizzard's about 66%. Using Aurora Veil while Palossand can KO you is risky.")
    assert drop_status_damage_claims(text, ["Aurora Veil"]) == \
        "Blizzard is a guaranteed KO. Using Aurora Veil while Palossand can KO you is risky."


def test_shot_answers_start_with_opening_statement():
    for record, answer in SHOTS:
        assert answer.startswith(opening_statement(record) + " ")


def test_verdict_thresholds():
    def rec(p, b):
        return {"played": "a", "preferred": "b", "action_scores": {"a": p, "b": b}}
    assert assess({"played": "a", "preferred": "a", "action_scores": {"a": 0.5}})["verdict"] == "best"
    assert assess(rec(0.50, 0.52))["verdict"] == "good"
    assert assess(rec(0.50, 0.55))["verdict"] == "inaccuracy"
    assert assess(rec(0.50, 0.60))["verdict"] == "mistake"
    assert assess(rec(0.50, 0.70))["verdict"] == "blunder"


def test_record_without_heuristics_still_renders():
    facts = render_facts({"turn": 3, "played": "switch houndstone", "preferred": "dragonpulse",
                          "action_scores": {"switch houndstone": 0.8, "dragonpulse": 0.9}})
    assert "switch to Houndstone" in facts and "Dragonpulse" in facts and "mistake" in facts


@pytest.mark.skipif(not CACHED.exists(), reason="needs examples/turns.jsonl")
def test_every_cached_turn_renders_with_heuristics():
    records = _cached()
    assert records and all("heuristics" in r for r in records)
    for r in records:
        facts = render_facts(r)
        assert facts.startswith(f"Turn {r['turn']}")
        assert "Verdict:" in facts


@pytest.mark.skipif(not CACHED.exists(), reason="needs examples/turns.jsonl")
def test_cached_key_points_spot_checks():
    by_turn = {}
    for r in _cached():
        by_turn.setdefault(r["turn"], r)          # the turn's move, not a later forced switch
    t8 = " ".join(key_points(by_turn[8]))         # Calm Mind over a Dragon Pulse KO
    assert "Dragon Pulse would KO Pyroar" in t8
    t22 = " ".join(key_points(by_turn[22]))       # Nasty Plot at 16% into a faster U-turn
    assert "can KO your Girafarig" in t22 and "risky" in t22


def test_clean_output():
    assert clean_output("**Feedback:** Good move.  It KOs.") == "Good move. It KOs."
    assert clean_output("One. Two. Three. Four.") == "One. Two. Three."
    assert clean_output("Good move. Dragon Pulse would") == "Good move."


# --- generation plumbing with a fake model -------------------------------------------------

class _Enc(dict):
    def to(self, device):
        return self


class _FakeTok:
    pad_token_id = 0
    eos_token_id = 0
    padding_side = "right"

    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return "\n".join(m["content"] for m in messages)

    def __call__(self, prompts, return_tensors, padding):
        import torch
        assert self.padding_side == "left"
        self.prompts.extend(prompts)
        return _Enc(input_ids=torch.ones((len(prompts), 5), dtype=torch.long),
                    attention_mask=torch.ones((len(prompts), 5), dtype=torch.long))

    def batch_decode(self, ids, skip_special_tokens):
        return ["You missed the KO. Dragon Pulse was better."] * len(ids)


class _FakeModel:
    device = "cpu"

    def generate(self, input_ids, attention_mask, pad_token_id, **kw):
        import torch
        assert kw["do_sample"] is False
        return torch.cat([input_ids, torch.zeros((input_ids.shape[0], 3), dtype=torch.long)], 1)


def test_add_explanations_sets_fields():
    pytest.importorskip("torch")
    decisions = [dict(r) for r, _ in SHOTS[:3]]
    tok = _FakeTok()
    out = add_explanations(decisions, tok, _FakeModel(), batch_size=2)
    assert out is decisions and len(tok.prompts) == 3
    assert tok.padding_side == "right"            # restored
    for d in out:   # the fake reply names nothing in these turns, so it passes the fact check
        assert d["explanation"] == opening_statement(d) + " You missed the KO. Dragon Pulse was better."
        assert d["feedback_check"] == {"dropped": [], "fallback": False}
        assert d["verdict"] == assess(d)["verdict"]


# --- prefix cache: same output as the uncached path, on a tiny local Qwen2 ----------------

_QWEN_TEMPLATE = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def tiny_qwen(texts, hidden=64, layers=2):
    """Random-weight Qwen2 + a BPE tokenizer trained on `texts`, with Qwen's chat format.
    No download; outputs are gibberish but deterministic, which is all the test needs."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    import torch

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    bpe = Tokenizer(models.BPE(unk_token=None))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=800, special_tokens=specials,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import decoders
    bpe.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>", additional_special_tokens=specials[1:])
    tok.chat_template = _QWEN_TEMPLATE
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=hidden, intermediate_size=hidden * 2,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=8192, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id)
    return tok, Qwen2ForCausalLM(cfg).eval()


def test_prefix_cache_matches_uncached():
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from feedback import generate, generate_with_prefix

    records = [r for r, _ in SHOTS[:3]]
    msgs = [build_messages(r) for r in records]
    tok, model = tiny_qwen([m["content"] for ms in msgs for m in ms])
    kw = dict(max_new_tokens=20, repetition_penalty=1.0)
    openers = [opening_statement(r) for r in records]
    cached = generate_with_prefix(tok, model, msgs[0][:-1], [m[-1]["content"] for m in msgs],
                                  prefills=openers, **kw)
    assert cached is not None, "prefix didn't split cleanly"
    plain = generate(tok, model, msgs, batch_size=1, prefills=openers, **kw)
    assert cached == plain