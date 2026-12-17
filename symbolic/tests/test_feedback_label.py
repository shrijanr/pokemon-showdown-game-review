#!/usr/bin/env python3

"""The verdict reaches the side panel as each decision's "label"."""

from feedback import VERDICT_LABELS, add_explanations, assess
from feedback_remote import RemoteBackend
from feedback_shots import SHOTS


def test_label_is_the_verdict():
    records = [dict(r) for r, _ in SHOTS]
    # unreachable model server: still labelled (the verdict doesn't depend on generation)
    add_explanations(records, remote=RemoteBackend(url="http://127.0.0.1:9", timeout=2))
    assert sorted(r["label"] for r in records) == sorted(VERDICT_LABELS.values())
    for r in records:
        assert r["label"] == VERDICT_LABELS[assess(r)["verdict"]]


def test_unknown_verdict_keeps_the_panel_default():
    rec = {"turn": 1, "played": "a", "preferred": "b", "action_scores": {}}
    add_explanations([rec], remote=RemoteBackend(url="http://127.0.0.1:9", timeout=2))
    assert "label" not in rec
