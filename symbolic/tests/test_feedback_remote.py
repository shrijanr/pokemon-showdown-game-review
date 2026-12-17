#!/usr/bin/env python3

"""The remote feedback backend (src/feedback_remote.py) against a stand-in model server."""

import http.server
import json
import threading

import pytest

from feedback import add_explanations, opening_statement
from feedback_remote import RemoteBackend, qwen_prompt
from feedback_shots import SHOTS

REPLY = " That was the better move."


class _FakeServer(http.server.BaseHTTPRequestHandler):
    """Ollama's /api/generate and an OpenAI-style /v1/completions; records every request."""
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, dict(self.headers), body))
        if self.path == "/api/generate":
            out = {"response": REPLY, "done": True}
        elif self.path == "/v1/completions":
            out = {"choices": [{"text": REPLY}]}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    _FakeServer.seen = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_qwen_prompt_format():
    text = qwen_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], "Go.")
    assert text == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\nGo."


def test_ollama_request(server):
    records = [dict(r) for r, _ in SHOTS[:2]]
    backend = RemoteBackend(url=server, model="qwen2.5:1.5b-instruct", api_key="k")
    add_explanations(records, remote=backend, max_new_tokens=80)
    assert len(_FakeServer.seen) == 2
    path, headers, body = _FakeServer.seen[1]
    assert path == "/api/generate" and headers["Authorization"] == "Bearer k"
    assert body["raw"] is True and body["stream"] is False and body["model"] == "qwen2.5:1.5b-instruct"
    assert body["options"]["temperature"] == 0 and body["options"]["num_predict"] == 80
    assert body["prompt"].endswith("<|im_start|>assistant\n" + opening_statement(records[1]))
    assert body["prompt"].count("<|im_start|>user") == 6          # 5 shots + the turn
    assert records[1]["explanation"] == opening_statement(records[1]) + REPLY


def test_openai_kind(server):
    backend = RemoteBackend(url=server + "/v1", model="m", kind="openai")
    assert backend.complete("hi", max_new_tokens=5) == REPLY
    path, headers, body = _FakeServer.seen[0]
    assert path == "/v1/completions" and body["max_tokens"] == 5 and "Authorization" not in headers


def test_server_down_falls_back_to_key_points():
    records = [dict(SHOTS[2][0])]
    add_explanations(records, remote=RemoteBackend(url="http://127.0.0.1:9", timeout=2))
    text = records[0]["explanation"]
    assert text.startswith(opening_statement(records[0]))
    assert records[0]["feedback_check"]["fallback"] is True


def test_from_env(monkeypatch):
    monkeypatch.delenv("FEEDBACK_BACKEND", raising=False)
    assert RemoteBackend.from_env() is None
    monkeypatch.setenv("FEEDBACK_BACKEND", "remote")
    monkeypatch.setenv("FEEDBACK_API_URL", "https://x.trycloudflare.com/")
    b = RemoteBackend.from_env()
    assert b.url == "https://x.trycloudflare.com" and b.kind == "ollama" and b.model == "qwen2.5:1.5b-instruct"
