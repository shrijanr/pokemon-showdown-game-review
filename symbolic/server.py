#!/usr/bin/env python3
"""local HTTP bridge connecting the Chrome extension to symbolic/src/turns.py.

Usage:
    python symbolic/server.py [--host 127.0.0.1] [--port 8765]

Endpoints:
    GET  /health               -> {"ok": true, "has_engine": bool, "has_ppo": bool, "has_mcts": bool}
    GET  /examples/game1.html  -> serves symbolic/examples/game1.html for side-by-side sync
    POST /api/example          -> returns parsed decisions from turns.py / symbolic/examples/turns.jsonl
    POST /api/review           -> runs turns.py when PPO (poke-env + checkpoint) or poke-engine + team_sheet are available
"""

import argparse
import importlib.util
import json
import mimetypes
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SYMBOLIC_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = SYMBOLIC_DIR / "examples"
TURNS_SCRIPT = SYMBOLIC_DIR / "src" / "turns.py"
GAME1_HTML = EXAMPLES_DIR / "game1.html"
GAME1_TEAM = EXAMPLES_DIR / "game1_p1_team.txt"
GAME1_TURNS_JSONL = EXAMPLES_DIR / "turns.jsonl"
PPO_MODEL_PATH = SYMBOLIC_DIR / "models" / "ppo_randbats.zip"

sys.path.insert(0, str(SYMBOLIC_DIR / "src"))
from paths import output_path

def ppo_available() -> bool:
    return (
        importlib.util.find_spec("poke_env") is not None
        and importlib.util.find_spec("stable_baselines3") is not None
        and importlib.util.find_spec("torch") is not None
        and PPO_MODEL_PATH.is_file()
    )


def mcts_available() -> bool:
    return (
        importlib.util.find_spec("poke_env") is not None
        and importlib.util.find_spec("poke_engine") is not None
    )


def engine_available() -> bool:
    return ppo_available() or mcts_available()


def parse_jsonl_records(text: str) -> list[dict]:
    records = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line:
            records.append(json.loads(line))
    return records


def run_turns_py(replay_arg: str, team_arg: str) -> list[dict]:
    out_name = "turns.jsonl"
    proc = subprocess.run(
        [sys.executable, str(TURNS_SCRIPT), replay_arg, team_arg],
        cwd=SYMBOLIC_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    jsonl_path = SYMBOLIC_DIR / output_path(out_name)
    try:
        if proc.returncode != 0 or not jsonl_path.exists():
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"turns.py failed (exit {proc.returncode}): {detail[:400]}")
        return parse_jsonl_records(jsonl_path.read_text(encoding="utf-8"))
    finally:
        jsonl_path.unlink(missing_ok=True)


class SymbolicBridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]

        if path == "/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "has_engine": engine_available(),
                    "has_ppo": ppo_available(),
                    "has_mcts": mcts_available(),
                },
            )
            return

        if path.startswith("/examples/"):
            rel = path[len("/examples/"):].lstrip("/")
            candidate = (EXAMPLES_DIR / rel).resolve()
            if (
                EXAMPLES_DIR.resolve() not in candidate.parents
                and candidate != EXAMPLES_DIR.resolve()
            ) or not candidate.is_file():
                self._send_json(404, {"error": "Example file not found."})
                return

            content = candidate.read_bytes()
            mime, _ = mimetypes.guess_type(str(candidate))
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        self._send_json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON request body."})
            return

        if path == "/api/example":
            run_live = bool(body.get("run_live"))
            if run_live and engine_available():
                try:
                    decisions = run_turns_py(str(GAME1_HTML), str(GAME1_TEAM))
                    mode = "live_turns_py"
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return
            else:
                if not GAME1_TURNS_JSONL.is_file():
                    self._send_json(404, {"error": "symbolic/examples/turns.jsonl not found."})
                    return
                decisions = parse_jsonl_records(GAME1_TURNS_JSONL.read_text(encoding="utf-8"))
                mode = "cached_jsonl"

            self._send_json(
                200,
                {
                    "status": "ok",
                    "mode": mode,
                    "replayId": "gen9randombattle-0000000000",
                    "player": "p1",
                    "players": ["Alice", "Bob"],
                    "warnings": [
                        f"Loaded via symbolic/server.py ({mode} — Alice, Game 1)."
                    ],
                    "decisions": decisions,
                },
            )
            return

        if path == "/api/review":
            replay_id = str(body.get("replay_id") or "")
            replay_url = str(body.get("replay_url") or "")
            player = str(body.get("player") or "p1")
            team_sheet = body.get("team_sheet")

            if replay_id == "gen9randombattle-0000000000":
                decisions = parse_jsonl_records(GAME1_TURNS_JSONL.read_text(encoding="utf-8"))
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "mode": "cached_jsonl",
                        "replayId": replay_id,
                        "player": "p1",
                        "players": ["Alice", "Bob"],
                        "warnings": ["Loaded Game 1 symbolic evaluation (Alice)."],
                        "decisions": decisions,
                    },
                )
                return

            if not engine_available():
                self._send_json(
                    501,
                    {
                        "error": "Neither PPO (poke-env + stable-baselines3 + torch + models/ppo_randbats.zip) nor poke-engine is available in this Python environment."
                    },
                )
                return

            if not replay_url or not team_sheet:
                self._send_json(
                    400,
                    {
                        "error": "Running turns.py on a live replay requires both replay_url and team_sheet."
                    },
                )
                return

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", encoding="utf-8", delete=True
            ) as team_file:
                team_file.write(str(team_sheet))
                team_file.flush()
                try:
                    decisions = run_turns_py(replay_url, team_file.name)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return

            self._send_json(
                200,
                {
                    "status": "ok",
                    "mode": "live_turns_py",
                    "replayId": replay_id,
                    "player": player,
                    "decisions": decisions,
                },
            )
            return

        self._send_json(404, {"error": "Not found."})


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HTTP bridge for symbolic/src/turns.py")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), SymbolicBridgeHandler)
    print(
        f"Serving symbolic bridge on http://{args.host}:{args.port} "
        f"(engine={engine_available()}, ppo={ppo_available()}, mcts={mcts_available()})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
