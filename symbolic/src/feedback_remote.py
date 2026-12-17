"""Send the feedback prompts to a model server instead of running Qwen in this process.

Pick it in symbolic/.env; nothing else changes (same prompt, same opening sentence, same
fact check):

    FEEDBACK_BACKEND=remote
    FEEDBACK_API_URL=http://localhost:11434          # Ollama on this machine (default)
    FEEDBACK_API_MODEL=qwen2.5:1.5b-instruct         # any Qwen2.5-Instruct the server has
    FEEDBACK_API_KIND=ollama                         # or "openai" for /v1/completions servers
    FEEDBACK_API_KEY=...                             # only if the server wants one (Colab proxy)

Ollama runs quantized models built for CPUs (`ollama pull qwen2.5:1.5b-instruct`, ~1 GB) and
reuses the shared start of consecutive prompts on its own. The same settings point at the
Colab notebook in symbolic/colab/ (FEEDBACK_API_URL = the tunnel URL it prints), or at any
server with an OpenAI-style /v1/completions endpoint (vLLM, llama.cpp; FEEDBACK_API_KIND=openai).

The prompt goes over already formatted in Qwen's chat format (Ollama "raw" mode / a plain
completion) so the code-written opening sentence can be placed at the start of the answer, as
the local path does.
"""

import json
import os
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:1.5b-instruct"
STOP = ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]


def qwen_prompt(messages, prefill=""):
    """Qwen2.5's chat format, ending inside the assistant turn so the model continues prefill."""
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return f"{text}<|im_start|>assistant\n{prefill}"


class RemoteBackend:
    def __init__(self, url=DEFAULT_URL, model=DEFAULT_MODEL, kind="ollama", api_key=None,
                 timeout=180):
        if kind not in ("ollama", "openai"):
            raise ValueError(f"FEEDBACK_API_KIND must be 'ollama' or 'openai', not {kind!r}")
        self.url, self.model, self.kind = url.rstrip("/"), model, kind
        self.api_key, self.timeout = api_key, timeout

    @classmethod
    def from_env(cls):
        """The backend .env asks for, or None for the local transformers model."""
        if (os.getenv("FEEDBACK_BACKEND") or "local").strip().lower() != "remote":
            return None
        return cls(url=os.getenv("FEEDBACK_API_URL") or DEFAULT_URL,
                   model=os.getenv("FEEDBACK_API_MODEL") or DEFAULT_MODEL,
                   kind=(os.getenv("FEEDBACK_API_KIND") or "ollama").strip().lower(),
                   api_key=os.getenv("FEEDBACK_API_KEY") or None)

    def __repr__(self):
        return f"RemoteBackend({self.kind}, {self.url}, {self.model})"

    def complete(self, prompt, max_new_tokens=120, repetition_penalty=1.05, **_):
        """Greedy continuation of a raw prompt."""
        if self.kind == "ollama":
            body = {"model": self.model, "prompt": prompt, "raw": True, "stream": False,
                    "keep_alive": "30m",
                    "options": {"temperature": 0, "num_predict": max_new_tokens,
                                "repeat_penalty": repetition_penalty, "stop": STOP}}
            return self._post("/api/generate", body).get("response", "")
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_new_tokens,
                "temperature": 0, "stop": STOP, "repetition_penalty": repetition_penalty}
        choices = self._post("/completions", body).get("choices") or [{}]
        return choices[0].get("text", "")

    def generate(self, message_lists, prefills=None, **gen_kwargs):
        """One reply per message list (continuations of prefills[i]), like feedback.generate."""
        kw = {k: v for k, v in gen_kwargs.items() if k in ("max_new_tokens", "repetition_penalty")}
        out = []
        for i, messages in enumerate(message_lists):
            prompt = qwen_prompt(messages, prefills[i] if prefills else "")
            out.append(self.complete(prompt, **kw))
        return out

    def _post(self, path, body):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise RuntimeError(f"{self.url}{path} answered {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"can't reach the feedback model at {self.url} ({exc.reason}). "
                               "Is Ollama running / is the Colab tunnel URL current?") from exc
