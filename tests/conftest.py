"""A fake Ollama HTTP server for CLI, preflight, and runner tests."""

from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from lab import config, model


def pinned_weights() -> dict[str, tuple[str, ...]]:
    """Tag -> weights pinned in the repository's model.toml files."""
    return {c.tag: c.weights for name in model.families()
            for c in model.load(name).candidates.values() if c.weights}


PINNED = pinned_weights()


@pytest.fixture(autouse=True)
def no_local_config(monkeypatch):
    """Tests must not depend on this machine's lab.local.toml or hostname."""
    monkeypatch.setattr(config, "FILE", "lab.local.test.toml")
    monkeypatch.setattr(config.platform, "node", lambda: "Hercules")


class FakeOllama:
    def __init__(self):
        self.models = {}  # tag -> {"digest":..., "show": {...}}
        self.loaded = []
        self.requests = []  # (endpoint, payload)
        self.reply = lambda endpoint, payload: None  # override per test

    def add(self, tag, capabilities=("completion", "tools"), weights=None, **show):
        """weights: blob digests behind the tag (default: its repository pin, else one per tag)."""
        weights = weights or PINNED.get(tag) or (f"sha256:{sha256(tag.encode()).hexdigest()}",)
        modelfile = "".join(f"FROM /root/.ollama/models/blobs/{w.replace(':', '-')}\n" for w in weights)
        self.models[tag] = {"digest": f"sha256-{abs(hash(tag)):x}",
                            "show": {"capabilities": list(capabilities), "details": {},
                                     "modelfile": modelfile, **show}}

    def derive(self, tag, base):
        """Install tag as `ollama create` does FROM an installed base: same blobs, new manifest."""
        self.models[tag] = {"digest": f"sha256-{abs(hash(tag)):x}", "show": dict(self.models[base]["show"])}

    def handle(self, endpoint, payload):
        self.requests.append((endpoint, payload))
        if endpoint == "version":
            return {"version": "0.0.0-fake"}
        if endpoint == "tags":
            return {"models": [{"name": t, "model": t, "digest": m["digest"], "size": 1}
                               for t, m in self.models.items()]}
        if endpoint == "show":
            model = self.models.get(payload["model"])
            return model["show"] if model else (404, {"error": f"model '{payload['model']}' not found"})
        if endpoint == "ps":
            return {"models": [{"name": t, "model": t, "digest": self.models[t]["digest"],
                                "size": 10, "size_vram": 10, "context_length": c}
                               for t, c in self.loaded]}
        if endpoint in ("generate", "chat"):
            tag = payload["model"]
            if tag not in self.models:
                return 404, {"error": "model not found"}
            if payload.get("keep_alive") == 0:
                self.loaded = [(t, c) for t, c in self.loaded if t != tag]
                return {"done": True, "response": ""}
            custom = self.reply(endpoint, payload)
            if isinstance(custom, tuple):
                return custom
            ctx = payload.get("options", {}).get("num_ctx", 2048)
            self.loaded = [(t, c) for t, c in self.loaded if t != tag] + [(tag, ctx)]
            body = custom or {}
            base = {"done": True, "done_reason": "stop", "prompt_eval_count": 100,
                    "prompt_eval_duration": 10**8, "eval_count": 50, "eval_duration": 10**9,
                    "load_duration": 10**8, "total_duration": 2 * 10**9}
            if endpoint == "chat":
                return {**base, "message": {"role": "assistant", "content": "{}"}, **body}
            return {**base, "response": "{}", **body}
        if endpoint == "/v1/systemone":
            tag = payload["model"]
            if "decision" not in self.models.get(tag, {"show": {"capabilities": []}})["show"]["capabilities"]:
                return 400, {"error": f"{tag} does not support decisions"}
            custom = self.reply(endpoint, payload)
            if isinstance(custom, tuple):
                return custom
            self.loaded = [(t, c) for t, c in self.loaded if t != tag] + [(tag, 4096)]
            return {"model": tag, "usage": {"input_tokens": 180, "output_tokens": 0}, **(custom or {"answers": {}})}
        return 404, {"error": "unknown endpoint"}


@pytest.fixture
def fake_ollama(monkeypatch):
    fake = FakeOllama()

    class Handler(BaseHTTPRequestHandler):
        def _respond(self, payload):
            result = fake.handle(self.path.removeprefix("/api/"), payload)
            status, body = result if isinstance(result, tuple) else (200, result)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._respond(None)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            self._respond(json.loads(self.rfile.read(length) or b"null"))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("LAB_OLLAMA_URL", fake.url)
    yield fake
    server.shutdown()
