"""Minimal client for Ollama's HTTP API."""

from __future__ import annotations

from http.client import HTTPException
import json
import os
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_URL = "http://127.0.0.1:11434"
INSPECT_TIMEOUT = 10


class OllamaError(RuntimeError):
    pass


def check_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or any(
        (parts.username, parts.password, parts.query, parts.fragment, parts.path.rstrip("/"))
    ):
        raise ValueError("the Ollama URL must be a plain http(s) origin without credentials or a path")
    return url.rstrip("/")


class Ollama:
    def __init__(self, url: str | None = None, timeout: float = 7200):
        self.url = check_url(url or os.environ.get("LAB_OLLAMA_URL", DEFAULT_URL))
        self.timeout = timeout

    @property
    def is_local(self) -> bool:
        return urlsplit(self.url).hostname in ("127.0.0.1", "::1", "localhost")

    def call(self, endpoint: str, payload: dict | None = None, timeout: float | None = None,
             root: str = "/api/") -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        query = Request(f"{self.url}{root}{endpoint}", data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(query, timeout=timeout or INSPECT_TIMEOUT) as response:
                result = json.load(response)
        except HTTPError as error:
            with error:
                details = error.read(4096).decode(errors="replace")
            raise OllamaError(f"{root}{endpoint}: HTTP {error.code}: {details}") from error
        except (OSError, URLError, HTTPException, ValueError) as error:
            raise OllamaError(f"{root}{endpoint}: {error}") from error
        if not isinstance(result, dict):
            raise OllamaError(f"{root}{endpoint}: expected a JSON object")
        if result.get("error"):
            raise OllamaError(f"{root}{endpoint}: {result['error']}")
        return result

    def version(self) -> str:
        return self.call("version")["version"]

    def tags(self) -> dict[str, dict]:
        """Installed models keyed by lower-cased name."""
        return {item["name"].casefold(): item for item in self.call("tags")["models"]}

    def show(self, model: str) -> dict:
        return self.call("show", {"model": model})

    def running(self) -> list[dict]:
        return self.call("ps")["models"]

    def infer(self, endpoint: str, model: str, payload: dict, think=None, keep_alive="10m") -> dict:
        body = {**payload, "model": model, "stream": False, "keep_alive": keep_alive}
        if think is not None:
            body["think"] = think
        response = self.call(endpoint, body, timeout=self.timeout)
        field, kind = ("message", dict) if endpoint == "chat" else ("response", str)
        if response.get("done") is not True or not isinstance(response.get(field), kind):
            raise OllamaError(f"/api/{endpoint}: expected a completed response with {field}")
        return response

    def decide(self, model: str, payload: dict, native: bool, think=None, keep_alive="10m") -> dict:
        """Ask a decision model through /v1/systemone, or any other model through /api/chat."""
        if not native:
            return self.infer("chat", model, {"messages": payload["messages"], "options": payload["options"]},
                              think=think, keep_alive=keep_alive)
        response = self.call("systemone", {"model": model, "state": payload["state"], "keep_alive": keep_alive,
                                           "questions": payload["questions"]}, timeout=self.timeout, root="/v1/")
        if not isinstance(response.get("answers"), dict):
            raise OllamaError("/v1/systemone: expected a response with answers")
        return response

    def unload(self, model: str, wait: float = 30) -> None:
        self.call("generate", {"model": model, "keep_alive": 0, "stream": False})
        deadline = monotonic() + wait
        while any(_name(item) == model.casefold() for item in self.running()):
            if monotonic() >= deadline:
                raise OllamaError(f"{model} is still loaded after unloading")
            sleep(0.5)


def _name(item: dict) -> str:
    return str(item.get("name") or item.get("model")).casefold()


def is_native_judge(show: dict | None) -> bool:
    """Whether /api/show says the model answers /v1/systemone."""
    return "decision" in ((show or {}).get("capabilities") or [])


def think_value(think: str):
    """Map a model.toml think setting to the API value; None leaves the model default."""
    return {"auto": None, "on": True, "off": False}.get(think, think)
