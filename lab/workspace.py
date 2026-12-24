"""An in-memory project that a model explored and edited through tool calls.

The agent-tasks case set that used it is gone, because it did not separate the
selected models. This stays so its archived runs can still be graded.

Everything is deterministic: replaying the archived tool calls on the archived
files gives the same results, so agent trials are graded offline like any
other. Nothing the model writes is ever executed or written to disk.
"""

from __future__ import annotations

import json

MAX_LINES = 120
MAX_HITS = 30


class ToolError(ValueError):
    """A failure the model is told about and can recover from."""


class Workspace:
    def __init__(self, files: dict[str, str], flaky=()):
        self.files = dict(files)
        self.flaky = set(flaky)  # the first read of these fails, to test recovery
        self.tools = {"list_files": self.list_files, "read_file": self.read_file,
                      "search": self.search, "edit_file": self.edit_file}

    def call(self, function: dict) -> str:
        """Run one tool call from a model message. Errors come back as text."""
        try:
            name, arguments = function.get("name"), function.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if name not in self.tools:
                raise ToolError(f"unknown tool {name!r}; use {', '.join(self.tools)}")
            if not isinstance(arguments, dict):
                raise ToolError("arguments must be an object")
            return self.tools[name](**arguments)
        except (ToolError, TypeError, ValueError) as error:
            text = str(error).replace("Workspace.", "")
            return f"Error: {text}"

    def _file(self, path) -> str:
        if path not in self.files:
            raise ToolError(f"no such file: {path}")
        return self.files[path]

    def list_files(self, folder: str = "") -> str:
        prefix = str(folder).strip("./")
        found = [p for p in sorted(self.files) if not prefix or p.startswith(prefix + "/")]
        if not found:
            raise ToolError(f"no such folder: {folder}")
        return "\n".join(found)

    def read_file(self, path: str, start: int = 1, end: int = MAX_LINES) -> str:
        lines = self._file(path).splitlines()
        if path in self.flaky:
            self.flaky.discard(path)
            raise ToolError(f"{path} is temporarily locked by another process; try again")
        start = max(1, int(start))
        end = min(len(lines), int(end), start + MAX_LINES - 1)
        if start > end:
            raise ToolError(f"{path} has {len(lines)} lines; asked for {start} to {end}")
        return f"[{path}, lines {start} to {end} of {len(lines)}]\n" + "\n".join(lines[start - 1:end])

    def search(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            raise ToolError("text must be a non-empty string")
        hits = [f"{path}:{number}: {line.strip()}" for path in sorted(self.files)
                for number, line in enumerate(self.files[path].splitlines(), 1) if text in line]
        if len(hits) > MAX_HITS:
            hits = hits[:MAX_HITS] + [f"[{len(hits) - MAX_HITS} more matches not shown; search for something narrower]"]
        return "\n".join(hits) or "No matches."

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        content = self._file(path)
        if not isinstance(old_text, str) or not isinstance(new_text, str) or not old_text:
            raise ToolError("old_text and new_text must be strings, and old_text must not be empty")
        count = content.count(old_text)
        if count != 1:
            raise ToolError(f"old_text occurs {count} times in {path}; it must occur exactly once")
        self.files[path] = content.replace(old_text, new_text)
        return f"Edited {path}."


def load(trial: dict) -> Workspace:
    return Workspace(trial["workspace"]["files"], trial["workspace"].get("flaky", ()))


def calls(response: dict) -> list[dict]:
    """The function part of each tool call in a chat response."""
    return [c.get("function") or {} for c in response["message"].get("tool_calls") or []]


def replay(trial: dict, record: dict) -> dict[str, str]:
    """The files as the model left them."""
    workspace = load(trial)
    for turn in record.get("turns", []):
        for function in calls(turn["response"]):
            workspace.call(function)
    return workspace.files


def same_file(actual: str, expected: str, path: str) -> bool:
    """JSON files compare by value, other text without trailing whitespace."""
    if path.endswith(".json"):
        try:
            return json.loads(actual) == json.loads(expected)
        except ValueError:
            return False
    tidy = lambda text: [line.rstrip() for line in text.rstrip().splitlines()]  # noqa: E731
    return tidy(actual) == tidy(expected)
