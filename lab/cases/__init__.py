"""Shared library of benchmark cases.

Each case set is a function ``build(context, output, repeat, params)`` that
returns a list of Case objects. Model families pick sets in model.toml, so
results stay comparable across families that use the same sets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Case:
    id: str
    kind: str  # throughput | coding | reasoning | retrieval | tool | vision | agent
    prompt: str
    expected: object = None
    endpoint: str = "chat"  # chat | generate
    tools: tuple = ()
    images: tuple[bytes, ...] = ()  # raw image files, chat endpoint only
    # json: the reply is the JSON value. answer-key: {"answer": value}.
    answer_format: str | None = "json"
    meta: dict = field(default_factory=dict)
    # agent: {"files": {path: text}, "flaky": [path]}. The model works in turns until it replies
    # without a tool call; expected is {"files": {path: text}, "answer": value}, both optional.
    workspace: dict | None = None
    max_turns: int = 1


Builder = Callable[[int, int, int, dict], list[Case]]
SETS: dict[str, Builder] = {}


def case_set(name: str, description: str):
    def register(builder: Builder) -> Builder:
        builder.description = description
        SETS[name] = builder
        return builder
    return register


def tool(name: str, description: str, properties: dict, strict: bool = True) -> dict:
    parameters = {
        "type": "object",
        "properties": {key: {"type": kind} for key, kind in properties.items()},
        "required": list(properties),
    }
    if strict:
        parameters["additionalProperties"] = False
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


# Register the sets.
from . import agent, chat, coding, hard, throughput, vision  # noqa: E402,F401
