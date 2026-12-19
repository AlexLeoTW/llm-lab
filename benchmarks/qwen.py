"""Synthetic chat workloads for Qwen3.8 Flash Next and Inkling 2 Mini."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    category: str
    prompt: str
    expected: object
    tools: tuple = ()


def json_case(name, category, prompt, expected):
    return Case(name, category, prompt + "\nReturn only the requested JSON value.", expected)


def tool(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": kind} for key, kind in properties.items()},
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


def retrieval_case(input_budget):
    # Common words keep the filler near one token per word. Ollama reports the
    # actual token count, which can vary with the tokenizer and chat template.
    filler = " blue green red white black yellow orange brown gray pink" * (input_budget // 40)
    codes = ["LARCH-708", "IVORY-314", "CLOVE-926"]
    records = [f"\nRecord {index}: {code}\n" for index, code in enumerate(codes, 1)]
    document = filler.join(["", *records, ""])
    return json_case(
        "record-retrieval", "retrieval",
        f"{document}\nReturn the exact codes for records 1, 2, and 3 as a JSON array in record order.",
        codes,
    )


def get_cases(suite, context, output_limit):
    input_budget = max(0, (context - output_limit - 512) * 9 // 10)
    if suite == "long":
        return [retrieval_case(input_budget)]

    quick = [
        json_case("javascript-sort", "coding", """
What JSON value does this JavaScript print?
const a = [3, 1, 2];
const b = a.toSorted((x, y) => x - y);
console.log(JSON.stringify([a[0], b[0], b.at(-1)]));""", [3, 1, 3]),
        json_case("typescript-required", "coding", """
List the required keys of R as a JSON array of strings in alphabetical order.
type Item = { id?: number; label: string; active?: boolean };
type R = Required<Pick<Item, 'id' | 'active'>>;""", ["active", "id"]),
        json_case("react-state", "coding", """
In React 18 with createRoot, count starts at 0. One click runs these queued
updates in the same event handler. Return the final count as a JSON number.
setCount(count + 1);
setCount(count + 1);
setCount(c => c + 1);""", 2),
        json_case("python-closures", "coding", """
What list does this Python code print? Return the list as a JSON array.
callbacks = [lambda: i for i in range(3)]
print([callback() for callback in callbacks])""", [2, 2, 2]),
        json_case("sql-aggregates", "coding", """
Return the three values in this PostgreSQL result as a JSON array.
SELECT COUNT(*), COUNT(n), SUM(n) FROM (VALUES (4), (NULL), (4)) AS t(n);""", [3, 2, 8]),
        json_case("critical-path", "reasoning", """
Tasks A and B take 3 and 4 minutes and can start immediately. C takes 5 minutes
and needs A. D takes 2 minutes and needs A and B. E takes 3 minutes and needs
C and D. With unlimited workers, how many minutes until E finishes?""", 11),
        json_case("exclusive-multiples", "reasoning", """
For a uniform draw from the integers 1 through 1000, give the probability of
being divisible by exactly one of 3 and 7. Use a JSON array [numerator, denominator]
in lowest terms.""", [381, 1000]),
        Case(
            "tool-selection", "tool",
            "Use a tool to read lines 4 through 9 of docs/hercules.md. Do not answer in prose.",
            [{"name": "read_lines", "arguments": {"path": "docs/hercules.md", "start": 4, "end": 9}}],
            (
                tool("read_lines", "Read a range of lines in a file", {"path": "string", "start": "integer", "end": "integer"}),
                tool("search_files", "Find files whose names match a pattern", {"pattern": "string"}),
            ),
        ),
        retrieval_case(min(input_budget, 4096)),
    ]
    if suite == "quick":
        return quick

    return quick + [
        json_case("javascript-microtasks", "coding", """
Return the contents of out at the moment the timer callback runs, as a JSON array.
const out = [];
setTimeout(() => console.log(out), 0);
Promise.resolve().then(() => out.push('promise'));
out.push('sync');
queueMicrotask(() => out.push('microtask'));""", ["sync", "promise", "microtask"]),
        json_case("typescript-extract", "coding", """
What string literal type is X? Return the literal as a JSON string.
type X = Extract<'red' | 'green', 'green' | 'blue'>;""", "green"),
        json_case("python-slice", "coding", """
Return the result of list(range(9))[7:1:-2] as a JSON array.""", [7, 5, 3]),
        json_case("sql-left-join", "coding", """
Return the result rows as an array of JSON arrays.
WITH users(id) AS (VALUES (1), (2)), events(user_id) AS (VALUES (1), (1))
SELECT id, COUNT(user_id) FROM users LEFT JOIN events ON id = user_id
GROUP BY id ORDER BY id;""", [[1, 2], [2, 0]]),
        json_case("conditional-probability", "reasoning", """
A bag has four red and three blue beads. Draw two without replacement.
Given that the first is red, what is the probability that the second is blue?
Return a JSON array [numerator, denominator] in lowest terms.""", [1, 2]),
    ]


def build_trials(profile, suite, suite_name):
    context, output = suite["context"], suite["output"]
    cases = get_cases(suite.get("cases", suite_name), context, output)
    options = {**profile["sampling"], **suite.get("options", {}), "num_ctx": context, "num_predict": output}
    for repeat in range(1, suite["repeats"] + 1):
        for case in cases:
            payload = {
                "messages": [{"role": "user", "content": case.prompt}],
                "options": options,
            }
            if case.tools:
                payload["tools"] = case.tools
            yield {
                "id": f"{case.name}-{repeat}",
                "kind": case.category,
                "repeat": repeat,
                "endpoint": "chat",
                "payload": payload,
                "answer_format": "json",
                "expected": case.expected,
            }
