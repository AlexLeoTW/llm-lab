"""Chat cases answered as a bare JSON value, plus long-context retrieval.

Ported from the Qwen3.8 Flash Next / Inkling 2 Mini profiles.
"""

from . import Case, case_set, tool

JSON_SUFFIX = "\nReturn only the requested JSON value."


def ask(name, kind, prompt, expected):
    return Case(id=name, kind=kind, prompt=prompt + JSON_SUFFIX, expected=expected)


def retrieval_case(input_budget: int) -> Case:
    # Common words keep the filler near one token per word. Ollama reports the
    # actual token count, which varies with the tokenizer and chat template.
    filler = " blue green red white black yellow orange brown gray pink" * (input_budget // 40)
    codes = ["LARCH-708", "IVORY-314", "CLOVE-926"]
    records = [f"\nRecord {index}: {code}\n" for index, code in enumerate(codes, 1)]
    document = filler.join(["", *records, ""])
    return ask("record-retrieval", "retrieval",
               f"{document}\nReturn the exact codes for records 1, 2, and 3 as a JSON array in record order.", codes)


def input_budget(context: int, output: int) -> int:
    return max(0, (context - output - 512) * 9 // 10)


@case_set("retrieval", "Three codes hidden in filler sized to ~90% of the free context. Params: max_input.")
def retrieval(context, output, repeat, params):
    budget = input_budget(context, output)
    if "max_input" in params:
        budget = min(budget, params["max_input"])
    return [retrieval_case(budget)]


@case_set("chat-quick", "Five coding, two reasoning, one tool-selection, and a 4K retrieval case.")
def chat_quick(context, output, repeat, params):
    return [
        ask("javascript-sort", "coding", """
What JSON value does this JavaScript print?
const a = [3, 1, 2];
const b = a.toSorted((x, y) => x - y);
console.log(JSON.stringify([a[0], b[0], b.at(-1)]));""", [3, 1, 3]),
        ask("typescript-required", "coding", """
List the required keys of R as a JSON array of strings in alphabetical order.
type Item = { id?: number; label: string; active?: boolean };
type R = Required<Pick<Item, 'id' | 'active'>>;""", ["active", "id"]),
        ask("react-state", "coding", """
In React 18 with createRoot, count starts at 0. One click runs these queued
updates in the same event handler. Return the final count as a JSON number.
setCount(count + 1);
setCount(count + 1);
setCount(c => c + 1);""", 2),
        ask("python-closures", "coding", """
What list does this Python code print? Return the list as a JSON array.
callbacks = [lambda: i for i in range(3)]
print([callback() for callback in callbacks])""", [2, 2, 2]),
        ask("sql-aggregates", "coding", """
Return the three values in this PostgreSQL result as a JSON array.
SELECT COUNT(*), COUNT(n), SUM(n) FROM (VALUES (4), (NULL), (4)) AS t(n);""", [3, 2, 8]),
        ask("critical-path", "reasoning", """
Tasks A and B take 3 and 4 minutes and can start immediately. C takes 5 minutes
and needs A. D takes 2 minutes and needs A and B. E takes 3 minutes and needs
C and D. With unlimited workers, how many minutes until E finishes?""", 11),
        ask("exclusive-multiples", "reasoning", """
For a uniform draw from the integers 1 through 1000, give the probability of
being divisible by exactly one of 3 and 7. Use a JSON array [numerator, denominator]
in lowest terms.""", [381, 1000]),
        Case(
            id="tool-selection", kind="tool", answer_format=None,
            prompt="Use a tool to read lines 4 through 9 of docs/hercules.md. Do not answer in prose.",
            expected=[{"name": "read_lines", "arguments": {"path": "docs/hercules.md", "start": 4, "end": 9}}],
            tools=(
                tool("read_lines", "Read a range of lines in a file", {"path": "string", "start": "integer", "end": "integer"}),
                tool("search_files", "Find files whose names match a pattern", {"pattern": "string"}),
            ),
        ),
        retrieval_case(min(input_budget(context, output), 4096)),
    ]


@case_set("chat-extra", "Five more coding/reasoning cases; chat-quick + chat-extra = the old 'full' suite.")
def chat_extra(context, output, repeat, params):
    return [
        ask("javascript-microtasks", "coding", """
Return the contents of out at the moment the timer callback runs, as a JSON array.
const out = [];
setTimeout(() => console.log(out), 0);
Promise.resolve().then(() => out.push('promise'));
out.push('sync');
queueMicrotask(() => out.push('microtask'));""", ["sync", "promise", "microtask"]),
        ask("typescript-extract", "coding", """
What string literal type is X? Return the literal as a JSON string.
type X = Extract<'red' | 'green', 'green' | 'blue'>;""", "green"),
        ask("python-slice", "coding", """
Return the result of list(range(9))[7:1:-2] as a JSON array.""", [7, 5, 3]),
        ask("sql-left-join", "coding", """
Return the result rows as an array of JSON arrays.
WITH users(id) AS (VALUES (1), (2)), events(user_id) AS (VALUES (1), (1))
SELECT id, COUNT(user_id) FROM users LEFT JOIN events ON id = user_id
GROUP BY id ORDER BY id;""", [[1, 2], [2, 0]]),
        ask("conditional-probability", "reasoning", """
A bag has four red and three blue beads. Draw two without replacement.
Given that the first is red, what is the probability that the second is blue?
Return a JSON array [numerator, denominator] in lowest terms.""", [1, 2]),
    ]
