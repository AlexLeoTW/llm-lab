"""Single-turn coding questions answered as {"answer": ...} and native tool calls.

Ported from the Flint 1.1 profile (grader v2).
"""

from . import Case, case_set, tool

ANSWER_SUFFIX = '\nReturn only a JSON object with one key "answer" containing the answer. No markdown or explanation.'

QUESTIONS = [
    ("js-microtasks", '''What is the value of out after all microtasks and timers finish?
const out = [];
setTimeout(() => out.push('T'), 0);
Promise.resolve().then(() => { out.push('A'); queueMicrotask(() => out.push('C')); });
queueMicrotask(() => out.push('B'));
out.push('S');''', ["S", "A", "B", "C", "T"]),
    ("ts-narrowing", '''How many of these numbered statements cause a TypeScript compile error with strictNullChecks enabled? Count only numbered lines; ignore unused variables.
type R = { ok: true; value: number } | { ok: false; error: string };
function f(r: R) {
  if (r.ok) { const a: number = r.value; } // 1
  else { const b: string = r.error; } // 2
  const c: number = r.value; // 3
  const d: string = r.ok ? r.value : r.error; // 4
  const e: number = r.ok ? r.value : 0; // 5
}''', 2),
    ("js-closure", '''What array does this JavaScript produce?
const f = [];
for (var i = 0; i < 3; i++) f.push(() => i);
for (let j = 0; j < 3; j++) f.push(() => j);
const result = f.map(g => g());''', [3, 3, 3, 0, 1, 2]),
    ("python-aliasing", '''What is the value of result in Python 3?
a = [[0]] * 3
b = a.copy()
a[0].append(1)
a[1] = [2]
result = [a, b]''', [[[0, 1], [2], [0, 1]], [[0, 1], [0, 1], [0, 1]]]),
    ("sql-null", "A SQL table t has one column x and exactly these rows: NULL, 1, 1, 2. Return the three scalar results in order as a JSON array: SELECT COUNT(*), COUNT(x), COUNT(DISTINCT x) FROM t;", [4, 3, 2]),
    ("js-coercion", '''What array is assigned to result in JavaScript?
const result = [0 == false, 0 === false, null == undefined, Number(''), Boolean('0'), [10, 2, 1].sort()];''', [True, False, True, 0, True, [1, 10, 2]]),
]

TOOLS = (
    tool("read_file", "Read a workspace file by its relative path. Returns its contents.", {"path": "string"}, strict=False),
    tool("search_code", "Find code containing a literal query.", {"query": "string"}, strict=False),
)
TOOL_CASES = [
    ("tool-read", "Use the read_file tool to inspect apps/admin/src/main.ts. Do not guess the file contents.",
     "read_file", {"path": "apps/admin/src/main.ts"}),
    ("tool-search", "Use the search_code tool to find occurrences of the exact string invalidateQueries. Do not answer before searching.",
     "search_code", {"query": "invalidateQueries"}),
]


@case_set("coding-answer", "Six JS/TS/Python/SQL semantics questions, answered as {\"answer\": value} via /api/generate.")
def coding_answer(context, output, repeat, params):
    return [
        Case(id=name, kind="coding", endpoint="generate", prompt=question + ANSWER_SUFFIX,
             expected=expected, answer_format="answer-key")
        for name, question, expected in QUESTIONS
    ]


@case_set("tool-call", "Two native tool calls (read_file, search_code) with exact arguments.")
def tool_call(context, output, repeat, params):
    return [
        Case(id=name, kind="tool", prompt=prompt, tools=TOOLS,
             expected=[{"name": name_, "arguments": arguments}], answer_format=None)
        for name, prompt, name_, arguments in TOOL_CASES
    ]
