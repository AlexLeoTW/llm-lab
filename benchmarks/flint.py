"""Flint throughput prompts and coding and tool-call smoke tests."""

QUESTIONS = [
    ('js-microtasks', '''What is the value of out after all microtasks and timers finish?
const out = [];
setTimeout(() => out.push('T'), 0);
Promise.resolve().then(() => { out.push('A'); queueMicrotask(() => out.push('C')); });
queueMicrotask(() => out.push('B'));
out.push('S');''', ['S', 'A', 'B', 'C', 'T']),
    ('ts-narrowing', '''How many of these numbered statements cause a TypeScript compile error with strictNullChecks enabled? Count only numbered lines; ignore unused variables.
type R = { ok: true; value: number } | { ok: false; error: string };
function f(r: R) {
  if (r.ok) { const a: number = r.value; } // 1
  else { const b: string = r.error; } // 2
  const c: number = r.value; // 3
  const d: string = r.ok ? r.value : r.error; // 4
  const e: number = r.ok ? r.value : 0; // 5
}''', 2),
    ('js-closure', '''What array does this JavaScript produce?
const f = [];
for (var i = 0; i < 3; i++) f.push(() => i);
for (let j = 0; j < 3; j++) f.push(() => j);
const result = f.map(g => g());''', [3,3,3,0,1,2]),
    ('python-aliasing', '''What is the value of result in Python 3?
a = [[0]] * 3
b = a.copy()
a[0].append(1)
a[1] = [2]
result = [a, b]''', [[[0,1],[2],[0,1]],[[0,1],[0,1],[0,1]]]),
    ('sql-null', '''A SQL table t has one column x and exactly these rows: NULL, 1, 1, 2. Return the three scalar results in order as a JSON array: SELECT COUNT(*), COUNT(x), COUNT(DISTINCT x) FROM t;''', [4,3,2]),
    ('js-coercion', '''What array is assigned to result in JavaScript?
const result = [0 == false, 0 === false, null == undefined, Number(''), Boolean('0'), [10, 2, 1].sort()];''', [True, False, True, 0, True, [1,10,2]]),
]
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a workspace file by its relative path. Returns its contents.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
         {"type": "function", "function": {"name": "search_code", "description": "Find code containing a literal query.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
TOOL_CASES = [('tool-read', 'Use the read_file tool to inspect apps/admin/src/main.ts. Do not guess the file contents.', 'read_file', {'path':'apps/admin/src/main.ts'}),
              ('tool-search', 'Use the search_code tool to find occurrences of the exact string invalidateQueries. Do not answer before searching.', 'search_code', {'query':'invalidateQueries'})]



def speed_prompt(ctx, repeat, chars):
    # Deterministic, unique TypeScript snippets. Same prompt for every model in a trial.
    target = int((ctx - 512) * chars)
    blocks = [f'Benchmark trial {repeat}. Review the following synthetic TypeScript codebase.\n']
    length = len(blocks[0])
    i = 0
    while length < target:
        block = f'''\n// module_{i}.ts
export interface Record{i} {{ id: string; count: number; active: boolean; }}
export function summarize{i}(items: Record{i}[]): number {{
  return items.filter(item => item.active && item.count >= {i % 23})
    .reduce((sum, item) => sum + item.count, {i % 7});
}}
export const example{i} = {{ id: "item-{i:06d}", count: {i % 101}, active: true }};
'''
        blocks.append(block)
        length += len(block)
        i += 1
    blocks.append('''\nTask: Write a detailed TypeScript testing and refactoring plan for this codebase. Include at least 20 concrete examples with test cases and explain each. Continue until all examples are covered; do not stop after a short summary. Begin now.''')
    return ''.join(blocks)


def build_trials(profile, suite, _suite_name):
    for context in suite["contexts"]:
        for repeat in range(1, suite["repeats"] + 1):
            yield {
                "id": f"throughput-{context}-{repeat}",
                "kind": "throughput",
                "repeat": repeat,
                "endpoint": "generate",
                "payload": {
                    "prompt": speed_prompt(context, repeat, suite["chars_per_context_token"]),
                    "options": {**profile["sampling"], "num_ctx": context, "num_predict": suite["output"]},
                },
            }
    if not suite["quality"]:
        return
    quality = profile["quality"]
    options = {**profile["sampling"], "num_ctx": quality["context"], "num_predict": quality["output"]}
    for name, question, expected in QUESTIONS:
        yield {
            "id": name,
            "kind": "coding",
            "endpoint": "generate",
            "payload": {
                "prompt": question + '\nReturn only a JSON object with one key "answer" containing the answer. No markdown or explanation.',
                "options": options,
            },
            "expected": expected,
        }
    for name, question, tool, arguments in TOOL_CASES:
        yield {
            "id": name,
            "kind": "tool",
            "endpoint": "chat",
            "payload": {
                "messages": [{"role": "user", "content": question}],
                "tools": TOOLS,
                "options": options,
            },
            "expected": [{"name": tool, "arguments": arguments}],
        }
