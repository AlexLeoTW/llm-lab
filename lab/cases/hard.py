"""Generated coding tasks with computed answers and adjustable difficulty.

A task depends only on its seed, template, level, and index, so every model gets
the same tasks and raising ``count`` keeps the ones already measured. Changing a
template changes its tasks: add a new template or set name instead.
"""

from random import Random
import sqlite3

from . import Case, case_set
from .chat import ask

LEVELS = (1, 2, 3, 4, 5, 6)
DEFAULT_LEVELS = (1, 2, 3)  # levels 4 to 6 take long answers: allow at least 32K output tokens


# trace: run a small stateful Python program.

def trace(rng: Random, level: int):
    size = (8, 14, 22, 40, 64, 100)[level - 1]
    items = [rng.randint(2, 40) for _ in range(size)]
    push, pop, buckets = rng.choice([3, 4]), rng.choice([3, 5]), rng.choice([3, 4, 5])
    lines = [
        f"items = {items}",
        f"total = {rng.randint(5, 30)}",
        "stack = []",
        "counts = {}",
        "for i, x in enumerate(items):",
        f"    if x % {push} == {rng.randrange(push)}:",
        f"        stack.append(x + total % {rng.choice([5, 7, 9])})",
        f"    elif stack and x % {pop} < {pop - 1}:",
        f"        total += stack.pop() * {rng.choice([2, 3])}",
        "    else:",
        f"        counts[x % {buckets}] = counts.get(x % {buckets}, 0) + i",
        "        total -= x",
    ]
    if level >= 2:
        lines += ["    if len(stack) > 2:", "        stack = stack[1:] + [stack[0] - i]"]
    if level >= 3:
        lines += [f"    items[(i * {rng.choice([3, 5, 7])}) % len(items)] += total % {rng.choice([4, 6])}"]
    lines += ["result = [total, stack, [[k, counts[k]] for k in sorted(counts)]]"]
    source = "\n".join(lines)
    scope: dict = {}
    exec(source, scope)  # our own generated source
    return f"What is the value of result after this Python 3 program runs?\n{source}", scope["result"]


# edits: apply line edits in order, each against the current file.

WORDS = ("load parse check merge store fetch print clean build sort split index cache retry close "
         "open flush count match trim scan join route watch reset pack send sync lock poll").split()


def apply_edits(lines: list[str], edits: list[tuple]) -> list[str]:
    lines = list(lines)
    for op, *args in edits:
        if op == "delete":
            first, last = args
            del lines[first - 1:last]
        elif op == "insert":
            after, text = args
            lines.insert(after, text)
        elif op == "move":
            source, target = args
            lines.insert(target - 1, lines.pop(source - 1))
        elif op == "swap":
            a, b = args
            lines[a - 1], lines[b - 1] = lines[b - 1], lines[a - 1]
    return lines


EDIT_TEXT = {
    "delete": "Delete lines {} through {}, inclusive.",
    "insert": "Insert a new line directly after line {}: {}();",
    "move": "Move line {} so that it becomes line {} of the resulting file.",
    "swap": "Swap lines {} and {}.",
}


def edits(rng: Random, level: int):
    pool = WORDS if level <= 3 else [word + noun for word in WORDS for noun in ("User", "File", "Task", "Page")]
    words = rng.sample(pool, len(pool))
    start = [words.pop() for _ in range((10, 13, 16, 24, 32, 40)[level - 1])]
    shortest = 8 if level <= 3 else len(start) * 3 // 4
    lines, steps = start, []
    for _ in range((5, 9, 14, 28, 50, 90)[level - 1]):
        op = rng.choice(["insert", "move", "move", "swap", "delete"])
        if op == "delete" and len(lines) < shortest or op == "insert" and not words:
            op = "move"
        if op == "delete":
            first = rng.randint(1, len(lines) - 1)
            step = (op, first, first + rng.randint(0, 1))
        elif op == "insert":
            step = (op, rng.randint(1, len(lines)), words.pop())
        else:
            step = (op, *rng.sample(range(1, len(lines) + 1), 2))
        steps.append(step)
        lines = apply_edits(lines, [step])
    listing = "\n".join(f"{n}: {word}();" for n, word in enumerate(start, 1))
    todo = "\n".join(f"- {EDIT_TEXT[op].format(*args)}" for op, *args in steps)
    return (f"A file has these numbered lines:\n{listing}\n\nApply these edits in order. Line numbers always refer "
            f"to the file as it stands after the previous edits.\n{todo}\n\n"
            "Return the function names in the final file, top to bottom, as a JSON array of strings "
            "without parentheses or semicolons."), lines


# schedule: simulate a priority scheduler with dependencies and limited workers.

def run_schedule(tasks: dict[str, tuple[int, int, list[str]]], workers: int) -> dict[str, int]:
    """tasks: name -> (minutes, priority, dependencies). Returns finish times."""
    finish: dict[str, int] = {}
    running: dict[str, int] = {}
    now = 0
    while len(finish) < len(tasks):
        for name in [n for n, end in running.items() if end == now]:
            finish[name] = running.pop(name)
        ready = [n for n, (_, _, needs) in tasks.items()
                 if n not in finish and n not in running and all(d in finish for d in needs)]
        for name in sorted(ready, key=lambda n: -tasks[n][1])[:workers - len(running)]:
            running[name] = now + tasks[name][0]
        if running:
            now = min(running.values())
    return finish


def schedule(rng: Random, level: int):
    size, workers = ((6, 2), (9, 2), (13, 3), (24, 3), (40, 4), (64, 4))[level - 1]
    names = [chr(ord("A") + i) if level <= 3 else f"T{i + 1:02d}" for i in range(size)]
    priorities = rng.sample(range(1, 50 if level <= 3 else 200), size)
    order = rng.sample(names, size)  # dependencies need not follow the alphabet
    tasks = {}
    for i, name in enumerate(order):
        needs = sorted(rng.sample(order[:i], min(i, rng.choice([0, 1, 1, 2]))))
        tasks[name] = (rng.randint(2, 9), priorities[i], needs)
    listing = "\n".join(
        f"{n}: {tasks[n][0]} min, priority {tasks[n][1]}, needs {', '.join(tasks[n][2]) or 'nothing'}" for n in names)
    finish = run_schedule(tasks, workers)
    return (f"A build runs these tasks on {workers} workers, starting at minute 0:\n{listing}\n\n"
            "A task is ready when everything it needs has finished. A worker runs one task at a time, without "
            "interruption. Whenever a worker is free and a task is ready, the ready task with the highest priority "
            "number starts at once. Tasks that finish at the same minute all finish before any new task starts.\n\n"
            f"Return the finish minutes of tasks {names[0]} through {names[-1]}, in alphabetical order, "
            "as a JSON array of numbers."), [finish[n] for n in names]


# sql: joins, NULL logic, and grouping. SQLite computes the answer.

def sql(rng: Random, level: int):
    regions = ["east", "north", "west"] + (["central", "south"] if level > 3 else [])
    customers = [(i, rng.choice(regions)) for i in range(1, (5, 6, 8, 12, 18, 26)[level - 1] + 1)]
    orders = [(i, rng.choice([None, *(c[0] for c in customers), *(c[0] for c in customers)]),
               rng.choice([None, *range(5, 100, 5)]), rng.choice([None, "paid", "paid", "open", "void"]))
              for i in range(1, (8, 13, 20, 45, 80, 130)[level - 1] + 1)]
    blocked = [(c,) for c in [None, *rng.sample([c[0] for c in customers], 2)]]
    tables = [("customers(id INTEGER, region TEXT)", customers),
              ("orders(id INTEGER, customer_id INTEGER, amount INTEGER, status TEXT)", orders)]
    join, where = "o.customer_id = c.id AND o.status <> 'void'", ""
    if level >= 2:
        tables.append(("blocked(customer_id INTEGER)", blocked))
        where = "WHERE NOT EXISTS (SELECT 1 FROM blocked b WHERE b.customer_id = c.id)\n"
    if level >= 3:
        join += ("\n  AND o.amount >= (SELECT AVG(p.amount) FROM orders p WHERE p.customer_id = o.customer_id)")
    query = (f"SELECT c.region, COUNT(*), COUNT(o.amount), COALESCE(SUM(o.amount), 0) AS total\n"
             f"FROM customers c LEFT JOIN orders o\n  ON {join}\n{where}"
             "GROUP BY c.region\nORDER BY total DESC, c.region;")
    literal = lambda v: "NULL" if v is None else f"'{v}'" if isinstance(v, str) else str(v)  # noqa: E731
    setup = "\n".join(
        f"CREATE TABLE {head};\nINSERT INTO {head.split('(')[0]} VALUES\n  "
        + ",\n  ".join(f"({', '.join(map(literal, row))})" for row in rows) + ";" for head, rows in tables)
    database = sqlite3.connect(":memory:")
    try:
        database.executescript(setup)
        result = [list(row) for row in database.execute(query)]
    finally:
        database.close()
    return f"Return the result rows of the final query as a JSON array of arrays.\n{setup}\n\n{query}", result


# imports: follow renamed exports through TypeScript modules.

def resolve(modules: list[dict], module: int, name: str) -> int:
    """modules[i][name] is a number, or (module, name) for a re-export."""
    target = modules[module][name]
    return target if isinstance(target, int) else resolve(modules, *target)


def imports(rng: Random, level: int):
    names = ["limit", "offset", "size", "depth"]
    count = (4, 7, 11, 20, 34, 55)[level - 1]
    local_share = 0.2 if level <= 3 else 0.05  # fewer local exports make longer chains
    modules, files = [], []
    for i in range(count):
        exports, source = {}, []
        local = rng.sample(names, len(names))  # a local constant rarely matches its exported name
        values = rng.sample(range(10, 100), len(names))
        source += [f"const {n} = {v};" for n, v in zip(local, values)]
        if level > 3 and i:
            # Long random chains merge into one value. Permuting one module's exports keeps them apart.
            source_module, permuted = max(0, i - rng.choice([1, 1, 1, 2])), rng.sample(names, len(names))
        for k, (n, v, exported) in enumerate(zip(local, values, names)):
            if i == 0 or rng.random() < local_share:
                exports[exported] = v
                source.append(f"export {{ {n} as {exported} }};")
            else:
                if level > 3:
                    origin = (source_module, permuted[k])
                else:
                    origin = (rng.randrange(max(0, i - 2), i), rng.choice(names))
                exports[exported] = origin
                source.append(f"export {{ {origin[1]} as {exported} }} from './m{origin[0]}';")
        modules.append(exports)
        files.append(f"// m{i}.ts\n" + "\n".join(source))
    rng.shuffle(files)
    wanted = [(rng.choice([count - 1, count - 2]), n) for n in rng.sample(names, len(names))]
    main = [f"import {{ {n} as v{k} }} from './m{m}';" for k, (m, n) in enumerate(wanted)]
    main.append(f"console.log(JSON.stringify([{', '.join(f'v{k}' for k in range(len(wanted)))}]));")
    return ("What JSON array does main.ts print?\n" + "\n\n".join([*files, "// main.ts\n" + "\n".join(main)]),
            [resolve(modules, m, n) for m, n in wanted])


TEMPLATES = {"trace": trace, "edits": edits, "schedule": schedule, "sql": sql, "imports": imports}


@case_set("coding-hard", "Generated program tracing, line edits, scheduling, SQL, and module resolution. "
                         "Params: count (tasks per template and level, default 2), levels from 1 to 6 (default [1, 2, 3]), seed.")
def coding_hard(context, output, repeat, params) -> list[Case]:
    count, levels, seed = params.get("count", 2), params.get("levels", DEFAULT_LEVELS), params.get("seed", 1)
    if count < 1 or not levels or any(level not in LEVELS for level in levels):
        raise ValueError(f"coding-hard needs count >= 1 and levels from {list(LEVELS)}")
    built = []
    for index in range(1, count + 1):
        for level in levels:
            for name, template in TEMPLATES.items():
                prompt, expected = template(Random(f"{seed}:{name}:{level}:{index}"), level)
                built.append(ask(f"{name}-l{level}-{index:02d}", "coding", prompt, expected))
    return built
