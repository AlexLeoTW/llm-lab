"""Generated multi-turn tasks: explore a small project with tools, then edit it or report a finding.

As in hard.py, a task depends only on its seed, template, level, and index.
Mistakes compound here: one missed file or one wrong value fails the task.
"""

import json
from random import Random

from . import Case, case_set, tool
from .chat import JSON_SUFFIX

LEVELS = (1, 2, 3)
MAX_TURNS = (40, 80, 120)

TOOLS = (
    tool("list_files", "List every file under a folder, recursively. Use an empty string for the whole project.",
         {"folder": "string"}),
    tool("read_file", "Read lines start to end of a file, at most 120 lines per call.",
         {"path": "string", "start": "integer", "end": "integer"}),
    tool("search", "Find lines containing a literal, case-sensitive text in all files. Shows at most 30 matches.",
         {"text": "string"}),
    tool("edit_file", "Replace old_text with new_text in a file. old_text must occur exactly once in the file, "
                      "so include enough surrounding text.",
         {"path": "string", "old_text": "string", "new_text": "string"}),
)
INTRO = "You are working in a project that you can only reach through the tools. "
DONE = " When all edits are made, reply DONE without calling a tool."

VERBS = ["load", "save", "find", "sync", "merge", "parse"]
NOUNS = ["User", "Order", "Invoice", "Report", "Session", "Ticket"]
AREAS = ["admin", "billing", "search", "mobile", "export", "alerts", "audit", "profile", "support", "catalog",
         "import", "metrics", "partner", "checkout", "returns", "archive", "devices", "locale", "uploads", "webhooks",
         "sandbox", "privacy", "roster", "voucher", "tenants", "digest", "quota", "survey"]


# rename: one exported function, among lookalikes that must stay.

def rename(rng: Random, level: int) -> dict:
    noun = rng.choice(NOUNS)
    old, new = (verb + noun for verb in rng.sample(VERBS, 2))
    # @@ marks each place that must change; a lookalike spells the old name out.
    files = {
        f"src/api/{noun.lower()}.ts": f"""import {{ request }} from './http';

// {old} throws when the server is unreachable.
export async function @@(id: string) {{
  const body = await request('/{noun.lower()}/' + id);
  if (!body) throw new Error('{old} failed');
  return body;
}}

export async function {old}List(ids: string[]) {{
  return Promise.all(ids.map((id) => @@(id)));
}}
""",
        "src/api/index.ts": f"export {{ @@, {old}List }} from './{noun.lower()}';\nexport {{ request }} from './http';\n",
        "src/api/http.ts": "export async function request(path: string) {\n  return (await fetch(path)).json();\n}\n",
        "src/legacy/store.ts": f"const cache = new Map<string, unknown>();\n\nexport function {old}(id: string) {{\n"
                               "  return cache.get(id);\n}\n",
    }
    users = [  # (kind, source); {a} is the area name
        ("direct", "import {{ @@ }} from '../api/" + noun.lower() + "';\n\nexport async function {a}View(id: string) {{\n  const item = await @@(id);\n"
                   "  console.log('" + old + " done', item);\n  return item;\n}}\n"),
        ("barrel", "import {{ request, @@ }} from '../api';\n\nexport const {a}Ping = () => request('/{a}');\n\n"
                   "export function {a}Pair(a: string, b: string) {{\n  return Promise.all([@@(a), @@(b)]);\n}}\n"),
        ("alias", "import {{ @@ as fetchOne }} from '../api';\n\nexport const {a}Item = (id: string) => fetchOne(id);\n"),
        ("legacy", "import {{ " + old + " }} from '../legacy/store';\n\nexport const {a}Cached = (id: string) => "
                   + old + "(id) ?? null;\n"),
        ("local", "function " + old + "(id: string) {{\n  return '{a}:' + id;\n}}\n\nexport const {a}Key = " + old
                  + "('main');\n"),
        ("both", "import {{ " + old + " as cached }} from '../legacy/store';\nimport {{ @@ }} from '../api';\n\n"
                 "export async function {a}Fresh(id: string) {{\n  // Prefer the cache over " + old + ".\n"
                 "  return cached(id) ?? (await @@(id));\n}}\n"),
        ("list", "import {{ " + old + "List }} from '../api';\n\nexport const {a}All = (ids: string[]) => " + old
                 + "List(ids);\n"),
        ("inject", "import * as api from '../api';\nimport * as store from '../legacy/store';\n\n"
                   "export const {a}Sources = {{\n  remote: api.@@,\n  local: store." + old + ",\n}};\n"),
    ]
    areas = rng.sample(AREAS, (8, 16, 28)[level - 1])
    kinds = [users[i % len(users)] for i in range(len(areas))]
    rng.shuffle(kinds)
    for area, (_, source) in zip(areas, kinds):
        text = source.replace("{{", "{").replace("}}", "}").replace("{a}", area)
        files[f"src/features/{area}.ts"] = text
    start = {path: text.replace("@@", old) for path, text in files.items()}
    prompt = (f"Rename the function {old} that src/api/{noun.lower()}.ts exports to {new}. Update its definition and "
              "every import, re-export, and use of that function in the project, so the code still compiles. Do not "
              f"add aliases. Leave everything else as it is: other functions, including others called {old}, longer "
              "names that contain it, comments, and strings.")
    return {"prompt": INTRO + prompt + DONE, "files": start,
            "expected": {"files": {p: t.replace("@@", new) for p, t in files.items() if "@@" in t}}}


# config: change two services, then propagate derived values through the dependency graph.

RULES = """# Service configuration rules

Every file in services/ describes one service. work_s, tier, and depends_on are set by hand.
All other fields are derived from them and must follow these rules:

1. replicas is 3 for tier "critical", 2 for "normal", and 1 for "batch".
2. timeout_s is work_s plus the largest timeout_s among the services in depends_on. Without
   dependencies it equals work_s.
3. memory_mb is 128 x replicas, plus 64 for each service in depends_on.
4. alert_s is twice timeout_s for tier "critical" and three times timeout_s for the others.
5. A service that a "critical" service depends on directly must not be "batch". If it is, change its
   tier to "normal". This is the only case where a rule changes a field that is set by hand.
"""


def derive(services: dict[str, dict]) -> dict[str, dict]:
    """Apply RULES. services: name -> {work_s, tier, depends_on}."""
    services = {name: dict(s) for name, s in services.items()}
    for s in list(services.values()):
        if s["tier"] == "critical":
            for name in s["depends_on"]:
                if services[name]["tier"] == "batch":
                    services[name]["tier"] = "normal"

    def timeout(name):
        s = services[name]
        return s["work_s"] + max((timeout(d) for d in s["depends_on"]), default=0)

    result = {}
    for name, s in services.items():
        replicas = {"critical": 3, "normal": 2, "batch": 1}[s["tier"]]
        limit = timeout(name)
        result[name] = {"name": name, "tier": s["tier"], "work_s": s["work_s"], "depends_on": s["depends_on"],
                        "replicas": replicas, "timeout_s": limit,
                        "memory_mb": 128 * replicas + 64 * len(s["depends_on"]),
                        "alert_s": limit * (2 if s["tier"] == "critical" else 3)}
    return result


def config(rng: Random, level: int) -> dict:
    size = (8, 15, 26)[level - 1]
    while True:
        names = rng.sample(AREAS, size)
        raw = {}
        for i, name in enumerate(names):
            nearby = names[max(0, i - 5):i]
            raw[name] = {"work_s": rng.randint(2, 9), "tier": rng.choice(["critical", "normal", "batch", "batch"]),
                         "depends_on": sorted(rng.sample(nearby, min(len(nearby), rng.choice([1, 1, 2, 2, 3]))))}
        before = derive(raw)
        changed = {name: {k: s[k] for k in ("work_s", "tier", "depends_on")} for name, s in before.items()}
        slow = rng.choice(names[:max(2, size // 4)])
        promoted = [n for n in names[size // 3:] if before[n]["tier"] != "critical" and n != slow
                    and any(before[d]["tier"] == "batch" for d in before[n]["depends_on"])]
        if not promoted:
            continue
        important = rng.choice(promoted)
        changed[slow]["work_s"] += rng.randint(12, 20)
        changed[important]["tier"] = "critical"
        after = derive(changed)
        touched = [n for n in names if after[n] != before[n]]
        if size // 2 <= len(touched) < size:
            break
    dump = lambda s: json.dumps(s, indent=2) + "\n"  # noqa: E731
    files = {f"services/{n}.json": dump(s) for n, s in sorted(before.items())}
    files["docs/rules.md"] = RULES
    prompt = (f"Set work_s of the {slow} service to {changed[slow]['work_s']} and the tier of the {important} service "
              "to \"critical\". Then update every file in services/ that no longer follows docs/rules.md. Do not change "
              "anything else.")
    return {"prompt": INTRO + prompt + DONE, "files": files, "flaky": ["docs/rules.md"],
            "expected": {"files": {f"services/{n}.json": dump(after[n]) for n in touched}}}


# incident: follow one failing request through service logs to its origin.

CODES = ["E_POOL_EMPTY", "E_DISK_FULL", "E_CERT_EXPIRED", "E_QUOTA", "E_BAD_SCHEMA", "E_LOCK_TIMEOUT"]


def incident(rng: Random, level: int) -> dict:
    services = rng.sample(AREAS, (6, 10, 16)[level - 1])
    hops = (3, 6, 10)[level - 1]
    chain = services[:hops]
    logs: dict[str, list[tuple[int, str]]] = {s: [] for s in services}
    used: set[str] = set()

    def new_id() -> str:
        while (value := f"{rng.randrange(16**6):06x}") in used:
            pass
        used.add(value)
        return value

    def request(path: list[str], at: int, code: str | None) -> str:
        """Log one request down path. With a code, the last service fails and the failure travels back."""
        ids = [new_id() for _ in path]
        for i, service in enumerate(path):
            logs[service].append((at + i, f"INFO  req={ids[i]} accepted"))
            if i + 1 < len(path):
                # Earlier attempts fail for reasons of their own: following one is a dead end.
                attempts = rng.choice([1, 1, 2, 3])
                for attempt in range(1, attempts):
                    other = new_id()
                    logs[service].append((at + i, f"INFO  req={ids[i]} attempt={attempt} call {path[i + 1]} req={other}"))
                    logs[path[i + 1]].append((at + i, f"ERROR req={other} failed code={rng.choice(CODES)}"))
                logs[service].append((at + i, f"INFO  req={ids[i]} attempt={attempts} call {path[i + 1]} req={ids[i + 1]}"))
        end = at + len(path)
        for i in reversed(range(len(path))):
            when = end + len(path) - i
            if code is None:
                logs[path[i]].append((when, f"INFO  req={ids[i]} done"))
            elif i == len(path) - 1:
                logs[path[i]].append((when, f"ERROR req={ids[i]} failed code={code}"))
            else:
                logs[path[i]].append((when, f"ERROR req={ids[i]} failed code=E_UPSTREAM"))
        return ids[0]

    code = rng.choice(CODES)
    noise = (25, 50, 90)[level - 1]
    target_at = rng.randint(2000, 6000)
    first = request(chain, target_at, code)
    for _ in range(noise):
        path = rng.sample(services, rng.randint(2, min(5, len(services))))
        request(path, rng.randint(0, 8000), rng.choice([None, None, *CODES]))
    versions = {s: [f"{rng.randint(1, 4)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}" for _ in range(3)] for s in services}
    files = {}
    clock = lambda t: f"{8 + t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"  # noqa: E731
    for service in sorted(services):
        entries = sorted(logs[service], key=lambda e: e[0])
        files[f"logs/{service}.log"] = "\n".join(f"{clock(t)} {text}" for t, text in entries) + "\n"
        # Three deploys: the version running at the failure depends on its time.
        times = [0, target_at - rng.randint(200, 1500), target_at + rng.randint(200, 1500)]
        files[f"deploys/{service}.txt"] = "\n".join(
            f"{clock(t)} deployed {service} {v}" for t, v in zip(times, versions[service])) + "\n"
    origin = chain[-1]
    prompt = (f"Request {first} to the {chain[0]} service failed. The logs in logs/ show each service calling the next "
              "one under a new request id. A service may retry a call; only its last attempt counts. Find the service "
              "where the failure started. deploys/ lists when each version of a service went live. Do not edit any file. Reply with a "
              "JSON object with the keys service (where the failure started), code (its error code), and version (the "
              "version of that service that was live when it failed), all strings.")
    return {"prompt": INTRO + prompt + JSON_SUFFIX, "files": files, "flaky": [f"logs/{chain[1]}.log"],
            "expected": {"answer": {"service": origin, "code": code, "version": versions[origin][1]}}}


TEMPLATES = {"rename": rename, "config": config, "incident": incident}


@case_set("agent-tasks", "Generated multi-turn tool tasks: rename a symbol, propagate configuration, trace an incident. "
                         "Params: count (tasks per template and level, default 2), levels (default [1, 2, 3]), seed.")
def agent_tasks(context, output, repeat, params) -> list[Case]:
    count, levels, seed = params.get("count", 2), params.get("levels", LEVELS), params.get("seed", 1)
    if count < 1 or not levels or any(level not in LEVELS for level in levels):
        raise ValueError(f"agent-tasks needs count >= 1 and levels from {list(LEVELS)}")
    built = []
    for index in range(1, count + 1):
        for level in levels:
            for name, template in TEMPLATES.items():
                task = template(Random(f"{seed}:{name}:{level}:{index}"), level)
                built.append(Case(id=f"{name}-l{level}-{index:02d}", kind="agent", prompt=task["prompt"], tools=TOOLS,
                                  expected=task["expected"], max_turns=MAX_TURNS[level - 1],
                                  workspace={"files": task["files"], "flaky": task.get("flaky", [])}))
    return built
