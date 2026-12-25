"""Static SVG charts for report.md. No dependencies; renders on GitHub and GitLab.

Static images get one mode: a light, opaque surface so they read the same in
light and dark page themes. Colors follow the entity (model.toml candidate
order), never its rank. Outcome colors use the reserved status palette with
a text label in the legend.
"""

from __future__ import annotations

from html import escape
import re

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS, MUTED = "#e7e7e7", "#c2c2c2", "#9c9c9c"
STATUS = {"passed": "#0aac23", "misformatted": "#257de0", "incorrect": "#dc3c3d", "malformed": "#f18a59",
          "truncated": "#fbb315", "request_error": "#9c9c9c", "missing": "#d9d9d9"}
OUTCOME_LABEL = {"passed": "Passed", "misformatted": "Right value, wrong format", "incorrect": "Wrong answer", "malformed": "Malformed",
                 "truncated": "Hit output cap", "request_error": "Request error", "missing": "Missing"}
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'
WIDTH = 720


def color_for(alias: str, order: list[str]) -> str:
    index = order.index(alias)
    return SERIES[index] if index < len(SERIES) else MUTED


def ctx_label(context: int) -> str:
    return f"{context // 1024}K" if context % 1024 == 0 else f"{context:,}"


def nice_max(value: float) -> tuple[float, float]:
    """Round an axis maximum up to a clean number; return (max, step)."""
    if value <= 0:
        return 1, 0.25
    magnitude = 10 ** len(str(int(value))) / 10
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5):
        tick = step * magnitude
        if value / tick <= 5:
            return tick * (int(value / tick) + (value % tick > 0)), tick
    return value, value / 5


def fmt(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 or value == int(value) else f"{value:,.1f}"


class Svg:
    def __init__(self, height: int, title: str, subtitle: str):
        self.height = height
        self.parts = [
            f'<text x="24" y="32" font-size="15" font-weight="600" fill="{INK}">{escape(title)}</text>',
            f'<text x="24" y="52" font-size="12" fill="{INK_2}">{escape(subtitle)}</text>',
        ]

    def add(self, fragment: str) -> None:
        self.parts.append(fragment)

    def text(self, x, y, content, size=12, fill=INK_2, anchor="start", weight=None, halo=False) -> None:
        attrs = f'x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}"'
        attrs += f' font-weight="{weight}"' if weight else ""
        if halo:  # a surface-colored copy underneath keeps a label legible where it crosses a gridline
            self.add(f'<text {attrs} fill="{SURFACE}" stroke="{SURFACE}" stroke-width="4" '
                     f'stroke-linejoin="round">{escape(str(content))}</text>')
        self.add(f'<text {attrs} fill="{fill}">{escape(str(content))}</text>')

    def legend(self, items: list[tuple[str, str, str]], y: int, x: int = 24) -> int:
        """items: (label, color, kind 'line'|'swatch'|'dot'). Wraps; returns the y after the legend."""
        cursor = x
        for label, color, kind in items:
            width = 22 + 6.4 * len(label)
            if cursor + width > WIDTH - 24:
                cursor, y = x, y + 20
            if kind == "line":
                self.add(f'<line x1="{cursor}" y1="{y - 4}" x2="{cursor + 14}" y2="{y - 4}" stroke="{color}" '
                         f'stroke-width="2" stroke-linecap="round"/>')
            elif kind == "dot":
                self.add(f'<circle cx="{cursor + 6}" cy="{y - 4}" r="5" fill="{color}"/>')
            else:
                self.add(f'<rect x="{cursor}" y="{y - 10}" width="12" height="12" rx="3" fill="{color}"/>')
            self.text(cursor + 20, y, label)
            cursor += width + 16
        return y + 24

    def render(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{self.height}" '
                f'viewBox="0 0 {WIDTH} {self.height}" {FONT} role="img">\n'
                f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{self.height - 1}" rx="8" fill="{SURFACE}" '
                f'stroke="rgba(11,11,11,0.10)"/>\n' + "\n".join(self.parts) + "\n</svg>\n")


def bar_path(x0, y, length, thickness, radius=4) -> str:
    """Horizontal bar: square at the baseline x0, rounded at the data end."""
    r = min(radius, length / 2, thickness / 2)
    x1 = x0 + length
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} "
            f"V{y + thickness - r:.1f} Q{x1:.1f},{y + thickness:.1f} {x1 - r:.1f},{y + thickness:.1f} "
            f"H{x0:.1f} Z")


def line_chart(title: str, subtitle: str, unit: str, contexts: list[int],
               series: dict[str, dict[int, float]], labels: dict[str, str], order: list[str],
               notes: dict[int, str] | None = None) -> str:
    """One line per candidate over context sizes (evenly spaced categories); notes go under the ticks."""
    notes = notes or {}
    svg = Svg(380 + (16 if notes else 0), title, subtitle)
    top = svg.legend([(labels[a], color_for(a, order), "line") for a in order if a in series], 80) + 12
    left, right, bottom = 72, WIDTH - 40, svg.height - 44 - (16 if notes else 0)
    peak = max((v for points in series.values() for v in points.values()), default=1)
    y_max, step = nice_max(peak)
    plot_h = bottom - top
    y = lambda v: bottom - plot_h * v / y_max  # noqa: E731
    span = max(1, len(contexts) - 1)
    x = lambda i: left + (right - left) * (i / span if len(contexts) > 1 else 0.5)  # noqa: E731
    tick = 0.0
    while tick <= y_max + 1e-9:
        svg.add(f'<line x1="{left}" y1="{y(tick):.1f}" x2="{right}" y2="{y(tick):.1f}" '
                f'stroke="{AXIS if tick == 0 else GRID}" stroke-width="1"/>')
        svg.text(left - 8, y(tick) + 4, fmt(tick), anchor="end")
        tick += step
    svg.text(16, top - 8, unit, size=11)
    for i, context in enumerate(contexts):
        svg.text(x(i), bottom + 20, ctx_label(context), anchor="middle")
        if context in notes:
            half = 3.2 * len(notes[context])  # keep the note inside the card
            svg.text(min(max(x(i), 8 + half), WIDTH - 8 - half), bottom + 35, notes[context], size=11, anchor="middle")
    axis_y = bottom + (54 if notes else 38)
    svg.text((left + right) / 2, axis_y, "Allocated context (num_ctx)", size=11, anchor="middle")
    for alias in order:
        points = series.get(alias)
        if not points:
            continue
        color = color_for(alias, order)
        coords = [(x(i), y(points[c])) for i, c in enumerate(contexts) if c in points]
        if len(coords) > 1:
            path = " ".join(f"{'M' if j == 0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py) in enumerate(coords))
            svg.add(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
                    f'stroke-linejoin="round" stroke-linecap="round"/>')
        for px, py in coords:
            svg.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
    return svg.render()


def quality_chart(title: str, subtitle: str, totals: dict[str, dict], labels: dict[str, str], order: list[str]) -> str:
    """Stacked outcome bar per candidate, passed first."""
    rows = [a for a in order if a in totals]
    outcomes = [o for o in STATUS if any(totals[a].get(o) for a in rows)]
    svg = Svg(0, title, subtitle)
    top = svg.legend([(OUTCOME_LABEL[o], STATUS[o], "swatch") for o in outcomes], 80)
    svg.height = top + 34 * len(rows) + 20
    left, right = 180, WIDTH - 72
    planned_max = max(totals[a]["planned"] for a in rows)
    scale = (right - left) / planned_max
    for i, alias in enumerate(rows):
        y = top + 4 + 34 * i
        svg.text(left - 12, y + 16, labels[alias], fill=INK, anchor="end")
        cursor = left
        segments = [(o, totals[alias].get(o, 0)) for o in outcomes if totals[alias].get(o)]
        for j, (outcome, count) in enumerate(segments):
            width = count * scale - (2 if j < len(segments) - 1 else 0)
            if j == len(segments) - 1:
                svg.add(f'<path d="{bar_path(cursor, y, width, 22)}" fill="{STATUS[outcome]}"/>')
            else:
                svg.add(f'<rect x="{cursor:.1f}" y="{y}" width="{width:.1f}" height="22" fill="{STATUS[outcome]}"/>')
            cursor += count * scale
        svg.text(cursor + 8, y + 16, f"{totals[alias]['passed']}/{totals[alias]['planned']}", fill=INK)
    svg.add(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + 34 * len(rows)}" stroke="{AXIS}"/>')
    return svg.render()


def tradeoff_chart(title: str, subtitle: str, points: dict[str, tuple[float, float]], front: list[str],
                   labels: dict[str, str]) -> str:
    """x: decode t/s, y: pass rate. Pareto-front candidates in slot 1, the rest muted; every dot named."""
    svg = Svg(400, title, subtitle)
    top = svg.legend([("Best trade-off (Pareto front)", SERIES[0], "dot"), ("Dominated", MUTED, "dot")], 80) + 16
    left, right, bottom = 72, WIDTH - 150, svg.height - 44
    xs = [p[1] for p in points.values()]
    lo, hi = min(xs), max(xs)
    pad = max((hi - lo) * 0.15, 1)
    x_min, x_max = max(0, lo - pad), hi + pad
    ys = [p[0] for p in points.values()]
    y_min = max(0, min(ys) - 5)
    y_min -= y_min % 5
    x = lambda v: left + (right - left) * (v - x_min) / (x_max - x_min)  # noqa: E731
    y = lambda v: bottom - (bottom - top) * (v - y_min) / (100 - y_min)  # noqa: E731
    tick = y_min
    while tick <= 100:
        svg.add(f'<line x1="{left}" y1="{y(tick):.1f}" x2="{right}" y2="{y(tick):.1f}" stroke="{GRID}"/>')
        svg.text(left - 8, y(tick) + 4, f"{tick:.0f}%", anchor="end")
        tick += 10 if 100 - y_min > 40 else 5
    svg.add(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{AXIS}"/>')
    _, x_step = nice_max(x_max - x_min)
    value = x_min - x_min % x_step + (x_step if x_min % x_step else 0)
    while value <= x_max:
        svg.text(x(value), bottom + 20, fmt(value), anchor="middle")
        value += x_step
    svg.text((left + right) / 2, bottom + 38, "Decode speed (tokens/s)", size=11, anchor="middle")
    svg.text(16, top - 8, "Checks passed", size=11)
    dots = {alias: (x(decode), y(quality)) for alias, (quality, decode) in points.items()}
    for alias, (px, py) in dots.items():
        color = SERIES[0] if alias in front else MUTED
        svg.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
    # Label boxes (x0, y0, x1, y1) must clear every dot and every placed label. Try beside the dot,
    # right then left, then step up or down; a short leader keeps a moved label attached.
    boxes = [(px - 8, py - 8, px + 8, py + 8) for px, py in dots.values()]
    clear = lambda b: all(b[2] <= o[0] or b[0] >= o[2] or b[3] <= o[1] or b[1] >= o[3] for o in boxes)  # noqa: E731
    for alias in sorted(dots, key=lambda a: -dots[a][0]):
        px, py = dots[alias]
        width = 7 * len(labels[alias])
        tries = [(dy, side) for step in range(8) for dy in ((0,) if step == 0 else (-16 * step, 16 * step))
                 for side in (1, -1)]
        for dy, side in tries:
            x0 = px + 12 if side > 0 else px - 12 - width
            box = (x0, py + dy - 9, x0 + width, py + dy + 7)
            if box[0] >= left - 60 and box[2] <= WIDTH - 8 and clear(box):
                break
        boxes.append(box)
        ly = py + dy + 4
        if dy:
            edge = px + 6 * side
            svg.add(f'<line x1="{edge:.1f}" y1="{py:.1f}" x2="{edge + 4 * side:.1f}" y2="{ly - 4:.1f}" stroke="{AXIS}"/>')
        svg.text(px + 12 * side, ly, labels[alias], fill=INK, anchor="start" if side > 0 else "end",
                 weight="600" if alias in front else None, halo=True)
    return svg.render()


def bar_chart(title: str, subtitle: str, values: dict[str, float], labels: dict[str, str], order: list[str],
              unit: str) -> str:
    """Single-series horizontal bars with the value at the tip."""
    rows = [a for a in order if a in values]
    top, left, right = 76, 180, WIDTH - 90
    svg = Svg(top + 34 * len(rows) + 16, title, subtitle)
    peak, _ = nice_max(max(values.values()))
    for i, alias in enumerate(rows):
        y = top + 34 * i
        length = (right - left) * values[alias] / peak
        svg.text(left - 12, y + 16, labels[alias], fill=INK, anchor="end")
        svg.add(f'<path d="{bar_path(left, y, max(length, 1), 22)}" fill="{SERIES[0]}"/>')
        svg.text(left + length + 8, y + 16, f"{values[alias]:,.1f} {unit}", fill=INK)
    svg.add(f'<line x1="{left}" y1="{top - 4}" x2="{left}" y2="{top + 34 * len(rows) - 8}" stroke="{AXIS}"/>')
    return svg.render()


def build(facts: dict) -> dict[str, str]:
    """Return {filename: svg} for whatever the facts support: one set per host that ran summary runs."""
    summaries = facts["summary"]
    if len(summaries) == 1:
        return build_host(facts, *summaries.values())
    return {name.replace(".svg", f"-{slug(host)}.svg"): svg for host, summary in summaries.items()
            for name, svg in build_host(facts, summary, f" on {host}").items()}


def slug(host: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", host.casefold()).strip("-")


def build_host(facts: dict, summary: dict, on: str = "") -> dict[str, str]:
    order = facts["candidate_order"]
    labels = {a: c["label"] for a, c in facts["candidates"].items()}
    charts = {}
    source = summary["speed_source"]
    used = {tuple(key) for key in summary["speed_rows"]}
    rows = [r for r in facts["speed"] if (r["run_id"], r["kind"], r["alias"], r["context"]) in used]
    contexts = summary["contexts"]
    basis = "throughput trials" if source == "throughput" else "scored trials"
    for metric, name, title, unit in (("decode_tps", "decode.svg", "Decode speed by context size", "tokens/s"),
                                      ("prefill_tps", "prefill.svg", "Prompt processing by context size", "tokens/s")):
        series: dict[str, dict[int, float]] = {}
        for r in rows:
            if r[metric] is not None:
                series.setdefault(r["alias"], {})[r["context"]] = r[metric]
        notes = {}
        if metric == "prefill_tps":
            for context in contexts:
                tokens = sorted(r["input_tokens"] for r in rows if r["context"] == context and r.get("input_tokens"))
                if tokens:
                    notes[context] = f"{round(tokens[len(tokens) // 2]):,} input tok"
        if series:
            charts[name] = line_chart(title + on, f"Median of {basis} per allocation. Higher is better.", unit,
                                      contexts, series, labels, order, notes)
    totals = {}
    for q in facts["quality"]:
        if q["run_id"] not in summary["runs"]:
            continue
        entry = totals.setdefault(q["alias"], {"planned": 0})
        entry["planned"] += q["planned"]
        for outcome in STATUS:
            entry[outcome] = entry.get(outcome, 0) + q.get(outcome, 0)
    if totals:
        charts["quality.svg"] = quality_chart("Graded checks by outcome" + on, "All graded trials in the runs the summary uses.",
                                              totals, labels, order)
    reference = summary["reference_context"]
    decode = ((summary["by_context"].get(reference) or {}).get("decode_tps") or {}).get("values", {})
    points = {a: (summary["quality_totals"][a]["pass_pct"], decode[a])
              for a in order if a in decode and a in summary["quality_totals"]}
    if len(points) >= 2:
        charts["tradeoff.svg"] = tradeoff_chart(
            "Speed against correctness" + on,
            f"Decode speed at {ctx_label(reference)}; checks passed across all runs. Up and right is better.",
            points, summary["pareto_front"], labels)
    if summary["min_ram_available_gib"]:
        charts["memory.svg"] = bar_chart("Host memory headroom" + on, "Lowest available RAM sampled while each model ran. Longer bars leave more room.",
                                         summary["min_ram_available_gib"], labels, order, "GiB")
    return charts
