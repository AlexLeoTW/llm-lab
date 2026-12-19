"""Long synthetic source prompts that measure prefill and decode speed."""

from . import Case, case_set


def speed_prompt(context: int, repeat: int, chars_per_token: float) -> str:
    # Deterministic TypeScript modules. Every model gets the same prompt per trial.
    target = int((context - 512) * chars_per_token)
    blocks = [f"Benchmark trial {repeat}. Review the following synthetic TypeScript codebase.\n"]
    length = len(blocks[0])
    i = 0
    while length < target:
        block = f'''
// module_{i}.ts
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
    blocks.append(
        "\nTask: Write a detailed TypeScript testing and refactoring plan for this codebase. "
        "Include at least 20 concrete examples with test cases and explain each. Continue until "
        "all examples are covered; do not stop after a short summary. Begin now."
    )
    return "".join(blocks)


@case_set("throughput", "Synthetic TypeScript filling ~half the context; measures prefill/decode. Ungraded.")
def build(context, output, repeat, params):
    chars = params.get("chars_per_token", 2.0)
    return [Case(
        id="throughput",
        kind="throughput",
        endpoint="generate",
        prompt=speed_prompt(context, repeat, chars),
        answer_format=None,
    )]
