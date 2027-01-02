# Pull request labels

At merge, choose one primary GitHub label based on what the PR delivers.

| Label                   | Use it for                                                      |
| ----------------------- | --------------------------------------------------------------- |
| `benchmark: candidates` | Registering models or quants for evaluation                     |
| `benchmark: suite`      | Adding or changing a benchmark workload or its scoring          |
| `benchmark: results`    | Publishing measured outcomes, including decisions to serve none |
| `documentation`         | Updating the README, runbook, or other guides                   |
| `bug`                   | Fixing existing behavior                                        |

Use `benchmark: results` when a PR adds a suite and publishes its first results together. Add `model-pick` as a second label when a PR changes the model or quant selected for use.

[View the repository labels on GitHub](https://github.com/AlexLeoTW/llm-lab/labels).
