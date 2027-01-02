# Working in this repository

Follow the [runbook](docs/runbook.md). Use `uv run lab …` for every step of the benchmark cycle; add `--json` when you parse output. Commands that change the host need `--yes`: show the dry run first when acting for someone.

Use the [pull request label guide](docs/pr-labels.md) when labeling PRs.

## Editorial decisions and CLI facts

The CLI produces facts; agents and people make the editorial calls.

- **Shortlisting quants** (`lab quants`, `lab new`): choose candidates that fit the host at the target context, cover a precision range, and include the provider's recommended build. Copy sampling from the model card into `[sampling]` and record its URL as the candidate `source`.
- **Finalists**: choose them from screen results, and say why in the report.
- **Reports**: write only the Decision, Highlights, and Interpretation and limits sections of `models/<family>/report.md`. Never edit text between `lab:generated` markers, `facts.json`, or charts by hand; run `lab report`.
- **Roles**: keep the two decisions apart. A model folder picks a quant; a role in `roles/` picks a model for a job. Write the same three sections in its report.
- **Picks** (`lab select`): name the served tag after its use (`-agent`, `-pi`), and give it a long `num_ctx` that an archived run completed.

## Rules for editorial text

- Cite numbers from `facts.json` or the generated tables, and the run ID in backticks. Mark a figure you computed yourself with "(derived)". `lab report FAMILY --check` must pass before you hand over a report.
- Lead the Decision with the exact Ollama tag and served tag, the workload, and the deciding numbers.
- In Highlights, state each finding that leads to the decision in a bold first sentence.
- In Interpretation and limits, name what is unmeasured, small samples, and differences in model release, packaging, or host between runs. Mark missing runs and failed requests; `facts.json` lists them under `gaps`.

## Evidence

- Benchmark on the Ollama host, one fresh run per suite. Preserve original responses; change grading only through the grader version.
- Publish every run you cite with `lab publish`. Do not delete raw runs by hand; `lab cleanup` removes them after the push is verified.
