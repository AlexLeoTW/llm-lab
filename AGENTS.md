# Benchmark workflow

- Follow [the benchmark runbook](docs/benchmarks/README.md) for setup, execution, evidence retention, and report sections.
- Use an explicit profile and suite and keep each run in a fresh directory. Record the runner hostname and the Ollama hostname when known. Sample host memory only when Ollama runs on the runner machine.
- Preserve the original responses. Record grading changes in the grader version and regenerate summaries from saved runs.
- Cite run IDs and retrievable evidence for measured claims. Mark missing runs, failed requests, and unmeasured settings in the report.
