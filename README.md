# llm-lab

Benchmarks for picking which local models to serve with [Ollama](https://ollama.com), and the `lab` CLI that runs them: shortlist quants, install them, benchmark, publish the raw results, report, pick, and clean up.

The suites are a sanity check for model picks and a measure of speed and memory on specific machines. They are small, and their tasks and answers are public here. Do not read them as a leaderboard.

## Results

| Family | Served tag (host) | Report |
| --- | --- | --- |
| Flint 1.1 40B-A2B for local coding agents | `flint-1.1:40b-a2b-q8-agent` (hercules) | [report](models/flint-1.1/report.md) |
| Inkling 2 Mini 26B-A5B for general-purpose and Pi-harness agents | `inkling-2-mini:26b-a5b-iq4_nl-agent` (hercules) | [report](models/inkling-2-mini/report.md) |
| LFM3 1.7B for Oh My Pi session titles | `lfm3:1.7b-qad-q4_0-omp` (hercules) | [report](models/lfm3/report.md) |
| Muse Glimmer 1.5 30B (dense) for local coding agents | `muse-glimmer-1.5:30b-q4_k-agent` (hercules) | [report](models/muse-glimmer-1.5/report.md) |
| Qwen3.8 Flash Next 125B-A6B | `qwen3.8-flash-next:ud-iq3-xxs-agent` (hercules) | [report](models/qwen3.8-flash-next/report.md) |
| Qwen4 35B-A3B for local coding agents | `qwen4:ud-q8-k-xl-agent` (hercules) | [report](models/qwen4/report.md) |

Each folder in `models/` holds the quants of one model, and its report picks a quant. Each folder in [roles/](roles) compares one quant of several models for a job, and its report picks a model:

| Role | Pick (host) | Report |
| --- | --- | --- |
| Pick Oh My Pi's reasoning level for each prompt | `d1:3b-q8_0` (mini) | [report](roles/omp-judge/report.md) |
| Translate manga, subtitles, novels, and games between Traditional Chinese, Japanese, and English | `qwen3.8-flash-next:ud-iq3-xxs` (hercules) | [report](roles/fan-translation/report.md) |

[Served models](docs/models.md) lists every pick with its parameters. [hosts/](hosts) describes the machines. Each report links to its archived runs, which hold the exact prompts, raw responses, and server settings.

## Use it

You need [uv](https://docs.astral.sh/uv/), [Git LFS](https://git-lfs.com/) for the archives, and an `ollama` service run by Docker Compose. Add this repository as a submodule of the one that holds the Compose file, and the lab finds the service by itself:

```sh
git submodule add -b main https://github.com/AlexLeoTW/llm-lab.git lab
cd lab
uv run lab --help
uv run lab check
```

The [runbook](docs/runbook.md) covers the full benchmark cycle, and [lab.local.example.toml](lab.local.example.toml) the settings for one machine.

## Licenses

- **Code:** [Apache-2.0](LICENSE), with attribution in [NOTICE](NOTICE). This covers everything not listed below, including setup scripts, Modelfiles, and `model.toml`. The prompts the `omp-judge`, `omp-title`, and `omp-caption` cases use are Oh My Pi's, under the [MIT License](lab/cases/omp/LICENSE).
- **Benchmark results:** [CC BY-NC 4.0](LICENSE-results). This covers `report.md`, `facts.json`, `charts/`, and `runs/` in each `models/<family>/` and `roles/<role>/` folder, and the archives and reports in earlier commits.

Much of the code and text was written with AI assistance. The models themselves have their own licenses, set by their publishers.
