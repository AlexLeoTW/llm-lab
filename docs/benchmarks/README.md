# Ollama benchmarks

Use Python 3.10 or newer on the benchmark runner. For hardware and memory measurements, run on the same machine as Ollama and use its direct API. Reserve the server for the benchmark and allow existing requests to finish. The runner checks that the server is idle and unloads its own test models between throughput trials.

## Prepare the models

Start the Ollama service from the deployment checkout after setting up the [Compose environment](../../README.md#start-the-stack).

```sh
docker compose up -d ollama
./setup.sh
```

`./setup.sh` installs the picked `hf.co/unsloth/flint-v1.1-GGUF:Q8_0`. To download candidates for a comparison, use the profile and optional aliases.

```sh
./setup_candidates.sh flint-v1.1
./setup_candidates.sh flint-v1.1 q4 q6 q8
```

The first command prepares all six models for the Flint screen. The second prepares the three needed for the Flint long-context suite. Check available model-volume space before downloading the full lineup. The [Qwen3.8 Flash Next profile](qwen3.8-flash-next/README.md#prepare-the-models) includes two split GGUF imports. The [Inkling 2 Mini profile](inkling-2-mini/README.md#reproduction-and-evidence) defaults to three general-purpose candidates and offers an opt-in Q8_0 pair for later harness tests. Candidate setup verifies that every requested tag is listed by Ollama. The setup scripts leave model removal to the operator.

If an Ollama pull ends with EOF, the candidate setup script retries up to three times so Ollama can resume from its saved download.

## Run a suite

Run from the repository root. The defaults address the local API and create a unique output directory under `benchmark-runs/`. Use `--out` to name a new directory yourself.

The runner checks that all selected model tags are present before inference. If any are missing, it records them in the run manifest and prints a setup command for those aliases. Use `--models` to run an intentional subset. Completed runs record the installed model digests.

```sh
python3 benchmarks/run.py flint-v1.1 --suite smoke --local-ollama
python3 benchmarks/run.py flint-v1.1 --suite screen --local-ollama
python3 benchmarks/run.py flint-v1.1 --suite long --local-ollama
```

The smoke suite exercises capture and grading on Q8. The screen covers the six Flint variants at 8,192 and 32,768 context tokens and runs coding and native tool-call checks. The long suite measures Q4, Unsloth Q6, and Q8 at 131,072 and 262,144 context tokens. `--models q4 q8` overrides the suite lineup. See the [Flint profile](../../benchmarks/profiles/flint-v1.1.json) for sampling options, repetition counts, and token budgets.

`--local-ollama` asserts that a loopback URL serves Ollama on the runner machine. Use `--url http://OLLAMA_HOST:11434 --ollama-hostname OLLAMA_HOST` for a remote server. For a tunnel, supply the remote hostname even when the URL points to loopback. Every run logs the runner hostname. Remote runs omit Ollama host RAM and swap samples. Pass `--ollama-image` and one or more `--runtime-note` values to record server settings such as GPU/backend, driver, and KV cache type.

On the Ollama host, use `docker compose images ollama` for the image tag and ID. See [Hercules](../hercules.md) for the first test host's deployment configuration.

## Read and archive results

A run contains:

- `run.json` with host identity, Ollama version, selected tags, configuration, source revision and hashes, and completion status.
- `trials.jsonl` with exact prompts, options, tool definitions, and expected answers. `run.json` records the warm-up prompt and thinking override applied to these trials.
- One directory per model with `model.json` for its digest, model details, and optional sampled host RAM and swap, and `results.jsonl` for raw Ollama responses, timings, allocation, and errors.

Summarize one or more runs offline. Each run gets its own tables, including missing trials from interrupted or incomplete runs.

```sh
python3 benchmarks/summarize.py benchmark-runs/SCREEN_RUN_ID benchmark-runs/LONG_RUN_ID
```

Keep one archive per cited run. From the repository root, replace `RUN_ID` with the directory name printed by the runner.

```sh
run_id=RUN_ID
mkdir -p benchmark-archives
tar -czf "benchmark-archives/${run_id}.tar.gz" -C benchmark-runs "$run_id"
sha256sum "benchmark-archives/${run_id}.tar.gz"
```

Store the Markdown report in Git. Keep the raw directory local and store the report-backed archive in Git LFS under `benchmark-archives/*.tar.gz` once an upload and download on the GitLab project have been verified. Use GitLab Generic Packages if LFS is unavailable. In the report, record the archive path or exact package download link and its SHA-256. Keep the local run until you have fetched the stored archive and verified that hash. [GitLab LFS](https://docs.gitlab.com/topics/git/lfs/) · [GitLab Generic Packages](https://docs.gitlab.com/user/packages/generic_packages/)

## Write the report

Use these sections for each comparison:

1. **Decision and scope.** Identify the selected model and intended workload.
2. **Models and environment.** Record tags, digests, hostnames, hardware, Ollama version and image, backend, and runner where available.
3. **Method.** Record suites, code revision, grader version, settings, prompt and generation budgets, repetition counts, and warm-up and cache handling.
4. **Results and failures.** Include sample counts, throughput and wall time, allocated context and actual input tokens, memory and allocation, coding and tool-call scores, and errors.
5. **Interpretation and limits.** Explain the practical trade-offs and the limits of comparing different model versions, runners, or hosts.
6. **Reproduction and evidence.** Give the commands, run IDs, archive locations, and checksums.

See the [Flint 1.1 report](flint-v1.1/report.md), [Qwen3.8 Flash Next comparison](qwen3.8-flash-next/README.md), and [Inkling 2 Mini comparison](inkling-2-mini/README.md).
