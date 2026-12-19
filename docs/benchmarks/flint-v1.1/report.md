# Flint 1.1 on Hercules · 2026-12-19

## Decision and scope

Keep `hf.co/unsloth/flint-v1.1-GGUF:Q8_0` as the selected model for local coding. On Hercules it completed both trials at a 262,144-token allocation with about 142K input tokens and 100% Ollama-reported GPU allocation. At that allocation, median response time was 290.96 s for Q8, 273.70 s for Q4, and 295.78 s for Unsloth Q6. Q8 passed five of six coding checks and both tool-call checks. Q4 passed all eight checks and had the shortest median response time among the finalists at every tested allocation. [Run archives](#reproduction-and-evidence)

## Models and environment

Hercules ran both the benchmark and Ollama locally. The run manifests identify an AMD Ryzen AI Max+ 395 with Radeon 8060S, Linux `7.0.0-44-generic`, 122.83 GiB RAM, and 8.00 GiB swap. Both runs used Ollama `0.40.23` and image `ollama/ollama:latest` with ID `sha256:fd07cd63f1f4bd2243d7d85d1b1b0ab89404ce29f21ad87128bf5e75426c93d8`. The deployment config enables Vulkan/RADV, Flash Attention, and a `q8_0` KV cache. The active driver version and KV cache settings are unrecorded in the run manifests. [Host profile](../../hercules.md) · [Compose settings](../../../docker-compose.yml)

| Alias      | Ollama tag                                                  | Model digest                                                       | Size (GB) | Runner reported by Ollama |
| ---------- | ----------------------------------------------------------- | ------------------------------------------------------------------ | --------: | ------------------------- |
| `q4`       | `flint-1.1:40b-a2b-q4_K_M`                                  | `30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28` |     24.17 | `llamacpp`                |
| `q6`       | `hf.co/unsloth/flint-v1.1-GGUF:UD-Q6_K_XL`                  | `31ba1c3e7eba7c0ffec55920661a0192b874fdeeb3a37c2bacfde98462693db0` |     36.37 | Unrecorded                |
| `q6-mixed` | `hf.co/AtomicChat/Flint-v1.1-GGUF:Flint-v1.1-Q6-Mixed.gguf` | `f561aec3dcc7c6c72a9577802b0161091253a59209ebaf568c7fac1353146af7` |     37.15 | Unrecorded                |
| `q8`       | `hf.co/unsloth/flint-v1.1-GGUF:Q8_0`                        | `da3201655b0746d720a5fb214b6bc7aa16c21b51a4cf760a6c951c10c2ab1286` |     42.35 | Unrecorded                |
| `nvfp4-v1` | `flint:40b-a2b-gguf-nvfp4`                                  | `9543f736310ddf3daee4f3d5467229d0ac16cdc3d58339a97eecac1c27d37872` |     22.86 | `llamacpp`                |
| `q4-v1`    | `flint:40b-a2b-q4_1`                                        | `10f49bd042a0401ab9e976957f83ddde12b7bed4c30459b8ac3157cf872b4509` |     25.99 | `llamacpp`                |

*Runner note.* **Unrecorded** means Ollama omitted `details.runner` from its `/api/show` response. The benchmark saves that response in full in `model.json`. The API reference leaves this field unspecified. [Ollama API reference](https://docs.ollama.com/api-reference/show-model-details)

## Method

- **Screen.** Six models, two throughput trials each at 8,192 and 32,768 tokens, and a 512-token output cap. Each model also answered six coding questions and two native tool-call checks at an 8,192-token allocation with a 4,096-token output cap.
- **Long.** Q4, Unsloth Q6 and Unsloth Q8, two throughput trials each at 131,072 and 262,144 tokens, with a 1,024-token output cap.
- **Controls.** Temperature 0, seed 42, and model-default thinking behavior. Before each throughput trial, the runner unloaded the model and sent a short warm-up at the target allocation. The measured wall time excludes that warm-up. Prefill rates use uncached prompt tokens. Grader v2 checks the final JSON type and value or the structured tool name and arguments.
- **Run coverage.** The screen and long runs both completed using the same source commit and Ollama image. They captured all 36 throughput trials and 48 scored checks. [Flint profile](../../../benchmarks/profiles/flint-v1.1.json) · [Run archives](#reproduction-and-evidence)

## Results and failures

### Screen throughput

Rates and wall times are medians of two trials per model and allocation. Every throughput response reached 512 output tokens. Actual input was 4,248–4,249 tokens at 8K and 17,534–17,535 at 32K.

| Model               | 8K prefill (t/s) | 8K decode (t/s) | 8K wall (s) | 32K prefill (t/s) | 32K decode (t/s) | 32K wall (s) |
| ------------------- | ---------------: | --------------: | ----------: | ----------------: | ---------------: | -----------: |
| Q4                  |         1,370.39 |           74.03 |       10.04 |          1,249.90 |            65.47 |        21.90 |
| Unsloth Q6          |         1,297.05 |           55.78 |       12.48 |          1,193.27 |            52.06 |        24.57 |
| AtomicChat Q6-Mixed |         1,314.36 |           56.44 |       12.32 |          1,204.23 |            52.31 |        24.39 |
| Unsloth Q8          |         1,359.65 |           54.30 |       12.58 |          1,257.11 |            50.88 |        24.06 |
| Flint 1.0 NVFP4     |         1,234.18 |           64.33 |       11.42 |          1,133.75 |            58.20 |        24.31 |
| Flint 1.0 Q4_1      |         1,540.05 |           75.41 |        9.57 |          1,372.62 |            66.76 |        20.49 |

### Coding and tool-call checks

| Model               | Coding passed | Tool calls passed | Median correct coding response (s) | Median correct tool call (s) |
| ------------------- | ------------: | ----------------: | ---------------------------------: | ---------------------------: |
| Q4                  |           6/6 |               2/2 |                              12.01 |                         0.92 |
| Unsloth Q6          |           6/6 |               2/2 |                              21.99 |                         1.29 |
| AtomicChat Q6-Mixed |           6/6 |               2/2 |                              12.68 |                         1.19 |
| Unsloth Q8          |           5/6 |               2/2 |                              14.33 |                         1.27 |
| Flint 1.0 NVFP4     |           5/6 |               2/2 |                               8.45 |                         1.25 |
| Flint 1.0 Q4_1      |           5/6 |               2/2 |                               5.58 |                         0.96 |

All three misses were on `python-aliasing`. Q8 and NVFP4 returned the expected nested list inside a JSON string. Flint 1.0 Q4_1 returned malformed JSON. Each median uses that model's passing cases, so it can cover a different set of tasks across models. The screen recorded zero truncated scored responses, request errors, or missing trials. [Screen archive](../../../benchmark-archives/flint-screen-20261219T012405Z.tar.gz)

### Long-context throughput

The allocated context matched the request on every trial. Each row summarizes two responses with 1,024 output tokens. Load measures Ollama's reported load duration on the warm-up. Wall time is for the subsequent measured response.

| Model      | Allocated context | Actual input tokens | Prefill (t/s) | Decode (t/s) | Load (s) | Wall (s) |
| ---------- | ----------------: | ------------------: | ------------: | -----------: | -------: | -------: |
| Q4         |           131,072 |              70,224 |        926.53 |        46.79 |    20.06 |    97.85 |
| Unsloth Q6 |           131,072 |              70,223 |        842.44 |        39.32 |    28.67 |   109.83 |
| Unsloth Q8 |           131,072 |              70,223 |        809.63 |        38.05 |    35.26 |   113.81 |
| Q4         |           262,144 |             142,423 |        588.55 |        33.21 |     6.36 |   273.70 |
| Unsloth Q6 |           262,144 |             142,422 |        548.35 |        28.62 |     6.85 |   295.78 |
| Unsloth Q8 |           262,144 |             142,422 |        560.62 |        28.11 |    11.34 |   290.96 |

### Memory

Ollama reported 100% GPU allocation for all 84 executed requests, calculated as `size_vram / size`. The table shows host-wide measurements sampled every 0.5 s, including pre-existing swap usage. Long-suite figures cover both context allocations together.

| Model               | Screen min. available RAM (GiB) | Screen peak swap used (GiB) | Long min. available RAM (GiB) | Long peak swap used (GiB) |
| ------------------- | ------------------------------: | --------------------------: | ----------------------------: | ------------------------: |
| Q4                  |                           96.80 |                        1.18 |                         91.31 |                      1.18 |
| Unsloth Q6          |                           85.87 |                        1.18 |                         81.37 |                      1.19 |
| AtomicChat Q6-Mixed |                           85.13 |                        1.19 |                             — |                         — |
| Unsloth Q8          |                           80.25 |                        1.19 |                         75.77 |                      1.27 |
| Flint 1.0 NVFP4     |                           98.70 |                        1.19 |                             — |                         — |
| Flint 1.0 Q4_1      |                           96.33 |                        1.19 |                             — |                         — |

## Interpretation and limits

- At the 256K allocation, Q8 decoded about 1.8% slower than Unsloth Q6 and processed the prompt about 2.2% faster. Its median wall time was 4.82 s shorter. Q8 used about 6 GB more model storage and had a 5.60 GiB lower minimum of available host RAM in the long suite.
- Flint 1.1 Q4 recorded the shortest median wall time among the three finalists at all four allocations. It also passed every coding and tool-call case. Q8's selected status reflects the deployment choice and measured ability to run the target workload, with a remaining structured-output miss in this screen.
- The long suite filled roughly 54% of the 256K allocation with actual input. It measured throughput on synthetic source and left full-window input and long-context answer quality unmeasured. The eight quality checks were single-turn smoke tests.
- The Flint 1.0 entries are historical baselines. Ollama reported `llamacpp` and a renderer/parser template for the library builds. The Hugging Face builds used a GGUF chat template, with runner unrecorded. Model release, packaging, and serving paths can all contribute to the differences. Two trials per context limit timing comparisons, especially where warm-up load times vary. [Run archives](#reproduction-and-evidence)

## Reproduction and evidence

The two run archives are tracked with Git LFS. Both matched the [SHA256SUMS manifest](../../../benchmark-archives/SHA256SUMS). Each contains `run.json`, `trials.jsonl`, model metadata, and the original responses.

| Run and archive                                                                                     | Started (UTC)       | Source commit | Coverage                                                   | SHA-256                                                            |
| --------------------------------------------------------------------------------------------------- | ------------------- | ------------- | ---------------------------------------------------------- | ------------------------------------------------------------------ |
| [`flint-screen-20261219T012405Z`](../../../benchmark-archives/flint-screen-20261219T012405Z.tar.gz) | 2026-12-19 01:27:45 | `2418b21`     | All six models, 24 throughput trials and 48 scored checks. | `ad45258cb866bc5d6add28dd840fc91cc162e15494ebdb2291fb18d7ded06b71` |
| [`flint-long-20261219T012405Z`](../../../benchmark-archives/flint-long-20261219T012405Z.tar.gz)     | 2026-12-19 01:52:04 | `2418b21`     | All three finalists, 12 throughput trials.                 | `227223ab4b7a9cd2797229d9a18bad6a26460e8fc3ef33ec6272f7f938d51ceb` |

Verify the archives and regenerate the per-run tables from the repository root.

```sh
(cd benchmark-archives && sha256sum -c SHA256SUMS)
mkdir -p benchmark-runs
tar -xzf benchmark-archives/flint-screen-20261219T012405Z.tar.gz -C benchmark-runs
tar -xzf benchmark-archives/flint-long-20261219T012405Z.tar.gz -C benchmark-runs
python3 benchmarks/summarize.py \
  benchmark-runs/flint-screen-20261219T012405Z \
  benchmark-runs/flint-long-20261219T012405Z
```

Run these commands for a fresh comparison on an idle Hercules deployment at `2418b21` or later.

```sh
./setup_candidates.sh flint-v1.1
image=$(docker inspect --format '{{.Config.Image}} {{.Image}}' "$(docker compose ps -q ollama)")
python3 benchmarks/run.py flint-v1.1 --suite screen --local-ollama --ollama-image "$image"
python3 benchmarks/run.py flint-v1.1 --suite long --local-ollama --ollama-image "$image"
```

The runner recorded the exact prompts and options in both archives. [Benchmark runbook](../README.md)
