# Qwen3.8 Flash Next quantization benchmark

## Decision and scope

Compare the official Q4 baseline and two smaller Unsloth quantizations for local coding and tool use. The comparison measures answer accuracy, latency, and memory headroom at the target context lengths. The choice is pending measured runs.

## Models and environment

| Alias | Ollama tag | Source |
| --- | --- | --- |
| `q4` | `qwen3.8-flash-next:125b-a6b-q4_K_M` | [Ollama library](https://ollama.com/library/qwen3.8-flash-next:125b-a6b-q4_K_M) |
| `iq4` | `qwen3.8-flash-next:ud-iq4-xs` | [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f547710bbef973955bfaeaa89ad8e31ccae9e67c/UD-IQ4_XS) |
| `iq3` | `qwen3.8-flash-next:ud-iq3-xxs` | [Unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f547710bbef973955bfaeaa89ad8e31ccae9e67c/UD-IQ3_XXS) |

[Hercules](../../hercules.md) is the original comparison host. Use the direct Ollama endpoint and the [shared runbook](../README.md#run-a-suite) to record the actual runner hostname, Ollama hostname, image, and runtime settings. For a comparison on a different machine, use a fresh run ID.

### Prepare the models

From the deployment checkout with Ollama running:

```sh
./setup_candidates.sh qwen3.8-flash-next
```

Pass `q4`, `iq4`, or `iq3` after the profile to prepare a subset. The Unsloth imports use the `qwen3.8` renderer and `qwen3.5` parser. Setup reuses existing weights when it repairs an imported model's renderer or parser. For new imports, install the Hugging Face CLI (`hf`) on the host and use an Ollama image that supports split GGUF imports. The script downloads the three shards for each quantization at the pinned revision into `ollama_data/imports/qwen3.8-flash-next/` and retains them. Budget space for both the downloads and the imported models. Verify the actual installed digests in the run metadata. [Ollama split GGUF import](https://github.com/ollama/ollama/blob/main/docs/import.mdx#importing-a-gguf-model) · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

## Method

| Suite | Context | Output budget | Cases per model | Repetitions |
| --- | ---: | ---: | --- | ---: |
| `quick` | 32,768 | 8,192 | 9 coding, reasoning, tool-selection, and retrieval cases in total | 1 |
| `full` | 32,768 | 8,192 | 14 cases in the same categories | 3 |
| `long` | 262,144 | 8,192 | 1 retrieval case with records spaced through a synthetic prompt | 1 |

Every request uses the same [profile sampling settings](../../../benchmarks/profiles/qwen3.8-flash-next.json), explicit `xhigh` thinking by default, and `draft_num_predict: 0` to disable MTP. The runner checks the renderer, parser, and advertised thinking level before a model is scored. For suites with a tool case, it also checks for native tool support. Models run one at a time, staying loaded between cases and unloading between variants. Each request starts a fresh chat and the raw response records token counts, cache counters when available, and elapsed time.

## Results and failures

Pending new benchmark runs. The original `qwen-benchmark` branch and the [benchmark discussion](https://chatgpt.com/c/6b211869-d45c-83ec-82ca-10cb7cdc39a9) supply the workload and settings.

## Interpretation and limits

The text workloads check final JSON answers and structured tool selection. They cover single-turn requests and include a synthetic retrieval prompt. Compare observed input token counts and allocated context when interpreting the long suite. Host RAM and swap samples measure the entire Ollama host. Ollama-reported allocation is a separate measurement.

## Reproduction and evidence

To test a single variant and generate a Markdown report, use the same alias at setup and runtime. This example uses `iq3`.

```sh
./setup_candidates.sh qwen3.8-flash-next iq3
run_dir="benchmark-runs/qwen-iq3-$(date -u +%Y%m%dT%H%M%SZ)"
python3 benchmarks/run.py qwen3.8-flash-next --suite quick --models iq3 --local-ollama --out "$run_dir"
python3 benchmarks/summarize.py "$run_dir" > "$run_dir/report.md"
```

For a comparison, run the default three-model quick screen first. Run the full and long suites after verifying the quick results. Use `--models iq4 iq3` to select both imported variants.

```sh
python3 benchmarks/run.py qwen3.8-flash-next --suite quick --local-ollama
python3 benchmarks/run.py qwen3.8-flash-next --suite full --local-ollama
python3 benchmarks/run.py qwen3.8-flash-next --suite long --local-ollama
```

Use the [shared runbook](../README.md#read-and-archive-results) to generate the offline summary and archive each run. Run IDs, model digests, archive locations, and checksums are pending.
