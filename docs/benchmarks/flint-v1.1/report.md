# Flint 1.1 on Hercules

**Status** — Awaiting new runs on Hercules.

## Decision and scope

The selected model for local coding is `hf.co/unsloth/flint-v1.1-GGUF:Q8_0`. The retest will measure its response quality, end-to-end latency, and memory behavior against the other Flint candidates, with a follow-up at the context sizes used for long coding sessions.

## Models and environment

| Alias | Model | Runs |
| --- | --- | --- |
| `q4` | `flint-1.1:40b-a2b-q4_K_M` | Screen, long |
| `q6` | `hf.co/unsloth/flint-v1.1-GGUF:UD-Q6_K_XL` | Screen, long |
| `q6-mixed` | `hf.co/AtomicChat/Flint-v1.1-GGUF:Flint-v1.1-Q6-Mixed.gguf` | Screen |
| `q8` | `hf.co/unsloth/flint-v1.1-GGUF:Q8_0` | Smoke, screen, long |
| `nvfp4-v1` | `flint:40b-a2b-gguf-nvfp4` | Screen, historical baseline |
| `q4-v1` | `flint:40b-a2b-q4_1` | Screen, historical baseline |

The target is [Hercules](../../hercules.md), the AMD Strix Halo host running the Vulkan Ollama deployment. Actual host identity, image, runtime settings, and model digests will come from the new runs.

## Method

The screen runs two throughput trials per model at each of 8,192 and 32,768 context tokens, with a 512-token generation cap. It also runs six coding questions and two native tool-call checks per model at 8,192 context and a 4,096-token generation cap. The long suite runs two throughput trials per finalist at 131,072 and 262,144 context tokens with a 1,024-token generation cap. The profile uses temperature 0, seed 42, and Ollama's default thinking behavior.

Before each throughput trial, the runner clears the previous model session and warms the model with a short unrelated prompt at the requested context. It records cold model load from the warm-up and wall time for the measured request separately. The grader handles explicit inline reasoning markers and checks final JSON and structured tool calls. [Flint profile](../../../benchmarks/profiles/flint-v1.1.json) · [Original benchmark discussion](https://chatgpt.com/c/6b166867-96f4-83e8-8425-951b9865a0a2)

## Results and failures

Pending the screen and long-context run archives.

## Interpretation and limits

The two Flint 1.0 variants provide historical baselines. Model version, packaging, and Ollama inference runner can all affect performance. The coding and tool-call cases are smoke tests. Long-context throughput uses synthetic prompts, so report the input token counts actually observed for each context allocation.

## Reproduction and evidence

On Hercules, from the deployment checkout with Ollama running and idle:

```sh
./setup_candidates.sh flint-v1.1
python3 benchmarks/run.py flint-v1.1 --suite smoke --local-ollama
python3 benchmarks/run.py flint-v1.1 --suite screen --local-ollama
python3 benchmarks/run.py flint-v1.1 --suite long --local-ollama
```

Use the [runbook](../README.md#read-and-archive-results) to summarize and archive the screen and long runs. Run IDs, archive locations, and hashes are pending.
