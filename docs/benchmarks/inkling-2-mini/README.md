# Inkling 2 Mini benchmark

## Decision and scope

Inkling 2 Mini is a candidate for both model decisions.

- **General-purpose agent model.** Screen the three unadapted variants for coding, reasoning, retrieval, and tool selection. Validate the finalists on representative agent tasks before selecting one.
- **Harness-adapted model.** Evaluate Harness Hub's Pi-adapted Q8_0 in the intended harness against an unadapted Q8_0 control and the general-purpose finalist. A pick can differ between Pi and OMP.

The historical Ollama runs put IQ4 with drafting on the speed shortlist and UD8 on the accuracy shortlist. The Pi-adapted model passed its direct API smoke test and remains a harness candidate. Both decisions are pending.

## Models and environment

| Alias   | Benchmark Ollama tag            | Weights                                                                                                           | Historical Ollama digest prefix |
| ------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| `iq4`   | `inkling-2-mini:26b-a5b-iq4_NL` | [Ollama IQ4_NL with DFlash](https://ollama.com/library/inkling-2-mini:26b-a5b-iq4_NL)                             | `7a228e6f7e55`                  |
| `ud4`   | `inkling-bench:ud4`             | [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-Q4_K_XL.gguf) | `bace40d52fcb`                  |
| `ud8`   | `inkling-bench:ud8`             | [Unsloth UD-Q8_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-Q8_K_XL.gguf) | `cf93aa137513`                  |
| `base8` | `inkling-bench:base8`           | [ggml-org unadapted Q8_0](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-Q8_0.gguf) | Unmeasured                      |
| `pi8`   | `inkling-bench:pi8`             | [Harness Hub Pi-adapted Q8_0](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF)                  | `c90ef01bea61`                  |

The December 12 archives record Ollama `0.40.21`, the `llamacpp` runner, a loopback API URL, and full model digests in `metadata.json`. The original discussion identifies a 128 GB Strix Halo machine. Runner and server hostnames, image ID, backend, and KV cache settings are unrecorded in the archives. Log the actual deployment settings for new runs. [Original discussion](https://chatgpt.com/c/6b1bc06f-455c-83ee-b828-9e06190f1ce1) · [Hercules host notes](../../hercules.md)

## Method

**Historical runs.** Benchmark revision 2 used high thinking, temperature `0.6`, seed `20261211`, and nine quick cases or 24 full cases. Full runs used three repetitions. Most runs capped generation at 4,096 tokens. `inkling-32k-8k-output` used 8,192. The cases covered coding, debugging, instruction following, reasoning, and tool selection via direct Ollama calls. The archives preserve the benchmark's per-trial records and original grades. The benchmark source revision and explicit warm-up and cache policy are unrecorded.

**Repository reruns.** The [Inkling profile](../../../benchmarks/profiles/inkling-2-mini.json) uses high thinking, temperature `1.0`, `top_p: 1.0`, `top_k: 0`, and neutral sampling penalties. It reuses the Qwen profile's synthetic chat cases and the shared runner and grader. Each case uses a fresh chat. Models load one at a time and unload after their cases. The runner records cache counters when Ollama reports them and has no separate warm-up for these chat suites. Each run captures the code revision, source hashes, and grader version.

| Suite   | Context | Output budget |      Cases × repeats per model | Draft tokens |
| ------- | ------: | ------------: | -----------------------------: | -----------: |
| `quick` |  32,768 |         4,096 |                          9 × 1 |            0 |
| `full`  |  32,768 |         4,096 |                         14 × 3 |            0 |
| `draft` |  32,768 |         4,096 |    14 × 3, IQ4 only by default |            4 |
| `long`  | 262,144 |         8,192 | 1 synthetic retrieval case × 1 |            0 |

**Harness evaluation.** Start with `base8` and `pi8` using the same harness version, prompts, tools, reasoning effort, context and output budgets, and draft setting. Harness Hub used high reasoning, temperature `1.0`, a roughly 128K context, and a 32K per-turn output cap. Include the general-purpose finalist for the deployment decision. Run OMP and Pi comparisons independently and record the actual context reported by both Ollama and the harness. Measure tasks solved, wall time and output tokens per task, tool errors and retries, and compaction or truncation events. [Harness setup discussion](https://chatgpt.com/c/6b0e8601-9f58-83ec-a9c9-a8c802454083) · [Harness Hub model card](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF)

## Results and failures

Historical results below use archived per-trial grades. Rates, latency, and Ollama-reported allocation are medians over trials with a final response. `Length` counts predictions that hit the generation cap with an empty final answer. `Wrong` counts parsed responses marked incorrect. The retained full runs used 80–252 input tokens per trial.

| Run ID                       | Model | Allocated context | Correct / trials | Length | Wrong | Prefill t/s | Decode t/s | Wall s | Reported allocation GiB |
| ---------------------------- | ----- | ----------------: | ---------------: | -----: | ----: | ----------: | ---------: | -----: | ----------------------: |
| `inkling-32k-no-draft`       | UD8   |            32,768 |            72/72 |      0 |     0 |      137.35 |      19.53 |  22.41 |                   21.21 |
| `inkling-32k-no-draft`       | UD4   |            32,768 |            69/72 |      3 |     0 |      212.58 |      31.15 |  13.05 |                   16.73 |
| `inkling-32k-no-draft`       | IQ4   |            32,768 |            69/72 |      2 |     1 |      235.67 |      32.58 |  12.58 |                   16.73 |
| `inkling-iq4-32k-with-draft` | IQ4   |            32,768 |            69/72 |      3 |     0 |      223.71 |      41.39 |  10.26 |                    1.40 |
| `inkling-pi8-32k`            | Pi8   |            32,768 |            71/72 |      1 |     0 |      205.86 |      27.70 |  12.37 |                   26.13 |
| `inkling-256k-no-draft`      | UD8   |           262,144 |            72/72 |      0 |     0 |      139.24 |      19.58 |  22.42 |                   22.52 |
| `inkling-256k-no-draft`      | UD4   |           262,144 |            71/72 |      1 |     0 |      211.84 |      31.12 |  13.21 |                   19.94 |
| `inkling-256k-no-draft`      | IQ4   |           262,144 |            69/72 |      2 |     1 |      236.36 |      32.52 |  12.60 |                   19.94 |

In `inkling-quick-v3`, all four variants passed 9/9 cases each. In `inkling-32k-8k-output`, UD4 passed 71/72 with one length failure, and IQ4 passed 69/72 with two length failures and one wrong answer. The length failures in the table and the 8K rerun were all on the React state-update case. The historical `inkling-32k-with-draft` archive records `draft: off` and is excluded from the draft comparison. Compare `inkling-iq4-32k-with-draft` with the IQ4 row from `inkling-32k-no-draft`.

Repository suites and end-to-end harness runs are pending. The historical archives contain no host RAM or swap samples, matched base8 result, or Pi8 256K run. Ollama was unavailable on the `FW13` checkout runner during integration, so setup and inference on Hercules remain unverified for this profile.

## Interpretation and limits

- IQ4 with draft decoded faster and returned final responses sooner than IQ4 with draft off on the archived 32K workload, with 69/72 correct in both runs. The draft-run allocation reading of 1.40 GiB is far below the 16.73 GiB reported for the same tag without drafting. Memory headroom needs a server-side check with host RAM and swap samples. `inkling-iq4-32k-with-draft`, `inkling-32k-no-draft`
- UD8 passed all archived full cases at both allocations. Because the prompts topped out at 252 input tokens, the 256K run establishes performance with that allocation on short requests. Retrieval across a long prompt remains unmeasured. `inkling-32k-no-draft`, `inkling-256k-no-draft`
- Pi8's direct API score includes neither the harness loop nor the matched unadapted Q8_0 control. The quantization, prompt rendering, and benchmark settings matter when comparing it with other results. `inkling-pi8-32k`
- The repository profile changes the prompts and sampling temperature. Compare new results within the same suite and settings. The synthetic cases cover single-turn text and tool selection. Real agent sessions, tool execution and recovery, and visual workloads remain unmeasured.

## Reproduction and evidence

On the Ollama host, from the deployment checkout with the Compose service running:

```sh
./setup_candidates.sh inkling-2-mini
python3 benchmarks/run.py inkling-2-mini --suite quick --local-ollama
python3 benchmarks/run.py inkling-2-mini --suite full --local-ollama
python3 benchmarks/run.py inkling-2-mini --suite draft --local-ollama
python3 benchmarks/run.py inkling-2-mini --suite long --local-ollama
```

Setup defaults to IQ4, UD4, and UD8. It builds the Hugging Face aliases with Ollama's native `inkling2` renderer and parser and retains any projector blobs supplied by the source. The IQ4 registry model already includes those settings and its drafter. Use an Ollama build that serves Inkling and reports the renderer, parser, and high thinking in `/api/show`. Allow disk space for the weights and record the installed digests.

For the later harness comparison, prepare the matched Q8_0 pair and check native Ollama chat and tool selection before running it in the harness:

```sh
./setup_candidates.sh inkling-2-mini base8 pi8
python3 benchmarks/run.py inkling-2-mini --suite quick --models base8 pi8 --local-ollama
```

Use the [shared runbook](../README.md#read-and-archive-results) to summarize each new run, retain its raw responses, and verify uploaded archives. The historical ZIPs below are byte-for-byte copies in the local `benchmark-runs/inkling-legacy/` directory. The [original comparison chat](https://chatgpt.com/c/6b1bc06f-455c-83ee-b828-9e06190f1ce1) holds the same attachments. Each ZIP includes `metadata.json`, `results.jsonl`, and `summary.csv`. Repository archive upload is pending.

| Run ID / ZIP basename        | SHA-256                                                            |
| ---------------------------- | ------------------------------------------------------------------ |
| `inkling-quick-v3`           | `91d135f269fbe6de19eb99451777f4e70ea1f56b31d8b7ece750b3c6f5fe44c0` |
| `inkling-32k-no-draft`       | `44f7bfb240cf9698a4308c837b759bea538072ad3c8ca25f5bdc8ea40048e499` |
| `inkling-32k-with-draft`     | `bfd8502236157cb27b4f155a80c9219d67d7331ac26f6ddd125c6973f38b46f5` |
| `inkling-256k-no-draft`      | `15d31fbd940d5eeeddf7f4d993b2ea44de74ad6ca3c0ba5d0490d3f4cb99eec8` |
| `inkling-32k-8k-output`      | `c39a5a3eaf6718a78e8b67e7ce8d96eebe638e3510ab012e2419e98ef223a3ca` |
| `inkling-iq4-32k-with-draft` | `45279c02e2893d5a78be1e987b630016fa5c8a8b66259c41dbf57a20379cf7bc` |
| `inkling-pi8-32k`            | `e364898af9979077d87ac54dbc182d4e8cac72fe3c387de96cb03d8abd020d4a` |
