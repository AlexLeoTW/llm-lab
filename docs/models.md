# Selected Ollama models

| Ollama tag                           | Use                      | Status   | Why it was picked                                                                                                                                                      | Evidence                                            |
| ------------------------------------ | ------------------------ | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `hf.co/unsloth/flint-v1.1-GGUF:Q8_0` | Local coding on Hercules | Selected | Higher weight precision fits the available memory. The December 19 benchmark completed both trials at a 262,144-token allocation, with 142,422 input tokens per trial. | [Flint 1.1 report](benchmarks/flint-v1.1/report.md) |

Run `./setup.sh` from the repository root to install the selected deployment model. [Setup script](../setup.sh)

## Flint 1.1 for coding agents

On a fresh checkout of a host configured for this repo's Docker Compose stack, run `./setup_agent.sh`. It needs Docker Compose and Python 3. If Compose credentials are missing on a fresh checkout, it uses OpenSSL to generate a private `.env`. It starts Ollama, pulls Flint Q8 if the weights are missing, and creates `flint-1.1:40b-a2b-q8-agent` from the local Q8 weights. On subsequent runs it displays the parameters of the existing agent model. [Agent setup script](../setup_agent.sh)

Select `flint-1.1:40b-a2b-q8-agent` in your agent harness. The alias requests a 262,144-token context and leaves the generation limit to the client. If your harness asks for a maximum output length, use 32,768 tokens for the planned coding workload. The alias inherits the base model's chat template. The benchmark measured long-context throughput on the Q8 base model, with agent-harness compatibility still to be verified. [Flint 1.1 report](benchmarks/flint-v1.1/report.md)

## Recording future picks

The [Inkling 2 Mini comparison](benchmarks/inkling-2-mini/README.md) tracks the general-purpose agent candidates and the later Pi-adapted evaluation.

When selecting another model, add its exact Ollama tag, intended use, reason, and supporting report. Mark a replaced pick as **Retired** and keep its row for reference.
