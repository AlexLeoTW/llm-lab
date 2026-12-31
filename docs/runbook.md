# Benchmark runbook

Run everything from the repository root on the Ollama host (Hercules), with `uv run lab …`. Every command prints `--help`, accepts `--json`, and, when a terminal is attached, asks for missing arguments. Commands that change the host or the repository (`setup`, `select`, `pin`, `publish`, `cleanup`, `new`) show a dry run first and act only with `--yes`.

To type `lab` instead of `uv run lab`, add `alias lab='uv run --project /path/to/host-repo/lab lab'` to your shell profile, where `host-repo` is the checkout that holds the lab as a submodule; the commands below use the short form.

The lab looks for the Compose project that runs Ollama, and its `ollama_data/`, in the repository that holds the lab as a submodule, and otherwise in its own root. If they live elsewhere, copy [lab.local.example.toml](../lab.local.example.toml) to `lab.local.toml` and set `compose_dir`; set `host` to record a name other than the system hostname. Git ignores the file. Setup scripts find the folder with `python3`, which must be 3.11 or newer; `uv run` provides one even when the system's is older.

### Set up a host

In the repository that holds the lab as a submodule at `lab/`:

```sh
git submodule update --init
git -C lab switch main        # lab publish needs a branch
git -C lab remote set-url --push origin git@github.com:AlexLeoTW/llm-lab.git
cp lab/lab.local.example.toml lab/lab.local.toml    # then list private strings
```

Set `branch = main` and `update = merge` for the submodule in `.gitmodules`, so `git submodule update` leaves the lab on its branch. Raw runs live in `lab/runs/`: `git submodule deinit -f` or deleting `lab/` destroys any that are not published. A published run makes the host repository show `lab` as modified; commit that only when a pick changes.

## The cycle

| Step | Command | Who decides |
| --- | --- | --- |
| 1. Shortlist quants | `lab quants unsloth/Model-GGUF --context 262144` | Agent or person: which quants are worth testing |
| 2. Add the family | `lab new model-x --summary … --candidate q4=… --candidate q8=…` | Agent or person: aliases, labels, sampling from the model card |
| 3. Validate the folder | `lab check model-x` | CLI |
| 4. Install candidates | `lab setup model-x --yes` | CLI runs each `candidates/<alias>/setup.sh` |
| 5. Benchmark | `lab bench model-x screen`, then `lab bench model-x long --models …` | Agent or person: which finalists go to the long suite |
| 6. Publish each run | `lab publish RUN_ID --yes` | CLI archives, commits, and pushes |
| 7. Report | `lab report model-x`, write the editorial sections, `lab report model-x --check` | Agent or person: the verdict and its reasons |
| 8. Pick | `lab select model-x q8 --as agent --param temperature=1.0 --use "Coding agents" --yes` | Agent or person: the pick and its parameters; the CLI pins its weights |
| 9. Clean up | `lab cleanup model-x --yes` | CLI removes what no served tag needs |

In the repository that holds the lab, regenerate that host's page and commit it together with the new lab version, so one merge request shows what the host will run:

```sh
lab registry --host hercules --out ../docs/models.md   # from the lab folder
```

Each pick belongs to one host. `lab select` assigns it to this machine, or to the host in `--host`; from another machine, add `--no-install` and run `lab setup FAMILY --serve NAME --yes` on that host.

On the laptop, `git pull` brings back the published runs, reports, and registry.

After a pick changes, update [omp/models.yml](../omp/models.yml), the Oh My Pi config for the served tags, by hand. `uv run pytest tests/test_omp.py` fails when its tags, context, output cap, or default thinking level do not match the served tags.

Also update the Results tables in the [README](../README.md) by hand, for models and roles, in the same pull request as the pick. Nothing checks them. `lab select` and `lab registry` update only `docs/models.md`.

## Hosts

[hosts/](../hosts) declares each machine that serves models: `name` as recorded in its runs, one line of `hardware`, and optionally `model_memory_gib`, the default budget of `lab quants`. A machine is matched by its hostname, or by `host` in `lab.local.toml`. Preflight warns when it matches none, because reports group runs by that name.

Speed and memory depend on the machine. When a family has summary runs from several hosts, its report shows a separate At a glance table and set of charts for each, and never ranks candidates across hosts.

## Model folders

```
models/<family>/
  model.toml                 candidates, suites, sampling, what preflight expects, pinned weights
  candidates/<alias>/setup.sh   the exact install steps, on top of scripts/lib.sh
  candidates/<alias>/Modelfile  when a candidate is rebuilt (renderer, parser, shards)
  serve/<name>/Modelfile     a picked tag: FROM the candidate plus tuned parameters
  serve/<name>/setup.sh
  runs/*.tar.gz, SHA256SUMS  archived runs in Git LFS (legacy Inkling runs are .zip)
  report.md, facts.json, charts/*.svg   generated by lab report, plus editorial text
```

Setup scripts call a handful of helpers from [scripts/lib.sh](../scripts/lib.sh): `pull`, `create`, `create_from`, and `hf_download`. `pull` skips installed tags, so re-running a script never swaps in newer weights than the ones benchmarked. Declare any `ollama_data/imports/…` folder a script creates in the candidate's `imports` list, so cleanup can remove it.

Suites pick case sets from the shared library in [lab/cases](../lab/cases): `throughput`, `coding-answer`, `tool-call`, `chat-quick`, `chat-extra`, `coding-hard`, `retrieval`, `vision`, `omp-judge`, `omp-title`, `omp-caption`, and `translate`. Families that use the same sets can be compared.

The chat sets saturate on current models, so use them to catch broken builds, not to rank quants. `coding-hard` generates tasks with computed answers: `params = { count = 2, levels = [1, 2, 3] }` gives 30, two per template and level. Levels 1 to 3 proved too easy in trial runs; levels 4 to 6 are the same tasks at greater length, and need at least 32K output tokens in a 64K context. Raise `count` for more distinct tasks (earlier ones stay the same), and drop levels the best quant always passes or always fails. `repeats` asks the same tasks again.

`omp-judge` is for models that pick a reasoning level for [Oh My Pi](https://github.com/can1357/oh-my-pi), not for coding models. It asks OMP's own question about the 60 prompts in [judge.toml](../lab/cases/judge.toml), with the `low` to `xhigh` levels, without `high`, and without `medium`. Models with Ollama's `decision` capability answer through `/v1/systemone`, all others through `/api/chat`. The labels are opinions, so review them before you trust a ranking. Use it in a model folder to compare quants of one judge, and in [roles/omp-judge](../roles/omp-judge) to compare judges.

`omp-title` and `omp-caption` ask for session titles and one-line captions of agent steps, the way OMP asks its `tiny` model. The inputs are in [titles.toml](../lab/cases/titles.toml) and [captions.toml](../lab/cases/captions.toml). Replies are cleaned up as OMP does it, then checked for key facts and listed false claims. A caption with the right facts that OMP would cut at 120 characters is `misformatted`; a reply that OMP would discard is `malformed`. OMP's prompts ask for 3 to 6 words in a title and at most 12 in a caption; replies outside that can pass, and the report counts them. Key words cannot judge style or catch every invented fact, so also read the replies. If a label turns out wrong, correct it in the TOML file and run `lab report` again: saved runs are graded by the current labels as long as the input is unchanged. Each run first times one extra request while the model loads. The report then gives the median and slowest times for a loaded model, captions that miss OMP's 15-second limit, and replies that leak reasoning.

`translate` is for fan translation between Traditional Chinese (Taiwan), Japanese, and English. It sends the 12 scenes in [scenes.toml](../lab/cases/scenes.toml), one for each source language in manga, subtitles, novels, and games, whole and with a glossary, once per target language. That gives 24 requests, four per direction. Rules then check each line: known traps such as false friends and idioms, glossary terms, script and local wording, tags, subtitle length, and numbering. A scene passes only if every check does, so compare the check counts in the report, not only the scenes. If a fair translation fails a check, widen the check in `scenes.toml` and run `lab report` again: saved runs are graded by the current checks as long as the scene's input is unchanged. The scenes are invented; never add text from published works, because this repository is public.

The rules cannot judge style, so language models score every line first, and you correct them where you disagree. All of them see letters, reshuffled for every scene, and never the models' names:

1. `lab review RUN_ID --judge MODEL` lets a model score the run through [Oh My Pi](https://github.com/can1357/oh-my-pi), such as `openai-codex/gpt-6.3-astra` or `ollama-cloud/kimi-k3.1-pro`. This works for a raw or a published run, so you can do it on the laptop after `git pull`. Use two or three judges from different families, none of them related to a candidate. If a judge stops halfway, run the command again: finished scenes are kept. Scores from elsewhere can be added with `--judge NAME --ratings FILE`.
2. `lab review RUN_ID` writes `reviews/RUN_ID.html`. It shows the judges' scores and notes in yellow, yours in blue, and failed rules in red. Lines that every judge scored 1 or 2 are faded. **Next to check** jumps to lines where the judges are 2 or more points apart.
3. Score the lines where you disagree from 1 to 5, with the mouse or the number keys, and use **Save ratings**. You can stop at any time, because the browser keeps your scores.
4. `lab review RUN_ID --ratings FILE` stores your scores in `reviews/RUN_ID.json` in the model folder or role, next to the judges'. Commit it: the file is public and holds only scores and the judges' notes.
5. `lab report NAME` adds them to the report. Your score counts where you gave one, otherwise the mean of the judges. Score before you read the report, which names the models.

Use it in a model folder to compare quants, and in [roles/fan-translation](../roles/fan-translation) to compare models.

The archived `hard` runs also used an `agent-tasks` set of multi-turn tool work. It was dropped because no model missed more than one of its 18 tasks; `lab/workspace.py` is there to grade those runs. The set and its earlier trial runs are at the git tag `archive/coding-hard`.

The `hard` suites run 15 of these tasks at levels 4 to 6 on each served build. They are kept because they separate two of the four models: Muse Glimmer 1.5 Q4_K passed 14 and Flint 1.1 Q8 passed 8. They have not been shown to separate quants of one model.

## Roles

Two decisions are kept apart. A model folder answers which quant of this model to use. A role answers which model to use for a job, and compares one chosen quant of each.

```
roles/<role>/
  role.toml                  the job, its host and needs, one quant per model, suites, the pick
  runs/, report.md, facts.json, charts/   as in a model folder
  reviews/<run-id>.json      scores from lab review, for translation runs; model folders can have them too
```

A role's candidates only point at quants, as `model = "gemma4-e4b"` and `quant = "q4"`, with an optional `label` when the quant's own label does not name the model; tags, setup scripts, and pinned weights stay in the model folder. `setup`, `preflight`, `bench`, `publish`, `report`, and `cleanup` take a role name wherever they take a family.

1. Compare quants in each model's folder, and choose one. Skip this for a model with one usable quant, or one that is clearly unsuitable at a good quant.
2. Name the chosen quants in `role.toml`, and run the role's suite on its host.
3. Write the role's report, set `pick` in `role.toml`, and pin the weights with `lab pin MODEL QUANT --yes`, which also accepts a role's runs as evidence. Then run `lab report ROLE` and `lab registry`.

When a chosen quant changes, benchmark only that candidate again with `lab bench ROLE SUITE --models ALIAS`. Until then, the report lists the old measurement under Gaps. `lab cleanup` never removes a model picked for a role on that host.

## Preflight

`lab bench` runs these checks first and starts nothing if any fails. `lab preflight` runs them alone; `--static` skips the inference checks.

- **Host**: Ollama is reachable and idle, the git tree is clean for `lab/`, `scripts/`, and the model folder (`--allow-dirty` records the exception), there is disk space for `runs/`, and the container image and `OLLAMA_*` settings are recorded.
- **Install**: every tag is present with a digest, and its renderer, parser, capabilities, thinking level, and tool and image support match `model.toml`. A candidate with pinned `weights` must hold exactly those blobs. Failures print the `lab setup` command that fixes them.
- **Load**: each model loads at the suite's largest context; the check fails if Ollama allocated less and warns on partial CPU offload.
- **Smoke**: each model returns a trivial JSON answer and, if the suite uses tools, a native tool call. Images are not smoke-tested, so a run can record that they fail.

After unloading each model, preflight and the runner wait (up to 3 minutes) until the host's available RAM is back within 2 GiB of where it started, because Ollama reports a model unloaded before the memory is free and loading the next one too soon can time out. The waits are recorded in `preflight.json` and each `model.json`. A model that still times out starting is retried once. Preflight reports the retry as a warning; the runner lists it under `load_timeouts` in `model.json` and leaves the lost time out of the timings.

For a remote Ollama, pass `--url http://HOST:11434 --ollama-hostname HOST`. Host memory, image, and settings are then not recorded.

## Runs and archives

`lab bench` writes `runs/<family>-<suite>-<UTC time>/` (git-ignored):

- `run.json`: hosts, Ollama version, container image and settings, source commit and file hashes, suite, status.
- `preflight.json`: the checks that passed.
- `trials.jsonl`: exact prompts, images (base64), options, tools, and expected answers.
- `<alias>/model.json` and `<alias>/results.jsonl`: digest, `/api/show`, host memory samples, and one raw response per trial. Archived agent trials also hold each earlier turn with the tool results the model was sent; grading replays those calls on the archived files, and their token counts and times are summed over all turns.

Published runs are public as soon as they are pushed. `lab publish` therefore refuses a run whose metadata holds a non-loopback IP address or Ollama URL, or that contains any string listed under `private` in `lab.local.toml`. List your domain there on every host. Never benchmark with real user data.

`lab publish RUN_ID --yes` writes a reproducible archive to `models/<family>/runs/` or `roles/<role>/runs/`, records its checksum, commits only those two files, pushes the current branch, and leaves a marker. `lab cleanup` deletes the raw run only after that marker, the archive checksum, and a remote branch containing the commit all agree.

Never edit archived responses. When grading rules change, bump `VERSION` in [lab/grading.py](../lab/grading.py) and regenerate reports. Legacy runs keep the grades they were recorded with.

Only `passed` counts as a pass. `misformatted` is the right value in the wrong format (quoted JSON, extra text or brackets), `incorrect` a wrong value, `malformed` no usable JSON, and `truncated` an answer that hit the output cap or an agent trial that ran out of turns.

## Pinned weights

`lab select` writes `weights = ["sha256:…"]` into the picked candidate's section of `model.toml`: the weight and projector blob digests from the `/api/show` Modelfile that its archived runs recorded. It refuses to pick a candidate whose runs measured more than one build, or none. `lab pin FAMILY [ALIAS…]` writes the same pin for candidates that are already served or still under test.

Preflight and `lab setup` then reject the tag, and any served tag built from it, if Ollama holds other blobs. The pin compares weights only, so it still holds when a Modelfile parameter or the Ollama version changes the manifest digest. `pull` skips an installed tag, but a host rebuilt from scratch gets whatever the registry serves that day; with a pin, setup fails instead of serving unmeasured weights.

`lab updates [FAMILY]` checks upstream without changing anything. By default it checks the base of every served tag; `--all` checks every candidate. Each candidate is compared by the source its `setup.sh` names: an `hf_download` revision against Hugging Face `main`, file by file, so commits that leave the files alone do not count; an `hf.co/…` pull's quant file against the pinned weights; and an Ollama library tag's registry manifest against them. Candidates without a pin are compared with the single build their archived runs measured. It exits 1 when anything changed or could not be checked, so it can run on a schedule.

When a pinned tag fails the check, or `lab updates` reports a change, either reinstall the pinned build (a candidate downloaded at a fixed Hugging Face revision can be rebuilt exactly) or adopt the update as a new candidate and benchmark it against the old one:

| Step | Command | Who decides |
| --- | --- | --- |
| 1. Scaffold | `lab adopt model-x q8` (dry run), then `--yes` | CLI: `candidates/q8-<rev>/` at the new revision and shard count, its own tag and import folder, and `[suites.update-q8-<rev>]` with the blocks of the default suite. Pass `--suite` with one that reaches the served context, such as `long`, so the re-pick is backed by a run at that context |
| 2. Install both | `lab setup model-x q8 q8-<rev> --yes` | CLI: the old build reinstalls from its pinned revision |
| 3. Compare | `lab bench model-x update-q8-<rev>`, `lab publish RUN_ID --yes`, `lab report model-x` | Agent or person: whether the update holds up, said in the report |
| 4. Re-pick | `lab select model-x q8-<rev> --as agent --replace --yes` | Agent or person. The served tag keeps its name, use, and Modelfile parameters, `num_ctx` included, so clients see the new build under the old tag with the old settings; `--param` and `--num-ctx` override. Select pins the new weights and warns if no archived run of the new candidate completed the served context |
| 5. Clean up | `lab cleanup model-x --yes` | CLI removes the old candidate and its import folder |

`lab adopt` only takes `hf_download` candidates, because their old revision stays installable beside the new one. Re-pulling an `hf.co/…` or Ollama library tag replaces the benchmarked weights under the same name: move an `hf.co/…` candidate to `hf_download` at its benchmarked revision first, and for a library tag, `ollama cp` the installed tag to another name and add that as a candidate before pulling the update.

## Old commit hashes

This repository was split from a private one, which changed its commit hashes. Runs archived before the split cite the old ones, and archives are never edited. [commit-map.tsv](commit-map.tsv) gives the new hash for each. Four `archive/*` tags keep branches that were squash-merged but are still cited. In the same split, six early Flint archives, two of them current, were repacked to blank the file owner in their tar headers. Their contents are identical, but their checksums changed.

## Reports

`lab report FAMILY` regenerates `facts.json`, the charts, and the text between `<!-- lab:generated … -->` markers in `report.md`. It never touches the editorial sections: **Decision**, **Highlights**, and **Interpretation and limits**. `[report] summary_runs` in `model.toml` chooses which runs feed the headline table and charts when runs overlap; the Results section always lists every run.

`lab report FAMILY --check` fails when generated output is stale, an editorial section is empty or still holds a `lab:todo` marker, a decimal or fraction in the prose matches no measured value, or a backticked run ID has no archive. Mark a figure you computed from measured values with "(derived)" on its line.

Each run with two or more candidates and at least five shared tasks gets a paired comparison against its largest build, or, in a role, against the picked model. The unit is a distinct task, with repeats averaged, so more repeats do not narrow the interval as more tasks do. "No measurable difference" means the 95% interval includes zero: it does not show the builds are equal, so read the interval's width too. The intervals are not corrected for comparing several candidates.

## Cleanup

`lab cleanup FAMILY` keeps every tag that any family serves on this host and each served tag's base candidate. It removes the family's other installed candidates, their declared import folders, and raw runs whose push is verified. A family with no tag served on this host keeps its models unless you pass `--keep`.

## Future work

- End-to-end harness evaluation (Pi, OMP): tasks solved, wall time and tokens per task, tool errors and retries, compaction.
