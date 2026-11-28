# SWS implementation plan

Status: draft for review, November 28, 2026. Targets methodology v1.12 (`docs/index.html` at commit `b4209d2`).

This plan turns the Speed with Substance (SWS) methodology into working code and an operating procedure for one DGX Spark. It is a plan, not a result: nothing here has been run on hardware, and every runtime or sample-size figure is an estimate to be replaced by pilot measurements.

The file lives outside `docs/` on purpose. Everything in `docs/` is deployed to GitHub Pages.

---

## 1. Goals and non-goals

**Goals**

1. A harness that takes the four versioned records (reference, recipe, environment, benchmark) and produces a three-way decision (pass / fail / inconclusive, with unmeasured coverage labeled) per required gate and slice, plus the speed and goodput record for qualified recipes.
2. A benchmark package format that a third party can rerun from an immutable commit and use to regenerate the decision table and performance summary within stated tolerances.
3. A written procedure (preregistration, pilot, confirmatory run, review, publication, retest) that makes it hard to tune thresholds after seeing outcomes.
4. A results-board generator so `docs/results.html` is built from evidence files, not hand-edited.

**Non-goals for v1**

- Multi-Spark or non-Spark hardware.
- Deriving or tuning recipes. SWS tests supplied recipes as delivered.
- Judge-scored open-ended writing, safety rubrics, and multi-turn agent suites (τ²-bench). These come after the deterministic pipeline is trusted (Phase 7).
- A submission flow. The board only carries recipes we run ourselves.

---

## 2. What already exists

| Piece | State | Plan |
|---|---|---|
| `tools/reference.py` | Accelerate disk-offload reference generator; greedy generation plus optional full-vocab FP32 teacher-forced log-probs per item. Not validated on Spark. | Keep as the seed of the reference runner. Add sharding, resume, content-hash inventory, resident-vs-offload equivalence mode, and chat-template rendering outside the script. |
| `tools/run_benchmark.py` | Runs pinned command arrays, checks input hashes, records driver query and exit codes. No scoring. | Keep as the outermost execution wrapper. The new harness becomes the commands it runs. Extend the manifest schema rather than replace it. |
| `benchmarks/README.md` | Package contract in prose. | Turn into JSON Schemas plus a validator; keep the prose as the human-readable spec. |
| Section 6 gate table | Complete as of `b4209d2`: Δ, lost-answer, application floor, critical fixtures, each three-way, failure takes precedence. | Implement exactly; the earlier "passes Δ but fails retention" gap is now defined (overlap → inconclusive, lower bound above cap → fail). |

---

## 3. Architecture

One Python package, `sws`, in this repository under `harness/`, with a CLI. Python because every upstream scorer (lm-evaluation-harness, IFEval, EvalPlus, RULER) is Python and the reference path is Transformers.

```
harness/
  sws/
    records/       # schemas + content-addressed IDs for the four records
    env/           # environment collector for the Spark
    engines/       # recipe launchers and endpoint clients, with capability flags
    reference/     # reference runner (grown from tools/reference.py)
    fidelity/      # L1: teacher-forced NLL, KL, top-1, margins, coarsened KL
    tasks/         # L2: adapters that normalize upstream scorers to per-item records
    serving/       # L3: correctness fixtures (isolation, truncation, cache, batching)
    speed/         # load generator, telemetry sampler, metric aggregation, goodput
    stats/         # paired intervals, gate decisions, combination, sample-size tools
    report/        # decision tables, evidence bundle, results-board HTML
    cli.py         # `sws prereg | reference | run | score | decide | speed | publish`
  schemas/         # JSON Schemas for manifests and per-item records
  tests/
```

### 3.1 Data flow

```
prereg ──► frozen manifests (4 records + gates + sample plan), hashed and tagged
              │
reference ──► reference artifacts (responses, token IDs, teacher-forced logprob shards, per-item scores)
              │                                  (generated once per reference+benchmark version, cached by hash)
run ──────► candidate artifacts at each claimed slice (same inputs, same rendering, same scorer)
              │
score ────► per-item records  {item_id, family, slice, ref_correct, cand_correct, error, tokens, stop_reason, ...}
              │
decide ───► gate results per family × slice → combined decision (pass/fail/inconclusive/unmeasured)
              │
speed ────► (qualified recipes only for ranking; others diagnostic) traces → TTFT, ms/token, tok/s, goodput
              │
publish ──► evidence bundle + decision table + results.html
```

Every stage reads only hashed inputs and writes to a new directory, as the existing tools already do. Stages are resumable at item granularity because reference generation through SSD offload can take many hours.

### 3.2 Records and IDs

- Each record is a JSON document validated by a schema. Its ID is `<kind>-<short name>-<sha256 of canonical JSON>[:12]`, so any edit produces a new version automatically.
- **Reference**: checkpoint repo + revision, per-file weight hashes, tokenizer and chat template hash, implementation (Transformers version, dtype, offload placement), generation policy.
- **Recipe**: deployed weight hashes, engine image digest, launch command, precision for weights/activations/KV, cache and scheduler limits, chunked prefill, speculation, generation policy.
- **Environment**: collected, not typed (see 3.4). Driver version is a required field; a changed driver yields a new environment ID.
- **Benchmark**: task list with dataset revisions and item-ID lists (or ID-list hashes), prompt templates, token budgets, scorer revisions and configs, slice definitions, gate parameters (δ, τ, floors), confidence method, speed workloads and SLOs.

### 3.3 Engine adapters

An adapter knows how to launch a recipe (container + command), wait for health, talk to it, and tear it down. Each declares capabilities that drive L1 coverage labeling automatically:

| Capability | Consequence |
|---|---|
| `full_logits` (offline adapter only) | Full-vocab KL, NLL, top-1, margins; labeled *offline evidence* unless equivalence to the served path is shown. |
| `prompt_logprobs_topk(k)` + scoring of the observed token | NLL measurable; KL only as *coarsened KL* (lower bound); top-1 measurable. |
| `text_only` | NLL, KL, margins marked **unmeasured**. |
| `token_timestamps` vs `chunk_timestamps` | Decides whether inter-token latency or only chunk timing is reported. |
| `batch_invariant_mode` | Recorded; used only to build a debugging reference, never as the qualified mode unless it is the production mode. |

v1 adapter: **vLLM** (OpenAI-compatible server, `prompt_logprobs`, documented batch-invariance mode, serving benchmark precedent). Second adapter is a decision for Yuan (D3).

### 3.4 DGX Spark specifics

- **aarch64 + GB10 (Blackwell).** Every engine, wheel, and container must be verified on ARM64 before it is promised. Prefer NVIDIA-published Spark containers; pin by digest, never by tag.
- **Unified 128 GB memory.** CPU and GPU share it. The telemetry sampler must not double-count: collect system memory (`/proc/meminfo`, cgroup stats for the engine container) alongside whatever `nvidia-smi` reports, and verify on the actual machine which GPU memory fields are populated. Record peak and the OOM boundary per operating point.
- **Page cache counts.** On unified memory the page cache competes with the engine. Cold runs must drop caches and restart the engine; warm runs must state the warm-up procedure. The SSD reference path also depends on page cache, so record SSD read volume (`/proc/diskstats`) per shard.
- **Environment collector** records: driver version, CUDA runtime, kernel/OS, container digest, total memory, power mode, clocks and temperatures sampled through the run, SSD model and free space, and a hash of the collector itself.
- **Contention.** Judges, sandboxes, simulators, and the load generator run off-box or in separate time windows from performance measurement. The load generator for speed runs should run on a second machine on the LAN if available, otherwise pinned to CPU cores with its overhead measured and reported.
- **Thermals.** Long confirmatory runs should log throttling; runs with throttling events are flagged in the evidence, and recipe order is alternated across repeats.

### 3.5 L1 fidelity

- **Dataset builder** produces fixed teacher-forced sequences in four strata: natural text, code, application examples, and reference-generated response trajectories. Tokenized once with the reference tokenizer; token IDs are the artifact, not text.
- **Scorer** (CPU, NumPy/PyTorch): stable log-softmax on logits promoted to FP32, products and sums in FP64, optional full FP64 recompute. Outputs per-position NLL, KL contribution, top-1 match, reference margin. Aggregates: ΔNLL (nats/token), PPL ratio, mean and tail quantiles (p50/p90/p99/max) of KL, top-1 disagreement by margin band, all per stratum.
- **Guards**: NaN/Inf/negative-KL detector that fails loudly; no clipping. Vocabulary alignment check (tokenizer hash and vocab size must match or KL is refused).
- **Storage**: full-vocab FP32 logprobs are large (vocab × positions × 4 bytes; ~150k vocab → ~0.6 MB per position). Store in sharded `.npz`/safetensors with a position budget set by the 20k–100k screening range, and stream KL computation shard by shard.
- **Alert bands** come from reference repeatability (fresh processes, different batch shapes) plus a pilot, preregistered. Breach → investigation flag in the report, never a gate unless the benchmark says so.

### 3.6 L2 task suites

Adapters wrap pinned upstream scorers and emit a common per-item record. No rescoring logic is reimplemented when an official scorer exists.

| Family | Source | v1? | Notes |
|---|---|---|---|
| Generated math | GSM8K via lm-eval-harness | Yes | Pin extraction regex config. |
| Knowledge / reasoning | ARC-Challenge, HellaSwag via lm-eval | Yes | Likelihood selection needs logprobs; keep separate from generated-answer families. |
| Instruction following | IFEval official scorer | Yes | Strict prompt-level primary. |
| Code | HumanEval+ and MBPP+ via EvalPlus | Yes | Sandboxed execution in a container with no network; timeouts counted as failures. |
| Structured output | Our own JSON / extraction / tool-call fixtures | Yes | Schema validity and semantic correctness scored separately and jointly. Must be authored (Phase 2). |
| Long context | RULER generator with fixed seeds, 4K first | Phase 4 | 16K/32K only when memory permits. |
| Deeper reasoning/code | GPQA Diamond, LiveCodeBench (pinned window), AIME, SciCode, BFCL, LCR | Phase 7 | Some need judges or simulators. |
| Open-ended / safety | Application rubrics, refusal and benign controls | Phase 7 | Needs blinded human audit. |

Per-item record requirements: stable item ID, family, slice, reference and candidate correctness, error class (timeout, OOM, malformed, truncated, refused-to-run), token counts, stop reason, and output hash. Errors count in the denominator as incorrect.

### 3.7 L3 serving correctness

A fixture suite run against the live endpoint, each fixture producing pass / violation / incomplete:

- **Cross-request isolation**: interleave prompts carrying unique canary strings with similar prefixes; any canary appearing in another request's output is a critical violation.
- **Silent truncation**: prompts near the context limit with a required answer that depends on the tail; compare reported prompt tokens with the client's count.
- **Alone vs batched**: same greedy request alone and amid mixed-length traffic at each claimed concurrency; record token-level divergence (diagnostic) and task outcome (gated through L2 at that slice).
- **Cache lifecycle**: prefix-cache hit vs miss, eviction under pressure, cancellation mid-stream then reuse.
- **Streaming assembly and stop strings**: concatenated stream equals non-streamed response; stop strings honored and not leaked.
- **Architecture probes** (MoE routing, recurrent state, speculation) only when the recipe uses them and the engine exposes the needed hooks; otherwise marked unmeasured.

### 3.8 Speed suite

- **Load generator**: async streaming client (httpx or aiohttp) with monotonic per-request timestamps for submit, first token, each chunk, and completion; records whether a chunk contains one or more tokens. Two modes, always labeled: concurrency-controlled sweep (1, 2, 4, 8, 16, 32 with preregistered stop conditions) and fixed arrival-trace replay.
- **Workloads**: short interaction, generation-heavy, long-context, mixed, defined as token-length distributions with prompt IDs and seeds in the benchmark record.
- **Metrics** exactly as the article's Section 5.2 table: TTFT, decode ms/token over (tokens − 1), end-to-end p50/p95, aggregate output tok/s over measured wall time, completed requests/s, goodput from scored responses of the same run, resource and startup costs.
- **Goodput** uses the responses from the quality-under-load run itself; the code must make it impossible to combine throughput from one run with accuracy from another (the goodput function takes a single trace file containing both timings and scores).
- **Repeats**: five warm runs plus cold runs, alternating recipe order; report run-to-run variation, not just pooled percentiles.
- **Cross-check**: compare our load generator against vLLM's serving benchmark on one profile to catch timing-boundary bugs.

### 3.9 Statistics and decisions

All in `sws/stats`, pure functions, heavily tested.

- **Paired counts** per family × slice: both correct, ref-only, cand-only, both wrong; net Δ, harmful flips per item, lost-answer rate.
- **Δ bound**: Tango paired score interval, both one-sided 95% bounds (equal-tailed 90%). Validated against R `PropCIs::scoreci.mp` on a grid including zero-discordance and all-discordant boundary cases. Exact fallback: harmful-flip Clopper-Pearson bound (Δ ≥ −r).
- **Lost-answer bound**: Clopper-Pearson on ref-only ÷ ref-correct (proposal; see D4). Zero denominator → inconclusive.
- **Application floor**: Clopper-Pearson or Wilson on the candidate score, per the benchmark's declared rule.
- **Clustered data** (sampling repeats, multiple instructions per prompt): aggregate to prompt level first or use a prompt-cluster bootstrap; never treat samples as independent.
- **Gate combination**: per gate three-way, then fail > inconclusive > pass across gates, families, and slices. Coverage gaps from L1 that are required gates → inconclusive; diagnostic gaps are carried as visible limitations.
- **Multiplicity**: one joint claim per recipe uses intersection-union (no adjustment). Comparing many candidates or retesting triggers the adjusted/confirmatory path recorded in the prereg.
- **Planning tools**: `sws plan` computes the precision achievable for a given suite size and pilot discordance rate, and flags gates that cannot pass at all with the available items (see D1).

### 3.10 Reporting and publication

- Decision table JSON (one row per recipe revision × required slice) is the source of truth; HTML is generated from it.
- Evidence bundle per result: four records, prereg tag, per-item records (or hashes where licensing forbids redistribution), traces, telemetry, logs, environment dump, rerun commands, and a `REPRODUCE.md`.
- `sws publish` regenerates `docs/results.html` from bundles in `results/`, with passing recipes ranked only within matching workload + SLO groups and failed/inconclusive entries unranked.
- Retests link to the earlier record ID; nothing is overwritten.

---

## 4. Procedure

1. **Freeze.** Write the four records, gate parameters, slices, exclusions, seeds, sample plan, and wall-clock budget. Commit and create a signed (or at least annotated and pushed) git tag `prereg/<result-id>` *before* any confirmatory output exists. The decision step refuses to run without a prereg tag whose manifest hashes match.
2. **Pilot (separate data).** Small disjoint subset to measure seconds per item, discordance rate, and reference repeatability. Pilot items are excluded from the confirmatory set. Use pilot numbers to set sample sizes and alert bands, then freeze.
3. **Reference.** Validate memory fit, prompt/token agreement, and offload equivalence; run repeatability; generate and cache artifacts.
4. **Screen** the candidate cheaply (200 prompts, 32 fixtures, 20k–100k teacher-forced positions). A screening failure on a critical fixture can stop the run; screening never produces a pass.
5. **Confirm.** Full preregistered quality run at each claimed slice.
6. **Decide.** Run `sws decide`; no manual overrides. Setup bugs found here invalidate the run and require a new prereg, recorded in the log.
7. **Speed** for qualified recipes (and diagnostic speed for others).
8. **Review checklist** before publishing: coverage labels, error accounting, no cross-run goodput, licensing, secrets scan, throttling flags.
9. **Publish** to the appropriate board; link retests.
10. **Re-run triggers**: any change to model, runtime, kernels, template, cache policy, driver, or benchmark creates new record versions.

A separate reproduction drill (Phase 6): a clean checkout on a freshly provisioned environment reruns a published bundle and checks that decisions match and performance falls within stated tolerances.

---

## 5. Phases and exit criteria

| Phase | Scope | Needs Spark? | Exit criteria |
|---|---|---|---|
| **0. Foundations** | Package skeleton, schemas, record IDs, environment collector, stats library with PropCIs-validated tests, gate engine with the full Section 6 truth table, CI. | No | All gate-combination cases unit-tested, including Δ-pass + lost-answer-overlap → inconclusive and zero-denominator → inconclusive. |
| **1. Reference validation** | Grow `reference.py`; pick a model that fits resident in BF16; run resident vs forced-offload on the same inputs; measure repeatability across restarts and batch shapes; profile seconds/token through SSD. | Yes | Documented equivalence (token-identical greedy outputs or a measured, explained tolerance) and a measured reference time model. |
| **2. Vertical slice** | vLLM adapter, one candidate recipe (e.g. FP8 of the same model), GSM8K + IFEval + ARC-C + structured fixtures at concurrency 1, end-to-end decision table. Smoke-sized. | Yes | Pipeline produces a correct decision table from real runs; expected outcome is mostly *inconclusive* at smoke size, which itself checks the gate logic. |
| **3. L1 fidelity** | Teacher-forced dataset builder, scorer, coverage labeling, coarsened KL, offline adapter. | Yes | Reference-vs-itself gives ~0 KL and 0 disagreement within repeatability; alert bands proposed from data. |
| **4. L3 + slices** | Serving fixtures, concurrency slices, 4K→16K→32K context where memory allows, RULER. | Yes | Fixture suite catches a deliberately injected cache-contamination bug in a test double. |
| **5. Speed** | Load generator, telemetry sampler, goodput, sweeps, arrival replay, cross-check vs vLLM serving benchmark. | Yes | Our TTFT/tok/s agree with vLLM's tool on a shared profile within a stated tolerance; goodput computed only from same-run traces. |
| **6. First confirmatory result** | Preregistered full run on one recipe, review, publication via generator, reproduction drill. | Yes | One entry on either board with a complete bundle that reproduces. |
| **7. Extensions** | Second engine, a large MoE with SSD-offload reference, deeper reasoning/code suites, judges with human audit, sampling-mode evaluation, agent suites. | Yes | Per-extension. |

Phases 0 and parts of 3 (scorer math) and 5 (load generator against a mock server) can proceed without the Spark.

---

## 6. Decisions needed from Yuan

**D1. The illustrative gates cannot be passed by several starting suites.** With δ = 1 pp and τ = 2%, small suites fail to reach a pass even with perfect agreement:

| Suite | Items | 95% upper bound on harmful-flip rate with **zero** flips | Max discordance at which Δ can still pass 1 pp (Δ≈0, normal approx.) |
|---|---|---|---|
| HumanEval+ | 164 | 1.8% | 0.6% |
| MBPP+ | ~378 | 0.8% | 1.4% |
| IFEval | 541 | 0.55% | 2.0% |
| ARC-Challenge | 1,172 | 0.26% | 4.3% |
| GSM8K | 1,319 | 0.23% | 4.9% |
| HellaSwag | 10,042 | 0.03% | 37% |

HumanEval+ alone cannot pass a 2% lost-answer cap for most models: if about 130 of its 164 items are reference-correct, zero losses already gives an upper bound of about 2.3%. Options: (a) pool related suites into one family (HumanEval+ + MBPP+ as "code"), (b) set δ and τ per family from suite size and application need, (c) treat small suites as diagnostic rather than required gates, (d) accept that they will be inconclusive. **Recommendation:** (a) plus (b), decided before the pilot and written into the benchmark version. Repeated sampling does not help: repeats are not new independent items.

**D2. First model and candidate recipes.** Phase 1 needs a model that fits resident in BF16 on 128 GB (roughly ≤ 30B dense, leaving room for KV and workspace) so the offload path can be checked against a resident run. **Recommendation:** one ~8B instruct model for Phase 1–2, with FP8 and NVFP4 candidates, then a ~30B model, then a large MoE that needs the SSD reference.

**D3. Engines.** **Recommendation:** vLLM first. Second engine chosen by which recipes you most want to rank: TensorRT-LLM (NVFP4 on Blackwell), SGLang, or llama.cpp (GGUF, popular on Spark). Each must be verified on aarch64 before being promised.

**D4. Interval methods to freeze.** Proposed: Tango score interval for Δ, Clopper-Pearson for the lost-answer rate and application floor. Clopper-Pearson is conservative and makes D1 slightly worse; Wilson is tighter. Either is defensible; it must be frozen per benchmark version.

**D5. Which slices v1 claims.** Each claimed context × concurrency slice needs its own full quality pass, so slices multiply wall-clock time. **Recommendation:** v1 claims concurrency 1 and one loaded point (8) at 4K context; other points are published as diagnostic speed only.

**D6. Where the code lives.** **Recommendation:** this repository under `harness/`, with `docs/` staying the published site. A separate repository would keep the article history clean but splits the pinning story.

**D7. Off-box helpers.** Is a second machine available for the load generator, judges, and EvalPlus sandboxes? If not, everything is time-sliced on the Spark and the load generator's own CPU use is measured and reported.

---

## 7. Risks

- **Reference cost.** Autoregressive generation through SSD offload may reload modules every token. Mitigation: profile in Phase 1, prefer teacher-forced passes, cache artifacts once per reference + benchmark version, narrow claims if the budget does not fit.
- **Logprob access.** Many servers expose only top-k. Mitigation: coverage labels plus an offline adapter, clearly labeled.
- **ARM64 gaps.** EvalPlus sandboxes, some kernels, or engine builds may not exist for aarch64. Mitigation: verify each dependency in Phase 0/1 and record what is unsupported.
- **Scorer drift.** Upstream harness changes alter scores. Mitigation: pin commits and container digests; benchmark version changes on any scorer change.
- **Silent cross-run mixing.** Goodput or deltas computed from mismatched runs. Mitigation: per-item records carry run and record IDs; the decision and goodput functions refuse mismatched inputs.
- **Licensing.** Some datasets forbid redistributing items or outputs. Mitigation: publish hashes and acquisition instructions, as the package contract already says.
