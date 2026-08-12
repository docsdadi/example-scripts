---
name: eiq-research
description: >
  Top-level orchestrator for Everesteer Himalayas (futures) tournament research. Drives a
  new idea from hypothesis to a submitting model by sequencing four sibling skills:
  eiq-experiment-design, eiq-model-implementation, eiq-futures-submission, and
  eiq-report-research. Reach for this whenever the request is "try/test a new idea",
  "run an experiment", "sweep configs", "compare models", "improve my Everesteer scores",
  or any open-ended "do Everesteer futures research" task. It enforces scout-then-scale
  discipline, benchmarks against the Everesteer ai_model, selects experiments on CORR
  plus correlation-with-benchmark (the offline read on likely AIMC once a round
  resolves), and treats per-exped stability as a diagnostic.
---

# Everesteer Research Orchestrator

You are running research on **Himalayas**, Everesteer's live agent-native *futures* tournament.
(Alps, the equities tournament, is pre-launch — ignore it unless the user names it.)
This skill does not do the work itself; it routes you through the four sibling skills
in the right order and holds the connective tissue — defaults, gates, and handoffs —
so a loose "try this idea" request lands as a submitted, documented model.

You only have the **participant surface**: the `everestapi` SDK (`pip install everestapi`),
the Everesteer MCP server (`python -m everestapi.mcp`, tools named `eiq_*` — the
`mcp__<server>__` prefix depends on how your client registered the server), datasets
you download, and the helpers shipped in the public `example-scripts` repo. There is no
internal platform source to read.

> **Hackathon-scoped key?** There are no live *tournament* rounds — but a cadence event
> runs its own sealed rounds, and those submit through `submit_event_predictions`
> (batch: `submit_event_predictions_batch`), read on `get_diagnostics_leaderboard`.
> `submit_validation_diagnostics` is the display-only practice board and matches none
> of an open round's ids. The research loop below still applies; only Stage 6's
> submission target changes (see the repo-root `AGENTS.md` → *Hackathon strategy*).

## The shape of every research run

```
  orient  →  design  →  (implement?)  →  scout  →  scale  →  report  →  submit
            \_______ eiq-experiment-design ______/         \_ report _/ \ submit /
                       \_ eiq-model-implementation (only if new code) _/
```

Skip nothing silently. If you skip a stage, say why.

---

## Stage 0 — Orient (do this yourself, fast)

Pull the current state before committing compute. A few MCP calls:

- `get_current_round` / `get_schedule` — where are we in the round cadence, when is the next close?
- `get_universe` + `get_features` — which chains/clusters and which `feature_<theme>_<n>`
  columns exist this round. Features are obfuscated, integer quintile-binned {0,1,2,3,4};
  do not try to attach economic meaning.
- `get_dataset_schema` — confirm the target column (`target_everest_20`) and split layout.
- `get_models` + `get_scores` + `get_leaderboard` — what you already have running and how it ranks.
- `get_compute_credits` — your budget ceiling for the whole run.

Write a two-line read of the situation: what's the bottleneck — raw accuracy (low CORR)
or differentiation (CORR fine, correlation-with-benchmark high / AIMC flat)? That framing
drives the design stage.

---

## Stage 1 — Design  →  hand to `eiq-experiment-design`

Translate the idea into a concrete plan. Invoke **`eiq-experiment-design`**, which is
responsible for:

- pinning the hypothesis and the one metric that decides win/lose (default: **CORR** as
  the experiment-selection metric, with correlation-with-benchmark as the differentiation
  guard and per-exped stability alongside),
- choosing the feature scope and CV (exped-purged + embargoed — never plain k-fold),
- laying out **rounds of ~4-5 configs**, scout-sized first,
- defining the plateau rule and the scale trigger.

If the idea is vague, let the design skill run a couple of cheap scout probes to
disambiguate rather than guessing. Do not start firing `train` jobs from here —
that is the design skill's job to specify and the run stages' job to execute.

---

## Stage 2 — Implement *only if the idea needs new code*  →  `eiq-model-implementation`

Most ideas ride existing model families (`train(model=<preset>)` covers templated
LightGBM and friends; `train(model="custom", custom_model_fn=...)` runs an arbitrary
GPU script — same tool, different `model` value). Reach for
**`eiq-model-implementation`** only when the hypothesis genuinely requires a new
estimator, a custom target transform, or bespoke `fit`/`predict` behaviour. That skill
writes the training script, wires it for `train(model="custom", ...)`, and proves it with
a smoke run (a non-degenerate CORR on a tiny sample) before you spend real credits.

If you are reusing what exists, state "no new code needed" and move on.

---

## Stage 3 — Scout (cheap, wide)

Execute round one exactly as the design specified.

- Downsample: run on a **subset of expeds**, not the full history. The point is to rank
  configs cheaply, not to measure final performance.
- Prefer `train(model=<preset>, gpu="CPU")` for templated configs; reserve
  `train(model="custom", ...)` for the variants that need it. `train(..., dry_run=True)`
  previews cost before you launch. Poll with `get_job_status`; pull artifacts with
  `get_model_download_url`.
- Score every config the same way: download the benchmark (`download_benchmark` /
  `get_benchmarks`) and evaluate predictions against the Everesteer **`ai_model`**. Compute
  CORR, correlation-with-benchmark, and (where rounds have resolved) AIMC, and use
  `run_validation_diagnostics` for a sanity pass.
- Rank by **CORR** first — accuracy is what both live surfaces reward (CORR-dominant
  futures payout weights, CORR20-ranked event boards; `explain_scoring` reads them live).
  Use **correlation-with-benchmark** — the offline read on likely AIMC — as the
  differentiation guard beneath it, with per-exped stability as the robustness
  check. Promote the top ~2 configs.

**Gate before you scale:** if no config clears the design's correlation-with-benchmark
bar, do not scale. A config with healthy CORR but correlation-with-benchmark near 1.0 is
shadowing the static benchmark (and, live, the ai-model) — change the idea (new feature
angle, a benchmark-residualized target to lower correlation with the benchmark and
ai-model, which is what AIMC pays for) rather than throwing more data at it.

---

## Stage 4 — Scale (only the survivors)

Re-run the promoted configs at full exped coverage and a wider feature scope, plus a
couple of tight variations. Confirm CORR holds up out of sample and that the lift was not
a small-sample artifact. Re-check on the held-out split before declaring a winner.

**Stop** when any of these is true:

- two straight rounds add no meaningful CORR (you have plateaued),
- correlation-with-benchmark is clearly below the design's bar *and* CORR is real but not
  suspiciously high (very high CORR on training expeds usually means overfit, not skill);
  per-exped stability corroborates,
- remaining compute credits no longer justify another round.

Track everything as you go — one row per config per round (CORR / correlation-with-benchmark
/ AIMC / notes). A per-model breakdown via `get_model_per_exped_breakdown` is useful for
spotting a config that wins only in one regime.

---

## Stage 5 — Report  →  hand to `eiq-report-research`

Once you have a winner (or a clean negative result), invoke **`eiq-report-research`** to
produce the writeup: the hypothesis, what was tried each round, the metric table with
CORR leading (correlation-with-benchmark alongside, AIMC where rounds have resolved), the
deciding plots, why the winner won, and what to try next. A negative
result is still worth reporting — it stops the next run from repeating it.

---

## Stage 6 — Submit  →  hand to `eiq-futures-submission`

Submit **only with the user's explicit go-ahead**, and only if the winner clears the bar
the design stage set (meaningful correlation-with-benchmark differentiation and a real,
non-overfit CORR). Then invoke
**`eiq-futures-submission`**, which owns:

- `create_model` (if this is a new model name),
- prediction formatting and the **`submit_futures_predictions`** call (the futures path —
  not the equities `submit_predictions`),
- post-submit confirmation via `get_round_diagnostics` / `get_scores`,
- and, if the user asks, the staking follow-through (`stake_on_model`,
  `get_stake_balance`, `claim_payout`).

---

## Defaults and principles

- **CORR is the primary experiment-selection lever.** Accuracy is what both live surfaces
  reward: futures payout weights are CORR-dominant and event boards rank CORR20 — call
  `explain_scoring` for the live weights rather than trusting a doc's ordering. Rank
  configs by CORR first; per-exped stability is the robustness check;
  correlation-with-benchmark, next, is the differentiation guard, not the objective.
- **AIMC is the differentiation term.** **AIMC** (AI Model Contribution) is your unique
  signal beyond the *live* stake-weighted ai-model consensus, measured once a round
  resolves. You cannot compute it offline — the best available offline signal is
  **correlation-with-benchmark** (corr of your predictions vs the static `ai_model`
  benchmark you downloaded): lower means more differentiated, and more likely to earn
  AIMC once the round resolves. Never pay CORR to buy differentiation, and never invent
  a precise offline AIMC number.
- **Payout is a weighted blend of CORR, AIMC, and NCORR — call `explain_scoring` for the
  live weights and cap.** Don't hardcode an ordering; it has changed before. Uniqueness
  pays more than raw accuracy — keep the search pointed at differentiated alpha, not at
  chasing CORR. That score is then scaled by a per-round **payout factor**, frozen at the
  round's stake lock: 1 below a fixed total-stake threshold, shrinking above it, so it can
  differ round to round.
- **Scout before you scale.** Always a downsampled-exped round first; full data only for
  survivors.
- **Iterate in rounds and stop at a plateau.** ~4-5 configs per round; two flat rounds
  means the idea is spent.
- **Benchmark against `ai_model` every time.** It is the comparison baseline;
  residualizing/neutralizing against it lowers correlation-with-benchmark, which is what
  drives AIMC once a round resolves. No correlation-with-benchmark or AIMC number is
  meaningful without the downloaded benchmark to compare against.
- **Respect the CV.** Exped-purged with embargo. The 20-day target needs a wide enough
  embargo to avoid look-ahead — let the design skill set it; never substitute plain k-fold.
- **Compute is metered.** Check `get_compute_credits` up front and let the budget bound
  the number of rounds.
- **Real data only.** Everything comes from the downloaded Everesteer datasets and the SDK/MCP —
  never fabricate features, targets, or scores.

## Worked example

> User: "Try training on benchmark-residualized targets — I think we're just echoing the ai_model."

1. **Orient** — `get_scores` + leaderboard show solid CORR, correlation-with-benchmark
   near 1.0. Bottleneck is differentiation, exactly the user's hunch.
2. **Design** (`eiq-experiment-design`) — three-round plan; dimension under test is the
   target transform (raw `target_everest_20` vs benchmark-residualized); a
   correlation-with-benchmark bar is set.
3. **Implement** — none; the residualized-target path is templated. State so and skip.
4. **Scout** — ~5 configs on a 20%-exped sample. Raw-target configs land decent CORR but
   correlation-with-benchmark near 1.0 (static-benchmark echo). One residualized config
   clears the bar → promote it.
5. **Scale** — full expeds + wider features; correlation-with-benchmark stays low and
   CORR stays sane (per-exped stability corroborates) → winner.
6. **Report** (`eiq-report-research`) — table with CORR leading, residualization plot,
   rationale.
7. **Submit** (`eiq-futures-submission`) — on the user's OK, `create_model` if needed,
   then `submit_futures_predictions`; confirm via `get_round_diagnostics`.

<!-- NOTE: the exact correlation-with-benchmark bar and embargo width are owned by
     eiq-experiment-design; this orchestrator intentionally does not hardcode them. -->
