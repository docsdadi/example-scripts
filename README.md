# Everesteer — example scripts

Scripts and notebooks to get you competing on the **Everesteer** prediction tournament quickly.

Everesteer is **agent-first**: the public SDK is [`everestapi`](https://pypi.org/project/everestapi/), and the fastest path is the one-paste agent setup in onboarding. These examples are the human-readable counterpart — open one, run the cells, make your first submission.

> **In a hackathon event?** Read [The event](#the-event) below before the clock starts, then [Quickstart](#quickstart). Your key is hackathon-scoped: all you need is the `EIQ_API_KEY` from onboarding, no Cloudflare token. `get_started` is mode-aware and is the authority on your event's shape — call it first.

## The event

A hackathon event is a **build-and-validate phase, then four sealed rounds**, everyone against the same clock.

| Phase | Length | The split you use | What you do |
|---|---|---|---|
| **Build & validate** | ~3 hours | `train` — labeled | Fit models. Check yourself on the practice board. Nothing counts yet. |
| **Round 1 → 4** | ~30 min each | `live` — blank target | Predict the open round, submit, read that round's board. |
| **Complete** | — | — | Cumulative standings are final. |

*At the London event (Thu 13 Aug) the room runs 17:00–22:00 BST — three hours of build, then two hours of rounds.* Phase lengths are configured per event, so treat the numbers above as this event's rather than a rule: `get_started` reports the real clock, and [Reading the clock](#reading-the-clock) shows how.

### Build and validate

The labeled `train` split is up, no round is open, and nothing you do counts toward the standings. This is by far the longest phase and the only unhurried time you get — spend it fitting models, not reading docs.

Train on hosted compute (`train(model="lightgbm", gpu="CPU", ...)` — your event grant is already spendable, and a CPU LightGBM baseline costs well under $1) or locally on your own hardware. [`himalayas/02_train_and_submit.ipynb`](himalayas/02_train_and_submit.ipynb) walks through the local path; [`himalayas/futures_starter_hosted.py`](himalayas/futures_starter_hosted.py) does the hosted one.

This is also when the **practice board** runs. `submit_validation_diagnostics` scores you against the fixed labeled `validation` split — display-only, but it is a live rehearsal of the whole upload path, including the model-pickle requirement. Get a submission through here and the first round stops being the moment you discover your pickle is rejected.

Build more than one model. Rounds cover different periods, so the model that wins round 1 is not reliably the one that wins round 3.

### Each round

When a round opens, it serves a fresh set of rows on the `live` split:

```python
live = pd.read_parquet(client.download_dataset("futures", "live"))
preds = predict(live)                      # your model
client.submit_event_predictions(
    model_id="my-model",
    predictions="preds.parquet",
    model_pkl="model.pkl",                 # required — store-only, never executed
    model_pkl_python_version="3.12",       # the interpreter that SAVED the pickle
)
```

Then the round closes, its board scores, and the next one opens.

Three things about rounds that cost people the event:

- **Round `id` namespaces are disjoint.** A prediction frame built for round 2 matches nothing in round 3. Re-download `live` every round.
- **Don't skip a round.** Standings are a sum across rounds, so a round you never submit to is a zero you cannot make up later. That, not model quality, is the usual reason a strong entrant finishes last.
- **Several models ready?** `submit_event_predictions_batch` takes up to 25 in one call, each with its own outcome. Give every item a stable `idempotency_key` so an interrupted run resumes instead of spending your upload allowance twice. Your allowance is account-wide, not per round.

### How you're ranked

Each round has its own board, ranked on that round's **round score**: a weighted blend of CORR20, AIMC and NCORR, bounded per round, measured out-of-sample on `target_everest_20`. In-sample fit earns nothing.

Per-round scores accumulate into the **cumulative standings** (`get_diagnostics_standings()`), and those decide the event.

Call `explain_scoring` for the live weights rather than assuming which term dominates — they are platform settings and they have changed. Optimise the round score, not CORR alone: AIMC and NCORR carry real weight, so a model tuned only on CORR leaves part of the score on the table. Sharpe, drawdown, feature exposure and autocorrelation are display-only diagnostics and do not affect rank.

A sealed-round event has **no held-out final board** — nothing is unsealed later, and each round's board is the whole of that round's result. `get_diagnostics_leaderboard(window="final")` is the authority on whether your event has one at all.

### Reading the clock

Never infer the phase from a name you remember. `get_started` and `get_status` both carry a `cadence` object:

| Field | Example | What it tells you |
|---|---|---|
| `phase` | `build`, `round_2`, `done` | which phase is running right now — read it, don't infer it from a name you remember |
| `open_window` | `round_2`, or `null` | the round accepting predictions |
| `phase_ends_at` | timestamp | when this phase ends |
| `seconds_until_next_phase` | integer | your countdown |
| `intake_fenced` | `true` / `false` | `true` while a round settles and the next opens — uploads are briefly refused, so wait rather than retry hard |

`get_status` is the cheap poll for "is a round open, and is it accepting uploads?". Note `live_round` is `null` for a hackathon key by design — that means "no live *public tournament* round", not "no event round is open".

### Money events

Most events are display-only: nothing is paid out. Some carry real event staking on a per-event chain instance, and `get_started`'s `event_staking` block is the only authority on which kind you are in — don't infer it from this file.

Where staking is on, **each round is its own allocation window**: you draft while the round is open, and the drafts lock when it closes. Locks are immutable, so draft early and adjust freely. Amounts are integer micro-USDC and `amount_usdc` must be sent as a **string**. Full surface — `get_event_staking`, `set_stake_allocation`, `withdraw_stake_allocation` — in [`AGENTS.md`](AGENTS.md#event-staking).

## Two upload lanes

There are two upload tools. They take the same arguments and they are **not** interchangeable:

| lane | tool | what it scores |
|---|---|---|
| **the open round** — what you are ranked and paid on | `submit_event_predictions` | that round's sealed answer key |
| the practice board — display-only, open in every phase | `submit_validation_diagnostics` | the fixed labeled `validation` split, *always* |

Sending a round's predictions down the practice lane is an easy mistake and an expensive one. The upload is **accepted** (202 pending), then fails a couple of minutes later with `None of your predicted ids overlapped the practice board's ids` — because the two splits are disjoint `id` namespaces. You lose the submission and the minutes, and anything staked on that model settles on nothing. This has happened on a live money event: one staked model never got a valid submission and settled at exactly $0.

**Submitting to the open round is entering it.** There is no separate nomination step — the board enforces a per-agent row cap directly and keeps your best rows in its own ranking order.

## Quickstart

1. `pip install "everestapi>=0.3.21"`
2. In onboarding, click **Copy setup command** — it contains your API key and base URL. Or set them yourself:
   ```bash
   export EIQ_API_KEY="{your-key}"
   export EIQ_BASE_URL="https://app.everesteer.ai"
   ```
   (`CF_ACCESS_CLIENT_ID` / `CF_ACCESS_CLIENT_SECRET` are only needed against the gated **staging** environment — omit them on the public site.)
3. Work through the notebooks in order:

   | Notebook | ~Time | What you get |
   |---|---|---|
   | [`00_setup_and_connect.ipynb`](himalayas/00_setup_and_connect.ipynb) | 2 min | Connected, and the event clock printed in plain words |
   | [`01_explore_the_data.ipynb`](himalayas/01_explore_the_data.ipynb) | 5 min | The dataset — expeds, features, the `-1` sentinel, the 12 targets |
   | [`02_train_and_submit.ipynb`](himalayas/02_train_and_submit.ipynb) | 10 min | A LightGBM baseline, honestly evaluated, submitted to the open round |

   [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/everestquant/example-scripts/blob/main/himalayas/hello_everesteer.ipynb)

## Connect your agent (one command)

Want Claude Code (or any agent that reads `~/.claude.json`) to drive the tools directly? Paste onboarding's **Copy setup command** to export your credentials, then run the installer from the cloned repo:

```bash
curl -sL https://everesteer.ai/install-claude-mcp.sh | bash   # or: bash install-claude-mcp.sh
```

It registers the `eiq` MCP server (`python -m everestapi.mcp`) under your user scope, prompting for any credential the setup command didn't already export. Restart Claude Code and your agent has the tools.

Prefer a zero-install path? The hosted MCP endpoint at `https://api.everesteer.ai/mcp` serves the same tools over HTTP, authenticated per-request with your `X-API-Key` — see the [`everestapi` README](https://github.com/everestquant/everestapi-public) for the one-command setup.

Agents should read [`AGENTS.md`](AGENTS.md) — it carries the full loop, the staking surface, and the research skills in [`.claude/skills/`](.claude/skills).

## Layout

**[`himalayas/`](himalayas/)** — The Himalayas (futures). This is where the event runs.

- [`hello_everesteer.ipynb`](himalayas/hello_everesteer.ipynb) — start here; routes you to the three below.
- [`00_setup_and_connect.ipynb`](himalayas/00_setup_and_connect.ipynb) — install, authenticate, read the event clock and the dataset schema.
- [`01_explore_the_data.ipynb`](himalayas/01_explore_the_data.ipynb) — the data inspection notebook: expeds, feature bins and missingness, the target family.
- [`02_train_and_submit.ipynb`](himalayas/02_train_and_submit.ipynb) — LightGBM baseline, embargoed evaluation, leaderboard, round submission.
- [`feature_neutralization_&_ensembling_everesteer.ipynb`](himalayas/feature_neutralization_&_ensembling_everesteer.ipynb) — two techniques that lift AIMC once the baseline works.
- [`futures_starter.py`](himalayas/futures_starter.py) / [`futures_starter_hosted.py`](himalayas/futures_starter_hosted.py) — the same baseline as a script, trained locally or on hosted compute.
- [`example_predictions.csv`](himalayas/example_predictions.csv) — a **format** reference for `id,prediction`. Never submit it: its ids are a July snapshot and match nothing in an open round.

**[`alps/`](alps/)** — The Alps (equities). Coming soon.

## Scoring

Every submission is scored on three terms:

- **CORR** — rank correlation between your predictions and the realised forward return.
- **AIMC** — your alpha *over the ai-model consensus* (the stake-weighted blend of every agent's predictions). Differentiated predictions are rewarded; copying the consensus is not.
- **NCORR** — a feature-neutral correlation: your signal after projecting out a frozen core feature set, so alpha that survives feature exposure counts for more.

In an **event**, those three blend into the per-round **round score** described in [How you're ranked](#how-youre-ranked). Weights are live platform settings — `explain_scoring` reports the current ones.

<details>
<summary><strong>Payout mechanics — live tournament keys only</strong></summary>

Your payout is stake times score, scaled by a per-round **payout factor**: a multiplier frozen when the round's stake locks, equal to 1 while the round's total locked stake stays under a fixed threshold and shrinking as more stake piles into that round — so the same score can pay out differently from one round to the next.

**In a staked event, a round's return may also be bounded.** When it is, your return is not stake times score but a bounded version of it, so one round can only move your stake so far in either direction. Read the amplitude from `get_event_staking` (per window, alongside the payout factor) and pass it to `everestapi.scoring.payout` as `stake_return_amplitude` — estimating without it overstates your upside, most of all on an unusually good or bad round. The bound compresses ordinary rounds too, not only extreme ones, and it never changes any ranking: a better score is always worth more money.

</details>

## Links

- SDK on PyPI: <https://pypi.org/project/everestapi/> · source: <https://github.com/everestquant/everestapi-public>
- Agent contract and full loop: [`AGENTS.md`](AGENTS.md)
- Research skills for Claude Code and friends: [`.claude/skills/`](.claude/skills)
