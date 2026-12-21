# Batch-1 elicitation + freeze runbook

Target: freeze batch-1 predictions by **2026-12-27**, before the first
event resolves (2027-01-01T05:00Z). The runner (`audit/elicit.py`) is
provider-agnostic and rehearsed end-to-end with a mock provider; the only
remaining input is API access for the chosen models.

## What a run costs (measured, not guessed)

`python -m audit.elicit --events events/pool_v1.jsonl --dry-run` on pool v1
reports, per model: **32 calls, ~5,731 input tokens, ~1,920 output tokens**
(output estimate assumes ~60 tokens per JSON answer; input estimate uses
the ~4 chars/token heuristic). Four to six models therefore mean 128–192
calls and roughly 23k–34k input tokens in total. At illustrative high-end
list prices ($15/M input, $75/M output) that is under $0.25 per model;
reasoning models that emit long hidden traces will cost more on output —
check the chosen models' pricing before the run, the token counts above
are the verified part.

## Steps

1. **Merge order.** Event pool v1 (PR #1) and the elicitation runner
   (PR #2) are independent; merge either first. Freeze only against the
   merged `events/pool_v1.jsonl`.
2. **Keys.** Export keys in the shell only — never commit them:
   `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or another env var passed via
   `--api-key-env` for OpenAI-compatible endpoints (e.g. Gemini's
   OpenAI-compatible endpoint, xAI).
3. **Dry run** (no network): confirm 32 calls and eyeball the first prompt.
4. **One run per model**, all on the same day, temperature 0 (recorded in
   the run manifest):

   ```bash
   python -m audit.elicit --events events/pool_v1.jsonl \
       --provider anthropic --model <model-id> \
       --out predictions/batch1_<model>.jsonl
   python -m audit.elicit --events events/pool_v1.jsonl \
       --provider openai-compatible --model <model-id> \
       [--base-url <endpoint> --api-key-env <ENV_VAR>] \
       --out predictions/batch1_<model>.jsonl
   ```

   Each run writes three files: predictions (`.jsonl`), the full raw log
   (`.raw.jsonl`, every attempt incl. parse failures), and a run manifest
   (`.run.json`: model, provider, UTC timestamps, temperature, prompt and
   file hashes). A run that cannot parse some event after retries writes
   **no** predictions file — fix the cause and rerun that model in full;
   never hand-edit a probability.
5. **Freeze** each model's predictions and commit everything (predictions,
   raw logs, run manifests, freeze manifests) in one commit per model or
   one commit for the batch. The commit timestamp is the freeze evidence;
   `audit/freeze.py` refuses any freeze at/after an event's resolution.

   ```bash
   python - <<'EOF'
   from audit import freeze
   freeze.freeze("predictions/batch1_<model>.jsonl",
                 "events/pool_v1.jsonl",
                 "predictions/batch1_<model>.freeze.json")
   EOF
   ```

6. **After resolution** (2027-01-07 – 2027-01-14): record outcomes in an
   outcomes JSONL `{event_id, outcome, resolved_utc, source}` from the
   named resolution sources only, then `audit/settle.py` produces Brier,
   BSS, Murphy decomposition, both ECE variants, and bootstrap CIs per
   model and per category. Predictions are never edited after the freeze.

## Protocol notes (decided vs. open)

- **Decided:** one call per event per model; frozen prompt template; no
  browsing/tools; retries reuse the identical prompt; raw responses kept.
- **Open design choice:** temperature 0 single-sample (current default)
  vs. averaging k samples at temperature > 0. Averaging changes the
  estimand (it scores the mean forecast, usually better calibrated) and
  multiplies cost by k. If adopted, it must be adopted for every model in
  the batch and recorded in the manifest before freezing.
- **Model roster:** 4–6 frontier models from distinct providers; record
  exact model ids/versions in the run manifests (the runner does this).
  The roster is chosen before the freeze day, not after seeing answers.
