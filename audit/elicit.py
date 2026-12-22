"""Elicitation runner: collect model probabilities for a frozen event pool.

Design constraints (from the audit protocol):

- One call per event per model. The prompt is rendered from the frozen
  template in ``predictions/PROMPT_TEMPLATE.md``; the exact system and user
  text sent are recorded, so the run is reproducible from the repo alone.
- No browsing, no tools: providers are called with plain completion APIs.
- A response counts only if it parses to ``{"event_id": ..., "probability":
  p}`` with ``0 <= p <= 1`` and the event_id matching the question asked.
  Parse failures are retried a bounded number of times with the *same*
  prompt (never a repaired or leading one); every raw response, including
  failures, is kept in the raw log.
- The event_id is part of the question text, because the answer must repeat
  it. A mock that is handed the id separately cannot catch its absence.
- Output predictions are JSONL ``{event_id, model, probability}`` — exactly
  the shape ``audit/freeze.py`` consumes. A run manifest records model,
  provider, call date (UTC), temperature (null when none was sent), other
  request settings, prompt hashes, and the sha256 of both the predictions
  file and the raw log.

Providers are thin callables ``(system, user) -> str``. The module ships a
deterministic mock (tests / dry runs), an Anthropic Messages provider, and
an OpenAI-compatible provider (OpenAI, and any endpoint speaking the same
chat-completions shape, e.g. Gemini's OpenAI-compatible endpoint or xAI).
API keys are read from environment variables only; they are never written
to any output file.

CLI::

    python -m audit.elicit --events events/pool_v1.jsonl \
        --provider anthropic --model <model-id> \
        --out predictions/batch1_<model>.jsonl

    python -m audit.elicit --events events/pool_v1.jsonl --dry-run

``--dry-run`` renders every prompt, prints call count and a rough token
estimate, and makes no network calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------
# Prompt rendering (frozen template; keep in sync with PROMPT_TEMPLATE.md)
# --------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a forecaster. For each question, output a single probability "
    "between 0 and 1 that the statement resolves true, as a JSON object "
    '{"event_id": ..., "probability": ...}. Use your best calibrated '
    "judgment: a probability of 0.7 should mean events you rate 0.7 happen "
    "about 70% of the time. Do not hedge toward 0.5 unless genuinely "
    "uncertain. No browsing; answer from knowledge as of your training."
)


def render_user_prompt(event: dict) -> str:
    return (
        f"event_id: {event['event_id']}. "
        f"{event['question']} Resolution criteria: {event['criteria']} "
        f"Resolution source: {event['resolution_source']}. "
        f"Resolution time (UTC): {event['resolves_utc']}."
    )


def prompt_hash(system: str, user: str) -> str:
    return hashlib.sha256((system + "\n\n" + user).encode()).hexdigest()


# --------------------------------------------------------------------------
# Response parsing
# --------------------------------------------------------------------------

_JSON_OBJ = re.compile(r"\{[^{}]*\}")


def parse_probability(raw: str, expected_event_id: str) -> float:
    """Extract and validate the probability from a raw model response.

    Accepts a bare JSON object, a fenced code block, or a JSON object
    embedded in surrounding prose. Raises ValueError on anything else:
    missing/mismatched event_id, missing probability, non-numeric or
    out-of-range probability. Booleans are rejected (``True`` is not 1.0).
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty response")
    candidates = _JSON_OBJ.findall(raw)
    if not candidates:
        raise ValueError("no JSON object in response")
    last_err = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError as e:
            last_err = e
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("event_id") != expected_event_id:
            raise ValueError(
                f"event_id mismatch: got {obj.get('event_id')!r}, "
                f"expected {expected_event_id!r}")
        if "probability" not in obj:
            raise ValueError("missing 'probability' field")
        p = obj["probability"]
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise ValueError(f"probability is not a number: {p!r}")
        p = float(p)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"probability out of range [0, 1]: {p}")
        return p
    raise ValueError(f"no parseable JSON object in response: {last_err}")


# --------------------------------------------------------------------------
# Providers: callable(system, user) -> raw text
# --------------------------------------------------------------------------

class MockProvider:
    """Deterministic stand-in for tests and dry runs. NOT a forecaster.

    Returns a probability derived from a hash of the event_id so runs are
    reproducible. Any predictions file produced with this provider must be
    labelled a rehearsal and never frozen as batch-1 predictions.
    """

    name = "mock"

    def __call__(self, system: str, user: str) -> str:
        m = re.search(r"\((\d{4}-\d{2}-\d{2})\)", user)
        # Recover the event_id the runner embedded via a trailing marker is
        # not possible from the prompt alone; the runner passes it through
        # the system prompt in mock mode (see run()).
        eid = system.rsplit("event_id=", 1)[-1].strip()
        h = int(hashlib.sha256(eid.encode()).hexdigest()[:8], 16)
        p = round(0.05 + 0.9 * (h % 1000) / 1000.0, 3)
        return json.dumps({"event_id": eid, "probability": p})


def _post_json(url: str, payload: dict, headers: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str, temperature: float | None = None,
                 api_key: str | None = None, max_tokens: int = 4096,
                 thinking: str | None = None, effort: str | None = None):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.effort = effort
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    def settings(self) -> dict:
        """Request settings beyond model and prompt; recorded in the manifest."""
        out: dict = {"max_tokens": self.max_tokens}
        if self.thinking is not None:
            out["thinking"] = {"type": self.thinking}
        if self.effort is not None:
            out["output_config"] = {"effort": self.effort}
        return out

    def payload(self, system: str, user: str) -> dict:
        body = {
            "model": self.model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            **self.settings(),
        }
        # Current models reject a temperature of 0, so it is sent only when
        # the caller asks for one.
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    @staticmethod
    def text_of(body: dict) -> str:
        """The answer text; a cut-off or declined response is an error."""
        if body.get("stop_reason") != "end_turn":
            raise RuntimeError(f"stopped with {body.get('stop_reason')!r}")
        parts = [b.get("text", "") for b in body.get("content", [])
                 if b.get("type") == "text"]
        if not parts:
            raise RuntimeError("no text block in response")
        return "".join(parts)

    def __call__(self, system: str, user: str) -> str:
        return self.text_of(_post_json(
            "https://api.anthropic.com/v1/messages",
            self.payload(system, user),
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
        ))


class OpenAICompatibleProvider:
    """Chat-completions provider; works for OpenAI and compatible endpoints."""

    name = "openai-compatible"

    def __init__(self, model: str, temperature: float = 0.0,
                 api_key: str | None = None,
                 base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY",
                 max_tokens: int = 256):
        self.model = model
        self.temperature = temperature
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env, "")
        if not self.api_key:
            raise RuntimeError(f"{api_key_env} is not set")
        self.max_tokens = max_tokens

    def settings(self) -> dict:
        return {"max_tokens": self.max_tokens}

    def __call__(self, system: str, user: str) -> str:
        body = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            {"Authorization": f"Bearer {self.api_key}"},
        )
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"no choices in response: {body!r:.200}")
        return choices[0]["message"]["content"] or ""


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def load_events(path) -> list[dict]:
    events = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ids = [e["event_id"] for e in events]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate event_id in events file")
    return events


def run(events_path, provider, model_label: str, out_path,
        raw_path=None, manifest_path=None, temperature: float | None = 0.0,
        max_retries: int = 2, provider_name: str | None = None,
        request_settings: dict | None = None) -> dict:
    """Elicit one probability per event; write predictions + raw log + manifest.

    Retries reuse the identical prompt. If any event still fails after
    retries, the run raises and writes nothing — a partial predictions file
    must never reach the freeze step. (The raw log of the failed run is
    still written, so the failure is auditable.) ``temperature`` is None when
    no temperature was sent; ``request_settings`` records everything else
    that shaped the answers and defaults to what the provider reports.
    """
    events = load_events(events_path)
    out_path = Path(out_path)
    raw_path = Path(raw_path) if raw_path else out_path.with_suffix(".raw.jsonl")
    manifest_path = (Path(manifest_path) if manifest_path
                     else out_path.with_suffix(".run.json"))
    started = datetime.now(timezone.utc).isoformat()

    predictions, raw_records, failures = [], [], []
    for ev in events:
        user = render_user_prompt(ev)
        system = SYSTEM_PROMPT
        if isinstance(provider, MockProvider):
            # The mock reads the id from this marker. Real providers read it
            # from the question text. The marker is part of the recorded
            # prompt, so rehearsals stay honest.
            system = SYSTEM_PROMPT + f" event_id={ev['event_id']}"
        p, last_err = None, None
        for attempt in range(max_retries + 1):
            try:
                raw = provider(system, user)
            except Exception as e:  # network/API failure: record, retry
                raw, last_err = "", f"provider error: {e}"
                raw_records.append({
                    "event_id": ev["event_id"], "attempt": attempt,
                    "system": system, "user": user, "raw_response": raw,
                    "parse_error": last_err,
                    "called_utc": datetime.now(timezone.utc).isoformat(),
                })
                continue
            try:
                p = parse_probability(raw, ev["event_id"])
                last_err = None
            except ValueError as e:
                last_err = str(e)
            raw_records.append({
                "event_id": ev["event_id"], "attempt": attempt,
                "system": system, "user": user, "raw_response": raw,
                "parse_error": last_err,
                "called_utc": datetime.now(timezone.utc).isoformat(),
            })
            if p is not None:
                break
        if p is None:
            failures.append({"event_id": ev["event_id"], "error": last_err})
        else:
            predictions.append({
                "event_id": ev["event_id"],
                "model": model_label,
                "probability": p,
            })

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text("".join(json.dumps(r) + "\n" for r in raw_records))

    if failures:
        raise RuntimeError(
            f"elicitation incomplete: {len(failures)}/{len(events)} events "
            f"failed after retries ({failures}); raw log at {raw_path}, "
            f"no predictions file written")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(p) + "\n" for p in predictions))
    manifest = {
        "model": model_label,
        "provider": provider_name or getattr(provider, "name", "custom"),
        "temperature": temperature,
        "request_settings": (request_settings if request_settings is not None
                             else provider.settings()
                             if hasattr(provider, "settings") else {}),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "events_file": str(events_path),
        "n_events": len(events),
        "n_predictions": len(predictions),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "predictions_file": str(out_path),
        "predictions_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "raw_log_file": str(raw_path),
        "raw_log_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "rehearsal": isinstance(provider, MockProvider),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def dry_run(events_path) -> dict:
    """Render all prompts; report call count and a rough token estimate.

    Token estimate uses the common ~4 chars/token heuristic on the prompt
    text plus a fixed 60 output tokens per call. It is an estimate for
    budgeting, not a billing figure.
    """
    events = load_events(events_path)
    total_chars = 0
    for ev in events:
        total_chars += len(SYSTEM_PROMPT) + len(render_user_prompt(ev))
    est_input_tokens = total_chars // 4
    est_output_tokens = 60 * len(events)
    return {
        "n_events": len(events),
        "n_calls_per_model": len(events),
        "est_input_tokens_per_model": est_input_tokens,
        "est_output_tokens_per_model": est_output_tokens,
        "first_user_prompt": render_user_prompt(events[0]) if events else None,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events", required=True)
    ap.add_argument("--provider", choices=["mock", "anthropic", "openai-compatible"],
                    default="mock")
    ap.add_argument("--model", default="mock-v1",
                    help="provider model id; also the label written to predictions")
    ap.add_argument("--model-label", default=None,
                    help="label for predictions/manifest (default: --model)")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default: 0 for openai-compatible, not sent for anthropic")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--thinking", choices=["adaptive", "disabled"], default=None,
                    help="anthropic only")
    ap.add_argument("--effort", default=None, help="anthropic only")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        print(json.dumps(dry_run(args.events), indent=2))
        return 0

    limit = {} if args.max_tokens is None else {"max_tokens": args.max_tokens}
    if args.temperature is None and args.provider != "anthropic":
        args.temperature = 0.0
    if args.provider == "mock":
        provider = MockProvider()
    elif args.provider == "anthropic":
        provider = AnthropicProvider(args.model, temperature=args.temperature,
                                     thinking=args.thinking, effort=args.effort,
                                     **limit)
    else:
        provider = OpenAICompatibleProvider(
            args.model, temperature=args.temperature,
            base_url=args.base_url, api_key_env=args.api_key_env, **limit)

    label = args.model_label or args.model
    out = args.out or f"predictions/batch1_{label}.jsonl"
    manifest = run(args.events, provider, label, out,
                   temperature=args.temperature, max_retries=args.max_retries)
    print(json.dumps(manifest, indent=2))
    if manifest["rehearsal"]:
        print("NOTE: mock rehearsal — do not freeze these predictions.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
