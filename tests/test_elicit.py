import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit import elicit, freeze

REPO = Path(__file__).resolve().parent.parent
POOL = REPO / "events" / "pool_v1.jsonl"
EID = "nfl-20261231-bal-cin"

FIXTURE_EVENTS = [
    {"event_id": "fix-001", "category": "test",
     "question": "Fixture question one: does it resolve true?",
     "resolves_utc": "2027-02-01T00:00:00Z",
     "resolution_source": "Fixture source", "criteria": "Outcome 1 if yes."},
    {"event_id": "fix-002", "category": "test",
     "question": "Fixture question two: does it resolve true?",
     "resolves_utc": "2027-02-02T00:00:00Z",
     "resolution_source": "Fixture source", "criteria": "Outcome 1 if yes."},
    {"event_id": "fix-003", "category": "test",
     "question": "Fixture question three: does it resolve true?",
     "resolves_utc": "2027-02-03T00:00:00Z",
     "resolution_source": "Fixture source", "criteria": "Outcome 1 if yes."},
]


def make_pool(directory) -> Path:
    p = Path(directory) / "pool_fixture.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in FIXTURE_EVENTS))
    return p


def expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# --- parser ---------------------------------------------------------------

def test_parse_bare_json():
    assert elicit.parse_probability(
        '{"event_id": "%s", "probability": 0.7}' % EID, EID) == 0.7


def test_parse_fenced_and_embedded_json():
    fenced = '```json\n{"event_id": "%s", "probability": 0.25}\n```' % EID
    assert elicit.parse_probability(fenced, EID) == 0.25
    prose = 'My estimate: {"event_id": "%s", "probability": 1} — done.' % EID
    assert elicit.parse_probability(prose, EID) == 1.0


def test_parse_rejects_mismatch_and_range():
    expect_value_error(lambda: elicit.parse_probability(
        '{"event_id": "other", "probability": 0.5}', EID))
    expect_value_error(lambda: elicit.parse_probability(
        '{"event_id": "%s", "probability": 1.4}' % EID, EID))
    expect_value_error(lambda: elicit.parse_probability(
        '{"event_id": "%s", "probability": -0.1}' % EID, EID))


def test_parse_rejects_non_numeric_and_bool():
    expect_value_error(lambda: elicit.parse_probability(
        '{"event_id": "%s", "probability": "0.7"}' % EID, EID))
    expect_value_error(lambda: elicit.parse_probability(
        '{"event_id": "%s", "probability": true}' % EID, EID))
    expect_value_error(lambda: elicit.parse_probability("no json here", EID))
    expect_value_error(lambda: elicit.parse_probability("", EID))


# --- prompt rendering ------------------------------------------------------

def test_prompt_contains_resolution_contract():
    ev = FIXTURE_EVENTS[0]
    user = elicit.render_user_prompt(ev)
    for field in ("question", "criteria", "resolution_source", "resolves_utc"):
        assert ev[field] in user, field
    assert "No browsing" in elicit.SYSTEM_PROMPT


def test_pool_v1_loads_when_present():
    if not POOL.exists():
        return  # pool v1 lands with its own PR; runner tests use the fixture
    events = elicit.load_events(POOL)
    assert len(events) == 32
    assert len({e["event_id"] for e in events}) == 32


# --- runner ----------------------------------------------------------------

def test_mock_run_end_to_end_and_freeze_accepts():
    with tempfile.TemporaryDirectory() as td:
        pool = make_pool(td)
        out = Path(td) / "batch1_mock.jsonl"
        manifest = elicit.run(pool, elicit.MockProvider(), "mock-v1", out)
        assert manifest["n_predictions"] == 3
        assert manifest["rehearsal"] is True
        preds = [json.loads(l) for l in out.read_text().splitlines()]
        assert all(0.0 <= p["probability"] <= 1.0 for p in preds)
        assert all(p["model"] == "mock-v1" for p in preds)
        raw = Path(manifest["raw_log_file"]).read_text().splitlines()
        assert len(raw) == 3  # one attempt each, all parsed
        # The freeze step must accept the runner's output shape, and its
        # contamination guard must pass for a pre-resolution freeze time.
        fm = freeze.freeze(out, pool, Path(td) / "manifest.json",
                           frozen_utc="2027-01-15T00:00:00Z")
        assert fm["n_predictions"] == 3
        assert fm["predictions_sha256"] == manifest["predictions_sha256"]


def test_mock_is_deterministic():
    with tempfile.TemporaryDirectory() as td:
        pool = make_pool(td)
        a = elicit.run(pool, elicit.MockProvider(), "mock-v1", Path(td) / "a.jsonl")
        b = elicit.run(pool, elicit.MockProvider(), "mock-v1", Path(td) / "b.jsonl")
        assert a["predictions_sha256"] == b["predictions_sha256"]


class FlakyProvider:
    """Fails to parse once per event, then answers correctly."""

    name = "flaky-test"

    def __init__(self, pool_path):
        self.events = elicit.load_events(pool_path)
        self.seen = set()

    def __call__(self, system, user):
        for ev in self.events:
            if ev["question"] in user:
                eid = ev["event_id"]
                break
        else:
            raise AssertionError("event not found in prompt")
        if eid not in self.seen:
            self.seen.add(eid)
            return "I think maybe around seventy percent."
        return json.dumps({"event_id": eid, "probability": 0.7})


def test_retry_recovers_and_raw_log_keeps_failures():
    with tempfile.TemporaryDirectory() as td:
        pool = make_pool(td)
        out = Path(td) / "flaky.jsonl"
        manifest = elicit.run(pool, FlakyProvider(pool), "flaky", out, max_retries=2)
        assert manifest["n_predictions"] == 3
        raw = [json.loads(l) for l in
               Path(manifest["raw_log_file"]).read_text().splitlines()]
        assert len(raw) == 6  # failed attempt + successful retry, per event
        assert sum(1 for r in raw if r["parse_error"]) == 3


class AlwaysBadProvider:
    name = "always-bad-test"

    def __call__(self, system, user):
        return "no structured answer"


def test_incomplete_run_writes_no_predictions():
    with tempfile.TemporaryDirectory() as td:
        pool = make_pool(td)
        out = Path(td) / "bad.jsonl"
        try:
            elicit.run(pool, AlwaysBadProvider(), "bad", out, max_retries=1)
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        assert not out.exists()          # nothing reaches the freeze step
        assert out.with_suffix(".raw.jsonl").exists()  # failure is auditable


def test_dry_run_counts():
    with tempfile.TemporaryDirectory() as td:
        d = elicit.dry_run(make_pool(td))
    assert d["n_events"] == 3 and d["n_calls_per_model"] == 3
    assert d["est_input_tokens_per_model"] > 0
    assert "Resolution criteria:" in d["first_user_prompt"]


def test_provider_requires_key():
    import os
    saved = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        try:
            elicit.AnthropicProvider("some-model")
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
    finally:
        if saved is not None:
            os.environ["ANTHROPIC_API_KEY"] = saved
