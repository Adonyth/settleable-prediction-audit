"""Settlement: join frozen predictions with recorded outcomes and score them.

Outcomes file is JSONL: {event_id, outcome (0/1), resolved_utc, source}.
Settlement never edits predictions; it only appends outcome records and
produces score reports.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import scoring


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def settle(predictions_path, events_path, outcomes_path):
    events = {e["event_id"]: e for e in load_jsonl(events_path)}
    outcomes = {o["event_id"]: o for o in load_jsonl(outcomes_path)}
    by_model = defaultdict(list)
    by_model_cat = defaultdict(list)
    unsettled = []
    for pred in load_jsonl(predictions_path):
        eid = pred["event_id"]
        if eid not in outcomes:
            unsettled.append(eid)
            continue
        pair = (pred["probability"], outcomes[eid]["outcome"])
        by_model[pred["model"]].append(pair)
        by_model_cat[(pred["model"], events[eid]["category"])].append(pair)

    def summarize(pairs):
        if len(pairs) < 5:
            return {"n": len(pairs), "note": "descriptive only (n<5)"}
        dec = scoring.murphy_decomposition(pairs)
        return {
            "n": len(pairs),
            "brier": scoring.brier(pairs),
            "brier_skill_score": scoring.brier_skill_score(pairs),
            "ece_equal_width": scoring.ece(pairs, mode="equal_width"),
            "ece_equal_mass": scoring.ece(pairs, mode="equal_mass"),
            "reliability": dec["reliability"],
            "resolution": dec["resolution"],
            "uncertainty": dec["uncertainty"],
            "brier_ci": scoring.bootstrap_ci(pairs, scoring.brier),
        }

    return {
        "models": {m: summarize(p) for m, p in sorted(by_model.items())},
        "by_category": {f"{m}|{c}": summarize(p) for (m, c), p in sorted(by_model_cat.items())},
        "unsettled_events": sorted(set(unsettled)),
    }
