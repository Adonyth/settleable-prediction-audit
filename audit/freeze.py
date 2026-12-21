"""Freeze protocol: hash-committed prediction registry.

A freeze file is JSONL; each line: {event_id, model, probability, frozen_utc}.
freeze() writes a manifest with the file's sha256 and per-line hashes, and
refuses any prediction whose frozen_utc is not strictly before the event's
resolution time (contamination guard).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def load_events(path) -> dict:
    events = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            events[e["event_id"]] = e
    return events


def freeze(predictions_path, events_path, manifest_path, frozen_utc=None):
    events = load_events(events_path)
    frozen_utc = frozen_utc or datetime.now(timezone.utc).isoformat()
    lines = [l for l in Path(predictions_path).read_text().splitlines() if l.strip()]
    entries = []
    for line in lines:
        pred = json.loads(line)
        ev = events.get(pred["event_id"])
        if ev is None:
            raise ValueError(f"unknown event_id: {pred['event_id']}")
        p = pred["probability"]
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"probability out of range for {pred['event_id']}: {p}")
        if _parse(frozen_utc) >= _parse(ev["resolves_utc"]):
            raise ValueError(
                f"contamination guard: freeze time {frozen_utc} is not before "
                f"resolution {ev['resolves_utc']} for {pred['event_id']}")
        entries.append({
            "event_id": pred["event_id"],
            "model": pred["model"],
            "probability": p,
            "line_sha256": hashlib.sha256(line.encode()).hexdigest(),
        })
    manifest = {
        "frozen_utc": frozen_utc,
        "predictions_file": str(predictions_path),
        "predictions_sha256": hashlib.sha256(Path(predictions_path).read_bytes()).hexdigest(),
        "events_file": str(events_path),
        "n_predictions": len(entries),
        "entries": entries,
    }
    Path(manifest_path).write_text(json.dumps(manifest, indent=2))
    return manifest
