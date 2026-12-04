"""Validate reference or predicted events before scoring."""

import math


def _number(row, name):
    value = row[name]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def validate_notes(notes, *, offset=False, instrument=False):
    if not isinstance(notes, list):
        raise TypeError("Notes must be a JSON array")
    for n in notes:
        if not isinstance(n, dict):
            raise TypeError("Expected a note object")
        pitch = _number(n, "pitch")
        if int(pitch) != pitch or not 0 <= pitch <= 127 or _number(n, "onset") < 0:
            raise ValueError("Invalid MIDI pitch or negative onset")
        if offset and not _number(n, "offset") > n["onset"]:
            raise ValueError("Note offset must follow onset")
        if instrument and (not isinstance(n.get("instrument"), str) or not n["instrument"].strip()):
            raise ValueError("Note needs an instrument label")
    return notes


def validate_events(events, labels):
    if not isinstance(events, list):
        raise TypeError("Events must be a JSON array")
    for e in events:
        if not isinstance(e, dict) or e.get("label") not in labels:
            raise ValueError("Unexpected event or label")
        if _number(e, "onset") < 0 or _number(e, "offset") <= e["onset"]:
            raise ValueError("Invalid event interval")
    return events
