"""Raw note matching and target-instrument coverage from YourMT3+ events."""

from evaluation.events import note_score

# Map the frozen task vocabulary from General MIDI programs (zero based).
# Keep other programs as distinct labels so their notes still count as insertions.
PROGRAM_LABELS = {
    0: "piano", 1: "piano", 3: "piano", 6: "piano", 7: "piano",
    24: "acoustic guitar", 25: "acoustic guitar",
    40: "violin", 41: "viola", 42: "cello", 43: "double bass",
    56: "trumpet", 57: "trombone", 58: "tuba", 60: "French horn",
    64: "saxophone", 65: "saxophone", 66: "saxophone", 67: "saxophone",
    68: "oboe", 70: "bassoon", 71: "clarinet", 73: "flute",
}


def decode_programs(notes):
    """Convert raw YourMT3+ events to the benchmark's instrument labels."""
    return [
        {
            **note,
            "instrument": "drums" if note["is_drum"] else PROGRAM_LABELS.get(
                note["program"], f"midi-program-{note['program']}"
            ),
        }
        for note in notes
    ]


def adherence_evidence(gold, predicted):
    strict = note_score(gold, predicted, instrument=True, offset=True)
    pitch = note_score(gold, predicted)
    target = {note["instrument"] for note in gold}
    found = {note["instrument"] for note in predicted}
    covered = target & found
    return {
        "instrument_note_f1": strict,
        "pitch_onset_f1": pitch,
        "instrument_coverage": {
            "hits": len(covered),
            "target_count": len(target),
            "recall": len(covered) / len(target),
            "target": sorted(target),
            "detected": sorted(found),
            "matched": sorted(covered),
            "missing": sorted(target - found),
            "extra": sorted(found - target),
        },
    }
