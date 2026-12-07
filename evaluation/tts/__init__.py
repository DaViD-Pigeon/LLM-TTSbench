"""Fixed-range Basic TTS scoring protocols."""

PROTOCOL_LEGACY = "tts-fixed-60-20-20-v1"
PROTOCOL_V1 = "tts-fixed-50-30-20-v2"
PROTOCOL_V2 = "tts-fixed-50-15-15-20-v4"
PROTOCOLS = {"legacy": PROTOCOL_LEGACY, "v1": PROTOCOL_V1, "v2": PROTOCOL_V2}


def resolve_protocol(name):
    if name in PROTOCOLS.values():
        return name
    if name == "tts-gt-50-30-20-v1":
        return PROTOCOL_V1
    if name in ("tts-gt-50-15-15-20-v2", "tts-fixed-50-15-15-20-v3"):
        return PROTOCOL_V2
    try:
        return PROTOCOLS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown Basic TTS protocol: {name}") from exc
