"""Build provider-neutral understanding requests from cases and rendered artifacts.

The builder deliberately never reads or copies `gt` into requests. It performs
no audio processing and makes no model calls.

Usage:
  python scripts/build_model_requests.py --cases cases.jsonl --artifacts artifacts.jsonl \
      --representation text --prompt-style transform --out requests.jsonl
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


DEFAULT_PROMPT_STYLE = "transform"

SYSTEM = (
    "Use the supplied spectrogram as the evidence for your answer. Follow the task "
    "instructions and return exactly one JSON object without markdown or explanations."
)
TEXT_INPUT = (
    "The recording is encoded as a numeric spectrogram. Each line is one frequency band, "
    "ordered from low to high frequency. Comma-separated integers along the line give "
    "levels in dB for successive time blocks from the start of the recording."
)
IMAGE_INPUT = (
    "The attached grayscale image is a spectrogram. Time increases from left to right, "
    "frequency increases from bottom to top, and brighter pixels represent higher levels."
)
SPECTROGRAM_TRANSFORM = (
    "The clip was sampled as 16,000 mono samples per second. A short-time Fourier transform "
    "uses a 1,024-sample Hann window centered every 64 samples (4 ms), with zero padding at "
    "the clip edges. Each window measures energy at 513 nonnegative frequencies from 0 to "
    "8,000 Hz. The level is relative to a full-scale sinusoid. A 10 dB increase means ten "
    "times as much power before clipping. Values at -80 dB are at the display floor. 0 dB "
    "is the reference level."
)
TEXT_TRANSFORM = (
    "Each encoded cell averages power over eight adjacent FFT bins and ten successive "
    "STFT frames before conversion to dB, clipping to [-80, 0], and rounding to an integer. "
    "The last frequency band also includes 8,000 Hz, and the last time block uses all "
    "remaining frames. Read matrix[r][c] as energy in frequency band r, starting at "
    "125*r Hz, over the block starting at 0.040*c seconds. For example, matrix[4][25] "
    "covers approximately 500–625 Hz at 1.000–1.040 s."
)
IMAGE_TRANSFORM = (
    "Each pixel is one original FFT bin and one STFT frame. Row 0 measured from the bottom "
    "is 0 Hz and each row above adds 15.625 Hz. Column 0 represents a window centered at "
    "0 seconds and each column to the right adds 4 ms. Grayscale is linear in dB from "
    "black at -80 dB to white at 0 dB."
)
READING_GUIDE = (
    "Compare levels in neighboring time and frequency regions. Follow sustained bands "
    "and their spacing to locate harmonic sounds. Check where energy rises and falls "
    "to estimate timing. Brief changes across many frequencies can indicate an onset. "
    "Use the pattern of evidence across the clip for the requested answer."
)
TIMED_TASK_GUIDE = {
    "event_detection": (
        "Look for a distinct interval supported by the spectrogram for each label. "
        "Estimate its onset and offset from that interval. Return an empty list when "
        "the clip provides insufficient evidence for any listed class."
    ),
    "music_transcription": (
        "Estimate the fundamental from the lowest credible band and the spacing of "
        "its harmonics. For a fundamental of f Hz, the nearest MIDI note is "
        "round(69 + 12 * log2(f / 440)). Follow each note from its attack to its decay "
        "and assign a new entry when a distinct attack repeats the pitch."
    ),
}
SPOKEN_QA_INSTRUCTION = (
    "Recover the spoken question and its three choices from the spectrogram. "
    "Use the spoken information to select the correct option letter (A, B, or C)."
)

TASKS = {
    "asr": (
        "Transcribe the spoken words verbatim in {language}. Keep the original language.",
        '{"text":"<transcription>"}',
    ),
    "speech_qa": ("{question}\nOptions: {options}\nReturn one option letter.", '{"choice":"<letter>"}'),
    "event_classification": (
        "Identify the dominant target sound. Return exactly one label from: {options}",
        '{"class":"<label>"}',
    ),
    "event_detection": (
        "List each occurrence of a target sound using these exact labels: {options}. "
        "Start and end times are seconds from the start of the clip. "
        "Give overlapping or repeated occurrences their own entries. "
        'Return {{"events":[]}} if no target sound occurs.',
        '{"events":[{"class":"<label>","start_s":0.0,"end_s":1.0}]}',
    ),
    "audio_qa": (
        "{question}\nFor a yes/no question, answer yes or no. Otherwise, answer in one word.",
        '{"answer":"<answer>"}',
    ),
    "music_transcription": (
        "Transcribe all audible notes. Give integer MIDI pitch, start and end in seconds "
        "from the clip start, and a consistent voice label such as v1 or v2. "
        "List simultaneous and repeated notes separately.",
        '{"notes":[{"pitch_midi":60,"start_s":0.0,"end_s":1.0,"voice":"v1"}]}',
    ),
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def checked_bytes(artifact: dict, kind: str) -> bytes:
    path = Path(artifact[f"{kind}_path"])
    contents = path.read_bytes()
    expected = artifact.get(f"{kind}_sha256")
    if expected and hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"{path}: SHA-256 differs from artifact metadata")
    return contents


def manifest_artifact(case: dict, asset_root: Path) -> dict:
    """Load a published case's precomputed assets without opening its WAV."""
    if not all(key in case for key in ("spectrogram", "csv_path", "png_path")):
        raise ValueError(f"{case.get('case_id', case.get('id'))}: missing precomputed spectrogram fields; "
                         "use a published manifest or supply --artifacts")
    return resolve_artifact({
        **case["spectrogram"],
        "case_id": case.get("case_id", case.get("id")),
        "text_path": case["csv_path"],
        "png_path": case["png_path"],
    }, asset_root)


def resolve_artifact(artifact: dict, asset_root: Path) -> dict:
    result = dict(artifact)
    for key in ("text_path", "png_path"):
        result[key] = str((asset_root / result[key]).resolve())
    return result


def legacy_matrix(source: str) -> list[list[int]]:
    """Read a previously saved literal matrix without executing its Python wrapper."""
    nodes = ast.parse(source).body
    if len(nodes) != 1 or not isinstance(nodes[0], ast.FunctionDef):
        raise ValueError("Expected a single function in the legacy spectrogram")
    function = nodes[0]
    if function.name != "draw" or len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        raise ValueError("Expected one return value in the legacy spectrogram")
    return ast.literal_eval(function.body[0].value)


def read_text_matrix(artifact: dict) -> str:
    path = Path(artifact["text_path"])
    source = checked_bytes(artifact, "text").decode("utf-8").strip()
    legacy = artifact.get("text_encoding") is None and source.startswith("def draw(")
    if legacy:
        matrix = legacy_matrix(source)
    else:
        matrix = [[int(value) for value in line.split(",")] for line in source.splitlines()]

    if not isinstance(matrix, list) or not matrix or not isinstance(matrix[0], list) or not matrix[0]:
        raise ValueError(f"{path}: expected a nonempty numeric matrix")
    rows, cols = len(matrix), len(matrix[0])
    minimum, maximum = artifact.get("db_floor", -80), artifact.get("db_ceiling", 0)
    if (artifact.get("text_rows", rows), artifact.get("text_columns", cols)) != (rows, cols):
        raise ValueError(f"{path}: matrix shape differs from artifact metadata")
    if any(not isinstance(row, list) or len(row) != cols or any(
        type(value) is not int or not minimum <= value <= maximum for value in row
    ) for row in matrix):
        raise ValueError(f"{path}: expected a rectangular matrix of integer dB levels in range")
    return "\n".join(",".join(map(str, row)) for row in matrix)


def build_request(case: dict, artifact: dict, representation: str,
                  style: str = DEFAULT_PROMPT_STYLE) -> dict:
    task = case["task"]
    if task not in TASKS:
        raise ValueError(f"unknown task {task}")
    if case["case_id"] != artifact["case_id"]:
        raise ValueError("case and artifact IDs differ")
    spoken_qa = task == "audio_qa" and case.get("question_mode") == "spoken_mcq"
    if spoken_qa:
        instruction = SPOKEN_QA_INSTRUCTION
        schema = '{"choice":"<letter>"}'
    else:
        template, schema = TASKS[task]
        options = case.get("options")
        values = {
            "language": {"en": "English", "zh": "Mandarin Chinese"}.get(
                case.get("language"), case.get("language", "the specified language")),
            "question": case.get("question", ""),
            "options": json.dumps(options, ensure_ascii=False) if options is not None else "[]",
        }
        if task in ("speech_qa", "audio_qa") and not values["question"]:
            raise ValueError(f"{task} needs a question")
        if task in ("speech_qa", "event_classification", "event_detection") and not options:
            raise ValueError(f"{task} needs options/classes")
        instruction = template.format(**values)

    axis = ""
    if style in ("axes", "transform", "explained", "timing"):
        required = ("frequency_bin_hz", "frame_step_s", "db_floor", "db_ceiling")
        missing = [key for key in required if key not in artifact]
        if missing:
            raise ValueError(f"missing axis fields: {missing}")
        frequency_step = artifact["frequency_bin_hz"]
        frame_step = artifact["frame_step_s"]
        if representation == "image":
            frequency_step = artifact.get("png_frequency_bin_hz", frequency_step)
            frame_step = artifact.get("png_frame_step_s", frame_step)
        axis = (
            f"Frequency starts at 0 Hz with a {frequency_step} Hz step. "
            f"Time starts at 0 s with a {frame_step} s step. "
            f"Levels range from {artifact['db_floor']} to {artifact['db_ceiling']} dB."
        )
        if "duration_s" in artifact:
            axis += f" Clip duration: {artifact['duration_s']:.6f} s."
        axis = "\n" + axis

    representation_version = artifact["representation_version"]
    if representation == "text":
        payload = read_text_matrix(artifact)
        if representation_version == "pilot_stft_v1":
            representation_version = "pilot_stft_csv_v2"
        prefix = TEXT_INPUT
        image_path = None
    elif representation == "image":
        path = Path(artifact["png_path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        checked_bytes(artifact, "png")
        payload = ""
        prefix = IMAGE_INPUT
        image_path = str(path)
    else:
        raise ValueError("representation must be text or image")

    if style in ("transform", "explained", "timing"):
        if representation_version not in ("pilot_stft_v1", "pilot_stft_csv_v2"):
            raise ValueError("This prompt requires the benchmark STFT configuration")
        mapping = TEXT_TRANSFORM if representation == "text" else IMAGE_TRANSFORM
        axis = f"\n\n{SPECTROGRAM_TRANSFORM}\n\n{mapping}" + axis
        if style in ("explained", "timing"):
            axis += f"\n\n{READING_GUIDE}"

    if style == "timing":
        if task not in TIMED_TASK_GUIDE:
            raise ValueError("The timing prompt applies to sound events and musical notes")
        duration = f"{artifact['duration_s']:.6f}".rstrip("0").rstrip(".")
        instruction += (
            f"\n{TIMED_TASK_GUIDE[task]} All intervals must satisfy "
            f"0 <= start_s < end_s <= {duration}. Use {duration} as end_s "
            "for an interval that continues to the end of the clip."
        )

    user_text = "\n\n".join(
        part for part in (prefix + axis, payload.rstrip(), instruction, f"Response shape: {schema}") if part
    )
    prompt_version = "understanding_v2_spoken_mcq" if spoken_qa else "understanding_v2"
    return {
        "case_id": case["case_id"],
        "task": task,
        "prompt_version": f"{prompt_version}_{style}",
        "representation_version": representation_version,
        "representation": representation,
        "system_text": SYSTEM,
        "user_text": user_text,
        "image_path": image_path,
        **({"image_sha256": hashlib.sha256(checked_bytes(artifact, "png")).hexdigest()} if representation == "image" else {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path,
                        help="Optional legacy artifact index; published cases embed their own metadata.")
    parser.add_argument("--asset-root", type=Path,
                        help="Base for relative CSV/PNG paths; defaults to the manifest's directory. "
                             "For HF task manifests, use the downloaded HF repository root.")
    parser.add_argument("--representation", choices=("text", "image"), required=True)
    parser.add_argument("--prompt-style", choices=("minimal", "axes", "transform", "explained", "timing"),
                        default=DEFAULT_PROMPT_STYLE,
                        help="Prompt style (default: transform; other styles are for ablations)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cases = read_jsonl(args.cases)
    # Hugging Face uses id; the source inventory uses case_id. Both carry task.
    cases = [{**case, "case_id": case.get("case_id", case.get("id"))} for case in cases]
    if args.artifacts:
        asset_root = args.asset_root or args.artifacts.resolve().parent
        artifacts = {row["case_id"]: resolve_artifact(row, asset_root)
                     for row in read_jsonl(args.artifacts)}
    else:
        asset_root = args.asset_root or args.cases.resolve().parent
        artifacts = {case["case_id"]: manifest_artifact(case, asset_root) for case in cases}
    requests = [
        build_request(case, artifacts[case["case_id"]], args.representation, args.prompt_style)
        for case in cases
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for request in requests:
            handle.write(json.dumps(request, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} requests to {args.out}")


if __name__ == "__main__":
    main()
