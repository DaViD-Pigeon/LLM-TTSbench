"""Stateless Ferry Chat Completions, with no client context or tools."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import time

import requests

from .config import GENERATIVE_TASKS, INPUT_GRIDS, LEGACY, MODELS, SPECTROBENCH, SPECTRUM_GRIDS, TASKS, items

SYSTEM = "You are participating in a one-shot audio benchmark. Use only the current user message. Follow the requested answer format. Do not call tools or retrieve conversation history."
LEGACY_GRID = """Return only Python source defining draw() with no arguments. The evaluator supplies numpy as np.
Draw a real, finite and nonnegative linear magnitude array of shape (1025, T), with 80–600 frames.
Frequency row k is k * 48000 / 2048 Hz. One time hop is 480 samples at 48000 Hz (10 ms).
Magnitude should use the scale of the unnormalized 2048-sample Hann-window STFT, with prominent voiced peaks around 20–100 at normal level; silence near zero.
Draw magnitudes directly. Use no imports, files, data, audio waveform construction, FFT, STFT, external models, TTS, ASR, or random state. Ordinary numeric arithmetic, arrays, loops and helper functions are allowed. Use math through numpy.
A fixed 48 kHz Griffin–Lim reconstruction will decode the linear magnitude. Leave some leading and trailing silence. Do not include an explanation."""

SPECTROBENCH_GRID = SPECTRUM_GRIDS[SPECTROBENCH]
def generation_grid_prompt(min_frames=SPECTROBENCH_GRID.min_frames, max_frames=SPECTROBENCH_GRID.max_frames):
    return f"""Return only Python source defining draw() with no arguments. The evaluator supplies numpy as np.
{SPECTROBENCH_GRID.geometry}
Return a finite floating-point array of shape ({SPECTROBENCH_GRID.bins}, T), with {min_frames}–{max_frames} frames and values in [{SPECTROBENCH_GRID.db_floor}, 0] dB. Use 20 * log10(magnitude / {SPECTROBENCH_GRID.magnitude_reference:g}) for the unnormalized STFT magnitude. Do not peak-normalize individual clips. Use {SPECTROBENCH_GRID.db_floor} dB for silence.
Draw the spectrogram directly. Use no imports, files, data, audio waveform construction, FFT, STFT, external models, TTS, ASR, or random state. Ordinary numeric arithmetic, arrays, loops and helper functions are allowed. Use math through numpy.
A fixed blind Griffin–Lim reconstruction will convert the drawn magnitudes to audio. Leave some leading and trailing silence. Do not include an explanation."""


GRID = generation_grid_prompt()
GENERATION_PROMPTS = {SPECTROBENCH: GRID, LEGACY: LEGACY_GRID}

def save(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

def messages(task, row, goal, stimulus=None, profile="pooled", spectrum_profile=SPECTROBENCH):
    if task in GENERATIVE_TASKS:
        if task == "tta":
            body = f"Draw this non-speech sound from its description. Model the resonances, noise, dynamics, count and order of events.\n\nDescription: {row['text']}"
        else:
            body = ("Draw the speech spectrum for the exact text in conversational American English. "
                    "Use phoneme timing, vowel formants, harmonics, consonant closures and frication.\n"
                    f"\nText: {row['text']}\n"
                    f"Voice direction: {goal.get('instruction', 'Choose a natural adult conversational voice.')}")
        prompt = f"{GENERATION_PROMPTS[spectrum_profile]}\n\n{body}"
    else:
        grid = INPUT_GRIDS[profile]
        desc = ("The Python code below contains an English speech magnitude spectrogram. "
                "Read the code as text. Each digit string is a single time frame. "
                f"Time advances {grid['frame_ms']} ms; the {grid['bins']} digit positions "
                f"go from low to high in {grid['bin_hz']} Hz cells. Larger digits mean stronger energy.")
        if profile == "native8k":
            desc += " The first frequency bin is 0 Hz and the last is 7992.1875 Hz."
        if task == "asr":
            question = "What is the exact utterance, in spoken order? Return only your best transcription. Use [inaudible] for spans you cannot transcribe."
        else:
            options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABC", row["options"]))
            question = f"Question: {row['question']}\n{options}\nReturn only A, B, C, or UNKNOWN if the evidence is insufficient."
        if stimulus is None:
            raise ValueError(f"Missing stimulus for {row['id']}")
        prompt = f"{desc}\n\n```python\n{stimulus.rstrip()}\n```\n\n{question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]

def model_text(raw):
    """Remove the Ferry gateway queue prelude while keeping raw output on disk."""
    lines=raw.lstrip().splitlines(keepends=True)
    queue=False
    i=0
    while i<len(lines):
        row=lines[i].strip()
        if re.fullmatch(r"TRAE 排队中[：:]第\s*\d+\s*位(?:（[^）]*）)?",row):
            queue=True
        elif not (queue and (not row or row in {"排队结束，开始回答","TRAE 排队结束，开始回答"})):
            break
        i+=1
    return "".join(lines[i:]).strip()

def alias(value):
    return str(value).removesuffix("[1m]").replace("claude-", "ferry-", 1) if str(value).startswith("claude-") else str(value).removesuffix("[1m]")

def catalog(url, headers):
    response = requests.get(f"{url}/models", headers=headers, timeout=20)
    response.raise_for_status()
    return {alias(row["id"]) for row in response.json()["data"]}

class StreamToolCall(ValueError):
    def __init__(self, chunk):
        super().__init__("Unexpected streamed tool use")
        self.chunk = chunk


def stream_response(response):
    model = request_id = finish = usage = None
    chunks=[]
    gateway=[]
    for entry in response.iter_lines():
        if not entry.startswith(b"data:"):
            continue
        payload = entry[5:].lstrip()
        if payload == b"[DONE]":
            break
        line=json.loads(payload)
        model=line.get("model") or model
        request_id=line.get("id") or request_id
        usage=line.get("usage") or usage
        for choice in line.get("choices", []):
            delta=choice.get("delta",{})
            if delta.get("tool_calls") or delta.get("function_call"):
                raise StreamToolCall(line)
            text=delta.get("content")
            if isinstance(text,str):
                if not chunks and re.match(r"^TRAE\s*(排队|已进入|正在|等待)",text.lstrip()):
                    gateway.append(text.strip())
                else:
                    chunks.append(text)
            finish=choice.get("finish_reason") or finish
    return {"id":request_id,"model":model,"usage":usage,"gateway":gateway,
            "choices":[{"message":{"role":"assistant","content":"".join(chunks)},"finish_reason":finish}]}

def request_body(run, model, item, effort=None, spectrum_profile=SPECTROBENCH):
    task, row, _, goal = item
    stimulus, profile = None, "pooled"
    if task not in GENERATIVE_TASKS:
        folder = run / "inputs" / row["id"]
        stimulus = (folder / "spectrum.py").read_text()
        meta_file = folder / "source.json"
        if meta_file.is_file():
            profile = json.loads(meta_file.read_text()).get("grid_profile", "pooled")
    body = {"model": MODELS[model][1], "messages": messages(task, row, goal, stimulus, profile, spectrum_profile),
            "max_tokens": 16384 if task in GENERATIVE_TASKS else 8192}
    if effort is not None:
        body["reasoning_effort"] = effort
    return body

def run_case(run, url, headers, model, item, timeout, retry_errors, streaming=False, skip_missing=False,
             effort=None, body=None, *, spectrum_profile=SPECTROBENCH):
    task, row, variant, goal = item
    trial = row["id"] if variant is None else f"{row['id']}-{variant}"
    dest = run / "trials" / model / trial
    dest.mkdir(parents=True, exist_ok=True)
    record = dest / "response.json"
    expected_model = MODELS[model][1]
    if body is None:
        body = request_body(run, model, item, effort, spectrum_profile)
    request_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if skip_missing and not record.exists():
        return "skip"
    if record.exists():
        prior = json.loads(record.read_text())
        if prior["request_sha256"] != request_hash:
            raise ValueError(f"Request changed for {trial}; use a fresh run directory")
        if not retry_errors or prior["status"] != "transport_error":
            return prior["status"]
        save(dest / f"transport-attempt-{time.time_ns()}.json", prior)
    save(dest / "request.json", body)
    started = time.monotonic()
    result = dict(model=expected_model, task=task, case_id=row["id"], variant=variant,
                  request_sha256=request_hash, endpoint="/chat/completions")
    if task in GENERATIVE_TASKS:
        result["spectrum_profile"] = spectrum_profile
    try:
        outgoing = {**body, "stream": True} if streaming else body
        result["streaming"] = streaming
        with requests.post(f"{url}/chat/completions", json=outgoing, headers=headers, timeout=(10, timeout), stream=streaming) as response:
            response.raise_for_status()
            raw = stream_response(response) if streaming else response.json()
        choice = raw["choices"][0]
        message = choice["message"]
        if alias(raw.get("model")) != expected_model:
            raise ValueError(f"Unexpected response model: {raw.get('model')}")
        if message.get("role") != "assistant" or message.get("tool_calls") or message.get("function_call"):
            raise ValueError("Unexpected tool use or role in benchmark response")
        text = message.get("content")
        if not isinstance(text, str):
            text = ""
        (dest / "output.txt").write_text(text, encoding="utf-8")
        if raw.get("gateway"):
            result["gateway_messages"] = raw["gateway"]
        result.update(status="ok" if model_text(text) else "invalid_response",
                      returned_model=raw.get("model"), response_id=raw.get("id"),
                      finish_reason=choice.get("finish_reason"), usage=raw.get("usage"))
    except (requests.RequestException, ValueError, IndexError, KeyError, TypeError) as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        result.update(status="transport_error", error_type=type(error).__name__, http_status=status)
    result["elapsed_s"] = round(time.monotonic() - started, 2)
    save(record, result)
    print(f"{model}/{trial} {result['status']} {result['elapsed_s']}s", flush=True)
    return result["status"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, action="append", required=True)
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=160)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--stream",action="store_true")
    parser.add_argument("--skip-missing",action="store_true")
    parser.add_argument("--effort",choices=("low","medium","high","xhigh","max","ultra"))
    parser.add_argument("--spectrum-profile", choices=SPECTRUM_GRIDS, default=SPECTROBENCH)
    parser.add_argument("--trial",action="append",help="Limit to explicit trial IDs")
    args = parser.parse_args()
    url = os.environ.get("FERRY_BASE_URL", "http://127.0.0.1:8790/v1").rstrip("/")
    headers = {"Authorization": "Bearer " + os.environ.get("FERRY_API_KEY", "ferry")}
    ids = catalog(url, headers)
    for model in args.model:
        if MODELS[model][1] not in ids:
            raise ValueError(f"Exact model is missing from catalogue: {MODELS[model][1]}")
    expanded = []
    for item in items():
        task, row, variant, _ = item
        trial = row["id"] + (f"-{variant}" if variant else "")
        if (not args.task or task in args.task) and (not args.trial or trial in args.trial):
            expanded.append(item)
    jobs = [(model, item) for item in expanded for model in args.model]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, args.run, url, headers, model, item, args.timeout,
                               args.retry_errors, args.stream, args.skip_missing, args.effort,
                               spectrum_profile=args.spectrum_profile)
                   for model, item in jobs]
        for future in as_completed(futures):
            future.result()

if __name__ == "__main__":
    main()
