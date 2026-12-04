"""Resource names and frozen evaluation settings."""
from dataclasses import dataclass
from pathlib import Path
import json

MODELS = {
    "astra": ("GPT‑6.2 Astra", "ferry-gpt-6-2-astra"),
    "deepseek": ("DeepSeek V4.1 Flash", "ferry-deepseek-v4-1-flash"),
    "glm": ("GLM 5.4", "ferry-glm-5-4"),
}
TASKS = ("tts", "asr", "qa", "instructtts", "tta")
CASE_FILE = Path(__file__).with_name("cases.json")
GENERATIVE_TASKS = {"tts", "instructtts", "tta"}

SPECTROBENCH = "spectrobench-v1"
LEGACY = "legacy-48k"


@dataclass(frozen=True)
class SpectrumGrid:
    rate: int
    fft: int
    window: int
    hop: int
    min_frames: int
    max_frames: int
    iterations: int
    momentum: float = 0.0
    db_floor: int | None = None
    magnitude_reference: float = 1.0

    @property
    def bins(self):
        return self.fft // 2 + 1

    @property
    def geometry(self):
        return (
            f"Use a linear STFT magnitude spectrogram at {self.rate // 1000} kHz, N_FFT={self.fft}, "
            f"a {1000 * self.window / self.rate:g} ms ({self.window}-sample) Hann window, and "
            f"a {1000 * self.hop / self.rate:g} ms ({self.hop}-sample) hop. "
            f"Frequency bin k is k * {self.rate} / {self.fft} Hz ({self.rate / self.fft:g} Hz spacing)."
        )


SPECTRUM_GRIDS = {
    LEGACY: SpectrumGrid(48000, 2048, 2048, 480, 20, 600, 64),
    # 100 is the unnormalized STFT peak of a unit sinusoid at a Hann-window bin center.
    SPECTROBENCH: SpectrumGrid(16000, 1024, 400, 64, 200, 1500, 128, 0.99, -80, 100.0),
}

# Grid spacing of the Python input, separate from the display/vocoder frequency cutoff.
INPUT_GRIDS = {
    "pooled": {"frame_ms": 16, "bin_hz": 62.5, "bins": 128},
    "native8k": {"frame_ms": 10, "bin_hz": 23.4375, "bins": 342},
}

def cases():
    data = json.loads(CASE_FILE.read_text(encoding="utf-8"))
    if set(data) != set(TASKS) or any(len(items) != 5 for items in data.values()):
        raise ValueError("Expected five cases per task")
    ids = [row["id"] for items in data.values() for row in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")
    return data

def items():
    for task, rows in cases().items():
        for row in rows:
            if task == "instructtts":
                for variant, goal in row["variants"].items():
                    yield task, row, variant, goal
            else:
                yield task, row, None, {}
