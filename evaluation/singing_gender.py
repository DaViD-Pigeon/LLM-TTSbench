"""Frozen Essentia Discogs-EffNet embeddings and MTG's vocal-music gender classifier."""
import hashlib
import math
from pathlib import Path

import numpy as np


BACKBONE = "discogs-effnet-bsdynamic-1.onnx"
HEAD = "gender-discogs-effnet-1.onnx"
FINGERPRINTS = {
    BACKBONE: "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c",
    HEAD: "e3e865d4bf36d4817f32ddab9452b2729f9e33a4d068d1c44ea44972a7999e91",
}
CLASSES = ("female", "male")  # Order in the authors' gender-discogs-effnet-1.json metadata.
METHOD = "essentia-gender-discogs-effnet-1"


def verify_weights(directory, name, sha):
    path = Path(directory) / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected frozen file: {name}")
    return path


class SingingGender:
    def __init__(self, weights):
        import essentia.standard as es
        import onnxruntime as ort

        def session(name):
            path = verify_weights(weights, name, FINGERPRINTS[name])
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

        self.backbone = session(BACKBONE)
        self.head = session(HEAD)
        self.frames = es.FrameGenerator
        self.mel = es.TensorflowInputMusiCNN()

    def predict(self, waveform, f0):
        if np.count_nonzero(np.asarray(f0) > 0) < 20:
            return {"method": METHOD, "predicted": None, "probabilities": {}, "patches": 0}
        wave = np.asarray(waveform, dtype=np.float32)
        if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
            raise ValueError("Expected a finite, single-channel 16 kHz singing waveform")
        frames = self.frames(wave, frameSize=512, hopSize=256, startFromZero=False)
        features = np.stack([self.mel(frame) for frame in frames])
        # Essentia's default discards incomplete tail patches. Repeat a short clip if it has no full patch.
        if len(features) < 128:
            features = np.tile(features, (math.ceil(128/len(features)), 1))[:128]
        patches = np.stack([features[i:i+128] for i in range(0, len(features)-127, 62)])
        embeddings, = self.backbone.run(["embeddings"], {"melspectrogram":patches})
        probabilities, = self.head.run(["activations"], {"embeddings":embeddings})
        if (probabilities.shape != (len(patches), 2) or not np.isfinite(probabilities).all()
                or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
            raise ValueError("Invalid Essentia classifier output")
        avg = probabilities.mean(axis=0)
        return {"method": METHOD, "predicted": CLASSES[int(np.argmax(avg))],
                "probabilities": dict(zip(CLASSES, map(float, avg))), "patches": len(patches)}
