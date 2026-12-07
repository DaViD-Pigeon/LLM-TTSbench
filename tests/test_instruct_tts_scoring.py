import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from evaluation.backends import AudioScorers
from evaluation.instruct_tts import PROTOCOL
from evaluation.instruct_tts.controls import (
    APSScorer,
    NeedsReview,
    json_sha256,
    numeric_tier,
    phrase_range,
)
from evaluation.instruct_tts.deear import KEYS, sha256
from evaluation.instruct_tts.scoring import points
from evaluation.runner import evaluate
from utils.manifest import input_signature

QUALITY = dict(dnsmos_bak=4.0, nisqa_mos=4.0, utmosv2=4.0)


class InstructTTSScoringTest(unittest.TestCase):
    def test_three_tiers_and_clipped_expressiveness(self):
        for tier, expected in (
            ("full", 93),
            ("partial", 83),
            ("none", 73),
            (None, None),
        ):
            result = points(0, tier, QUALITY, 1.3)
            self.assertEqual(result["overall_score"], expected)
        result = points(0.1, "partial", QUALITY, -0.0005)
        self.assertEqual(result["accuracy_score"], 27)
        self.assertEqual(result["deear_score"], 0)
        result = points(1, "none", {**QUALITY, "utmosv2": 0.75}, 0)
        self.assertEqual(result["utmosv2_score"], 2.25)
        with self.assertRaises(ValueError):
            points(-0.01, "full", QUALITY, 0.5)

    def test_numeric_intervals_are_inclusive_and_nested(self):
        self.assertEqual(numeric_tier(-2, [None, -2], [None, -0.5]), "full")
        self.assertEqual(numeric_tier(-0.5, [None, -2], [None, -0.5]), "partial")
        self.assertEqual(numeric_tier(-0.1, [None, -2], [None, -0.5]), "none")
        with self.assertRaises(ValueError):
            numeric_tier(1, [1, 3], [2, 4])

    def test_word_alignment_requires_one_occurrence(self):
        chunks = [
            {"text": " First", "timestamp": [0.2, 0.4]},
            {"text": " of", "timestamp": [0.4, 0.55]},
            {"text": " all,", "timestamp": [0.55, 0.8]},
        ]
        self.assertEqual(phrase_range(chunks, "First of all", "en"), [0.2, 0.8])
        with self.assertRaises(NeedsReview):
            phrase_range(chunks + chunks, "First of all", "en")
        with self.assertRaises(NeedsReview):
            phrase_range(chunks, "First of all right", "en")

    def test_runner_one_wave_and_hash_bound_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            rule = {
                "attribute": "reverb",
                "metric": "review",
                "target": "wet",
                "criterion": "A clearly audible short hall tail.",
            }
            case = {
                "id": "wet-01",
                "task": "instruct_tts",
                "split": "public",
                "input": {
                    "language": "en",
                    "attribute": "reverb",
                    "text": "Hello.",
                    "instruction": "Use audible hall reverb.",
                },
                "reference": {"control": rule},
            }
            folder = root / "instruct_tts" / case["id"]
            folder.mkdir(parents=True)
            wav = folder / "audio.wav"
            sf.write(wav, 0.1 * np.sin(np.arange(8000) * 0.05), 16000)
            expected = sha256(wav)
            (folder / "render.json").write_text(json.dumps({"audio_sha256": expected}))
            (folder / "response.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "input_sha256": input_signature(case),
                        "requested_model": "example",
                    }
                )
            )
            reviews = root / "reviews.jsonl"
            config = {
                "instruct_tts_protocol": "v1",
                "instruct_tts_reviews": str(reviews),
            }
            speech = patch("evaluation.instruct_tts.scoring.TTSScorer")
            expression = patch(
                "evaluation.instruct_tts.deear.predict",
                return_value={wav: dict.fromkeys(KEYS, 0.5)},
            )
            with speech as speech_class, expression as deear:
                scorer = speech_class.return_value
                scorer.measure.return_value = QUALITY
                scorer.asr.transcript.return_value = "Hello."
                review = dict(
                    id=case["id"],
                    candidate_sha256=expected,
                    control_sha256="0" * 64,
                    tier="partial",
                    reason="A faint tail.",
                )
                reviews.write_text(json.dumps(review) + "\n")
                report = evaluate([case], root, root, AudioScorers(config))["tasks"][
                    "instruct_tts"
                ]
                self.assertEqual(report["protocol"], PROTOCOL)
                self.assertIsNone(report["cases"][0]["score"])
                self.assertEqual(
                    report["review_queue"][0]["candidate_sha256"], expected
                )
                self.assertEqual(
                    report["review_queue"][0]["control_sha256"], json_sha256(rule)
                )
                deear.assert_called_once()
                self.assertEqual(deear.call_args.args[1], [wav])
                review["control_sha256"] = json_sha256(rule)
                reviews.write_text(json.dumps(review) + "\n")
                report = evaluate([case], root, root, AudioScorers(config))["tasks"][
                    "instruct_tts"
                ]
                self.assertEqual(report["cases"][0]["score"], 75.5)
                self.assertEqual(report["controls"]["reverb"]["partial"], 1)
                self.assertEqual(report["review_queue"], [])
                self.assertIsNone(report["score"])  # One language/attribute only.


if __name__ == "__main__":
    unittest.main()
