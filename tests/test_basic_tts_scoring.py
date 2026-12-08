import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.backends import AudioScorers
from evaluation.runner import evaluate
from evaluation.tts import PROTOCOL_V1
from evaluation.tts.overall_score import PESQ_RANGE, overall_score
from utils.manifest import input_signature


class TestBasicTTSScoring(unittest.TestCase):
    def test_fixed_metric_endpoints_and_clipping(self):
        score = overall_score(error_rate=0.2, dnsmos=3, squim_pesq=2)
        self.assertEqual(score["accuracy_score"], 40.0)
        self.assertEqual(score["dnsmos_score"], 15.0)
        self.assertAlmostEqual(score["squim_pesq_score"], 20 / (PESQ_RANGE[1] - 1))
        for error, raw, expected in ((0, 5, 100), (1.2, 0.8, 0)):
            with self.subTest(error=error, raw=raw):
                self.assertEqual(overall_score(
                    error_rate=error, dnsmos=raw, squim_pesq=raw,
                )["overall_score"], expected)

    def test_frozen_manifest_scores_wer_and_cer_via_the_run_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "gt.flac"
            reference.write_bytes(b"fixture reference")
            digest = hashlib.sha256(reference.read_bytes()).hexdigest()
            cases = []
            for lang, text in (("en", "The lamp is on."), ("zh", "燈亮了。")):
                case = {
                    "id": lang, "task": "tts", "input": {"language": lang, "text": text},
                    "reference": {"audio": reference.name}, "audio": {"sha256": digest},
                }
                cases.append(case)
                folder = root / "tts" / lang
                folder.mkdir(parents=True)
                wav = folder / "audio.wav"
                wav.write_bytes(b"fixture candidate")
                (folder / "render.json").write_text(json.dumps({
                    "audio_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                }))
                (folder / "response.json").write_text(json.dumps({
                    "status": "ok", "input_sha256": input_signature(case),
                }))
            scorer = AudioScorers({"tts_protocol": "v1", "tts_gt_baseline": "missing.jsonl"}, base=root)
            simplify = SimpleNamespace(convert=lambda text, variant: text.replace("燈", "灯"))
            with (
                patch.dict("sys.modules", {"zhconv": simplify}),
                patch.object(scorer.basic_tts.asr, "transcript", side_effect=["the lamp on", "灯亮"]),
                patch.object(scorer, "quality", return_value={"dnsmos_ovrl": 2, "squim_pesq": 2}),
            ):
                task = evaluate(cases, root, root, scorer)["tasks"]["tts"]
            en, zh = task["cases"]
            self.assertEqual(task["protocol"], PROTOCOL_V1)
            self.assertEqual((en["wer"], zh["cer"]), (0.25, 1 / 3))
            self.assertEqual(en["dnsmos_score"], 7.5)
            self.assertAlmostEqual(en["squim_pesq_score"], 20 / (PESQ_RANGE[1] - 1))
            self.assertAlmostEqual(task["score"], (en["overall_score"] + zh["overall_score"]) / 2)
            self.assertEqual(task["metrics"]["wer"]["reference_units"], 4)

            reference.unlink()
            with (
                patch.dict("sys.modules", {"zhconv": simplify}),
                patch.object(scorer.basic_tts.asr, "transcript", side_effect=["the lamp on", "灯亮"]),
                patch.object(scorer, "quality", return_value={"dnsmos_ovrl": 2, "squim_pesq": 2}),
            ):
                without_gt = evaluate(cases, root, root, scorer)["tasks"]["tts"]
            self.assertEqual(task, without_gt)


if __name__ == "__main__":
    unittest.main()
