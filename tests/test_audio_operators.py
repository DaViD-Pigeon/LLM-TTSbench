import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import soundfile as sf
import torch

from evaluation.audio_judge import ChecklistJudge, PAMQuality
from evaluation.instrument_scoring import adherence_evidence, decode_programs


class AudioOperatorTests(unittest.TestCase):
    def test_pam_repeats_short_clips_and_retains_the_last_window(self):
        scorer = PAMQuality.__new__(PAMQuality)
        scorer.model = Mock()
        scorer.model.evaluate.return_value = ([0.625], None)
        size = 7 * 44100
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "clip.wav"
            for count in (size // 2, size, size + 7000):
                with self.subTest(samples=count):
                    wave = np.linspace(-0.2, 0.8, count, dtype="float32")
                    sf.write(wav, wave, 44100, subtype="FLOAT")
                    self.assertEqual(scorer.score(wav), 0.625)
                    windows, offsets = scorer.model.evaluate.call_args.args
                    expected = np.tile(wave, 2) if count < size else wave[:size]
                    self.assertTrue(torch.equal(windows[0], torch.from_numpy(expected)))
                    self.assertEqual(offsets, [0, 1 + int(count > size)])
                    if count > size:
                        self.assertTrue(torch.equal(windows[-1], torch.from_numpy(wave[-size:])))

    def test_judge_keeps_question_order_and_rejects_mismatches(self):
        judge = ChecklistJudge.__new__(ChecklistJudge)
        judge.model = Mock()
        questions = [{"dimension": "source", "question": "Is there a bell?"},
                     {"dimension": "detail", "question": "Does it ring twice?"}]
        rows = [SimpleNamespace(id=i, question=q["question"], p_yes=p)
                for i, (q, p) in enumerate(zip(questions, (0.8, 0.3)))]
        judge.model.judge.return_value = SimpleNamespace(mode="logits", items=rows)
        self.assertEqual(judge.probabilities("a.wav", questions), [0.8, 0.3])
        rows.reverse()
        with self.assertRaises(ValueError):
            judge.probabilities("a.wav", questions)

    def test_program_decoding_and_target_coverage_share_one_transcription(self):
        raw = {"pitch": 60, "onset": 0.1, "offset": 0.4, "is_drum": False}
        notes = decode_programs([{**raw, "program": 0}, {**raw, "program": 42},
                                 {**raw, "program": 100}, {**raw, "program": 0, "is_drum": True}])
        gold = [notes[0], {**notes[1], "instrument": "violin"}]
        result = adherence_evidence(gold, notes)
        self.assertEqual(result["instrument_coverage"]["recall"], 0.5)
        self.assertEqual(result["instrument_coverage"]["extra"], ["cello", "drums", "midi-program-100"])
        self.assertEqual(result["instrument_note_f1"]["tp"], 1)
        self.assertEqual(result["pitch_onset_f1"]["tp"], 2)

    def test_aps_review_binds_the_returned_evidence_to_the_input(self):
        import hashlib
        import json
        from unittest.mock import patch
        from evaluation.instruct_tts.controls import json_sha256
        from evaluation.instruct_tts.review import listen, MODEL

        control = {"attribute": "pitch", "criterion": "high pitch"}
        case = {"id": "review", "input": {"language": "en", "text": "Hello",
                "instruction": "Speak in a high pitch", "attribute": "pitch"},
                "reference": {"control": control}}
        verdict = {"tier": "partial", "reason": "varies", "evidence": "falls", "heard": "hello"}
        reply = {"status": "completed", "model": MODEL, "id": "reply",
                 "output": [{"content": [{"type": "output_text", "text": json.dumps(verdict)}]}]}
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "candidate.wav"
            wav.write_bytes(b"original")
            with patch("evaluation.instruct_tts.review.subprocess.run") as convert, \
                    patch("evaluation.instruct_tts.review.requests.post") as post:
                convert.return_value.stdout = b"converted"
                post.return_value.json.return_value = reply
                result = listen(case, wav, api_key="test")
                self.assertEqual(convert.call_args.kwargs["input"], b"original")
                self.assertEqual(result["judge_request_sha256"], json_sha256(post.call_args.kwargs["json"]))
            self.assertEqual(result["tier"], "partial")
            self.assertEqual(result["control_sha256"], json_sha256(control))
            self.assertEqual(result["candidate_sha256"], hashlib.sha256(b"original").hexdigest())
            self.assertEqual(result["judge_audio_sha256"], hashlib.sha256(b"converted").hexdigest())
