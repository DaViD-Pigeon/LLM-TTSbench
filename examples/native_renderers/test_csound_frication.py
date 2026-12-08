"""Csound score emission for archived sibilants and intentional percussive contacts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.native_renderers import engines

with patch.dict(sys.modules, {"engines": engines}):
    from examples.native_renderers import render_native


class CsoundFricationTests(unittest.TestCase):
    def score_events(self, events, *, general=False, impacts=False, frication=False):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(engines, "execute"), patch.object(engines.sf, "read"):
                engines.csound(
                    root, {"duration": 1, "events": events}, {"csound": "csound"},
                    root / "out.wav", general, allow_impacts=impacts,
                    allow_frication=frication,
                )
            return [line for line in (root / "voice.sco").read_text().splitlines()
                    if line.startswith("i ")]

    def test_speech_drops_legacy_turbulence_and_bypass(self):
        voice = [10, 0, 0.001, 160, 0.8, 500, 80, 1500, 100, 2500, 140, 0.5]
        hiss = [20, 0.25, 0.001, 1, 6000, 2500, 1]
        self.assertEqual(self.score_events([voice, hiss]), self.score_events([voice]))

    def test_general_voice_drops_noise_bursts_and_percussive_substitutes(self):
        sung = [33, 0, 0.8, 0.2, 294, 600, 90, 0.01, 0.05]
        burst = [32, 0.4, 0.3, 1, 4500, 1600, 0.05]
        strike = [34, *burst[1:]]
        self.assertEqual(
            self.score_events([sung, burst, strike], general=True),
            self.score_events([sung], general=True),
        )

    def test_nonvocal_legacy_impact_drives_one_modal_strike(self):
        burst = [32, 0.25, 0.08, 0.2, 800, 350, 0.02]
        strike = [34, *burst[1:]]
        emitted = self.score_events([burst], general=True, impacts=True)
        self.assertEqual(emitted, self.score_events([strike], general=True, impacts=True))
        self.assertEqual(emitted, ["i 34 0.25 0.08 0.2 800 350 0.02"])

    def test_tta_preserves_legacy_noise_and_adds_environmental_instruments(self):
        burst = [32, 0.25, 0.08, 0.2, 800, 350, 0.02]
        noise = [35, 0, 0.8, 0.2, 1000, 3000, 1500, 0.02, 0.1, 8, 0.5, 0.3]
        sweep = [36, 0, 0.8, 0.1, 500, 800, 0.02, 0.1, 3, 0.5, 4, 20]
        emitted = self.score_events(
            [burst, noise, sweep], general=True, impacts=True, frication=True,
        )
        self.assertEqual(emitted, [
            "i 35 0 0.8 0.2 1000 3000 1500 0.02 0.1 8 0.5 0.3",
            "i 36 0 0.8 0.1 500 800 0.02 0.1 3 0.5 4 20",
            "i 37 0.25 0.08 0.2 800 350 0.02",
        ])

    def test_environmental_instruments_require_frication_profile(self):
        noise = [35, 0, 0.8, 0.2, 1000, 3000, 1500, 0.02, 0.1, 8, 0.5, 0.3]
        with self.assertRaises(ValueError):
            self.score_events([noise], general=True)

    def test_profile_enables_frication_for_tta(self):
        tasks = ["tta", "svs", "tts", "instructtts", "text_to_music", "score_to_instrument"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "probes.json").write_text(json.dumps([
                {"id": task, "task": task} for task in tasks
            ]))
            for task in tasks:
                with self.subTest(task=task):
                    profile = render_native.csound_profile(root, "csound-general", task)
                    self.assertEqual(profile["frication"], task == "tta")
            tta = render_native.csound_profile(root, "csound-general", "tta")
            speech = render_native.csound_profile(root, "csound", "tta")
            self.assertFalse(speech["frication"])
            self.assertNotEqual(tta["orchestra_sha256"], speech["orchestra_sha256"])
