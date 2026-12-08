import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from evaluation.backends import AudioScorers, ScorerUnavailable
from evaluation.generation.text_to_music import score
from evaluation.music_scoring import adherence_score, build_checklist, JUDGE_MODEL, JUDGE_REVISION, VERSION
from evaluation.metrics import component_means


class MusicScoringTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.wav = self.root / 'audio.wav'
        self.wav.write_bytes(b'waveform identity fixture; no models invoked')
        self.case = dict(id='music-test', input=dict(description='A piano lullaby'))
        self.row = dict(id=self.case['id'], sha256=hashlib.sha256(self.wav.read_bytes()).hexdigest(),
                        description=self.case['input']['description'],
                        questions=build_checklist(['钢琴'], '摇篮曲'), muq_cosine=.3,
                        probabilities=dict(no_vocal=.9, instruments=.75, style=.25))
        self.write_measurements()
        self.audio = AudioScorers(dict(music_measurements='measurements.json'), base=self.root)
        self.audio.aesthetic = Mock(return_value=dict(pq=10., ce=1., aesthetic=.5))
        self.audio.clap = Mock(side_effect=AssertionError('The new protocol must not call CLAP'))

    def write_measurements(self):
        (self.root / 'measurements.json').write_text(json.dumps(dict(protocol=dict(version=VERSION),
            judge_model=JUDGE_MODEL, judge_revision=JUDGE_REVISION, rows=[self.row])))

    def test_default_pipeline_uses_fixed_weights_and_measured_soft_scores(self):
        result = score(self.case, self.wav, SimpleNamespace(audio=self.audio))
        self.assertAlmostEqual(result['adherence_50'], 24.25)
        self.assertAlmostEqual(result['quality_50'], 30.)
        self.assertAlmostEqual(result['score'], 54.25)
        self.assertEqual([i['points'] for i in result['judge_items']], [5, 15, 10])
        self.audio.clap.assert_not_called()
        summary = component_means('text_to_music', [result])
        self.assertEqual(summary['components.instruments'], {'mean': 11.25, 'n': 1})
        self.assertEqual(summary['adherence_50'], {'mean': 24.25, 'n': 1})

    def test_v1_cache_reweights_raw_probabilities(self):
        path = self.root / 'measurements.json'
        data = json.loads(path.read_text())
        from evaluation.music_scoring import MEASUREMENT_V1
        data['protocol']['version'] = MEASUREMENT_V1
        for item in data['rows'][0]['questions']:
            item['points'] = 10
        path.write_text(json.dumps(data))
        result = score(self.case, self.wav, SimpleNamespace(audio=self.audio))
        self.assertEqual([v['score'] for v in result['judge_items']], [4.5, 11.25, 2.5])
        altered = [{**q, 'question': 'Different?'} for q in self.row['questions']]
        with self.assertRaisesRegex(ScorerUnavailable, 'checklist'):
            score({**self.case, 'rubric': {'adherence': altered}}, self.wav, SimpleNamespace(audio=self.audio))

    def test_changed_waveform_is_pending_instead_of_reusing_or_reweighting(self):
        self.wav.write_bytes(b'different audio')
        with self.assertRaises(ScorerUnavailable):
            score(self.case, self.wav, SimpleNamespace(audio=self.audio))
        self.audio.aesthetic.assert_not_called()

    def test_changed_instruct_cannot_reuse_measurements(self):
        self.case['input']['description'] = 'A violin march'
        with self.assertRaisesRegex(ValueError, 'different instruct'):
            score(self.case, self.wav, SimpleNamespace(audio=self.audio))

    def test_missing_or_invalid_judgments_are_not_rescaled(self):
        for probabilities in [dict(no_vocal=1, style=1), dict(no_vocal=1, instruments=float('nan'), style=1)]:
            with self.assertRaises(ValueError):
                adherence_score(.3, probabilities)


if __name__ == '__main__':
    unittest.main()
