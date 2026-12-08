"""Fixed MusicGen adherence: MuQ 20, no vocal 5, instruments 15, style 10."""
import math
import hashlib
import json
from functools import cached_property

MEASUREMENT_V1 = 'music-adherence-muq20-fixed3-20261208-v1'
VERSION = 'music-adherence-muq20-fixed3-20261208-v2'
JUDGE_MODEL = 'cucl2/AnyAudio-Judge-30B'
JUDGE_REVISION = '7fd66d33d978dfc48105e16cab3893580b0899a6'
CHECKLIST_KEYS = ('no_vocal', 'instruments', 'style')
WEIGHTS = {'muq': 20, 'no_vocal': 5, 'instruments': 15, 'style': 10}


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('A finite measured number is required')
    return value


def build_checklist(instruments, style):
    """Targets must be extracted from instruct and frozen before judging audio."""
    if not isinstance(instruments, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in instruments):
        raise ValueError('Use a list of instrument targets, or [] for unrestricted instrumentation')
    if not isinstance(style, str) or not style.strip():
        raise ValueError('An explicit style target is required; do not invent it')
    return [
        dict(key='no_vocal', dimension='不含 vocal', points=WEIGHTS['no_vocal'],
             question='这段音乐是否完全不含可辨认的人声，包括歌唱、说话、吟唱和哼唱？'),
        dict(key='instruments', dimension='乐器种类是否匹配', points=WEIGHTS['instruments'],
             question=('这段音乐中能听到题面要求的全部乐器种类：' + '、'.join(instruments) + '吗？'
                       if instruments else '这段音乐中能听到乐器或电子音色的演奏吗？乐器种类不限。')),
        dict(key='style', dimension='乐曲风格是否匹配', points=WEIGHTS['style'],
             question='这段音乐的乐曲风格是否符合题面要求的“' + style + '”？'),
    ]


def adherence_score(muq_cosine, judge_probabilities):
    """Keep raw cosine; direct clipping is an uncalibrated, versioned mapping."""
    cosine = finite(muq_cosine)
    if not -1.00001 <= cosine <= 1.00001:
        raise ValueError('Expected a cosine in [-1, 1]')
    if set(judge_probabilities) != set(CHECKLIST_KEYS):
        raise ValueError('Exactly the three fixed judge items are required')
    components = {'muq': WEIGHTS['muq'] * max(0., min(1., cosine))}
    for key in CHECKLIST_KEYS:
        p = finite(judge_probabilities[key])
        if not 0 <= p <= 1:
            raise ValueError('Judge p_yes must be in [0,1]')
        components[key] = WEIGHTS[key] * p
    return dict(version=VERSION, components=components, muq_cosine=cosine,
                checklist=sum(components[k] for k in CHECKLIST_KEYS),
                adherence=sum(components.values()),
                binary={k: judge_probabilities[k] >= .5 for k in CHECKLIST_KEYS})


def quality_components(pq, ce):
    return {k: weight * max(0., min(1., (finite(value) - 1) / 9))
               for k, weight, value in (('pq', 30, pq), ('ce', 20, ce))}


class MusicScorer:
    """Read waveform-bound offline MuQ/judge measurements; never use stale CLAP."""
    def __init__(self, audio):
        self.audio = audio

    @cached_property
    def measurements(self):
        data = json.loads(self.audio.path('music_measurements').read_text())
        version = data['protocol']['version']
        if (version not in (MEASUREMENT_V1, VERSION) or data['judge_model'] != JUDGE_MODEL
                or data['judge_revision'] != JUDGE_REVISION):
            raise ValueError('Music measurements use a different protocol or judge')
        rows = {}
        for row in data['rows']:
            key = (row['id'], row['sha256'])
            if key in rows:
                raise ValueError('Duplicate waveform-bound music measurement')
            if (tuple(q['key'] for q in row['questions']) != CHECKLIST_KEYS
                    or any(q['points'] != (10 if version == MEASUREMENT_V1 else WEIGHTS[q['key']])
                           or not q['question'].strip() for q in row['questions'])):
                raise ValueError('Unexpected MusicGen checklist or measurement version')
            rows[key] = row
        return rows

    def score(self, case, wav):
        from evaluation.backends import ScorerUnavailable

        digest = hashlib.sha256(wav.read_bytes()).hexdigest()
        key = (case['id'], digest)
        if key not in self.measurements:
            raise ScorerUnavailable('Run the fixed-three MusicGen judge and MuQ on this exact WAV first')
        row = self.measurements[key]
        if row['description'] != case['input']['description']:
            raise ValueError('Music measurements were made for a different instruct')
        if 'rubric' in case:
            questions = [(q['key'], q['dimension'], q['question']) for q in case['rubric']['adherence'] if q['key'] in CHECKLIST_KEYS]
            if questions != [(q['key'], q['dimension'], q['question']) for q in row['questions']]:
                raise ScorerUnavailable('Measure this WAV with the checklist supplied in the manifest')
        beauty = ({k: row[k] for k in ('pq', 'ce')} if 'pq' in row and 'ce' in row
                  else self.audio.aesthetic(wav))
        a = adherence_score(row['muq_cosine'], row['probabilities'])
        components = {**quality_components(beauty['pq'], beauty['ce']), **a['components']}
        quality = components['pq'] + components['ce']
        return dict(**beauty, protocol=VERSION, muq_cosine=row['muq_cosine'],
                    quality_50=quality, adherence_50=a['adherence'], checklist_30=a['checklist'],
                    components=components, judge_model=JUDGE_MODEL, judge_revision=JUDGE_REVISION,
                    judge_items=[{**item, 'points': WEIGHTS[item['key']],
                                  'p_yes': row['probabilities'][item['key']], 'score': components[item['key']]}
                                 for item in row['questions']],
                    score=sum(components.values()))
