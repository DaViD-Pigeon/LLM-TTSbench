"""30 word accuracy + 20 APS + 35 quality + 15 expressiveness."""

from functools import cached_property
import json

import soundfile as sf

from evaluation.backends import ScorerUnavailable
from evaluation.instruct_tts import PROTOCOL
from evaluation.instruct_tts import deear
from evaluation.instruct_tts.controls import APSScorer, ATTRIBUTES, TIERS, attribute
from evaluation.metrics import LANGUAGES, finite, language, macro, mean, scale, unit
from evaluation.runner import checked_audio
from evaluation.tts import PROTOCOL_V2
from evaluation.tts.asr import text_error_rate
from evaluation.tts.scoring import TTSScorer
from utils.manifest import input_signature

QUALITY_WEIGHTS = {"dnsmos_bak": 10, "nisqa_mos": 10, "utmosv2": 15}
COMPONENTS = (
    "accuracy_score",
    "adherence_score",
    "dnsmos_bak_score",
    "nisqa_mos_score",
    "utmosv2_score",
    "deear_score",
)


def points(error_rate, tier, measured, gt, expressive):
    if finite(error_rate) < 0:
        raise ValueError("WER/CER cannot be negative")
    scores = {
        "accuracy_score": 30 * unit(1 - error_rate),
        "adherence_score": TIERS[tier] if tier is not None else None,
        **{
            f"{key}_score": weight * scale(measured[key], 1, gt[key])
            for key, weight in QUALITY_WEIGHTS.items()
        },
        "deear_score": 15 * unit(expressive),
    }
    scores["overall_score"] = sum(scores.values()) if tier is not None else None
    return scores


def silence(wav):
    with sf.SoundFile(wav) as stream:
        return not any(
            block.any() for block in stream.blocks(blocksize=65536, dtype="float32")
        )


class InstructTTSScorer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.audio = ctx.audio
        self.speech = TTSScorer(
            self.audio,
            protocol=PROTOCOL_V2,
            task="instruct_tts",
            baseline_key="instruct_tts_gt_baseline",
        )
        self.controls = APSScorer(self.audio, self.speech.asr)

    @cached_property
    def deear_scores(self):
        paths = []
        for case in self.ctx.rows:
            if case["task"] != "instruct_tts":
                continue
            folder = self.ctx.run / "instruct_tts" / case["id"]
            try:
                meta = json.loads((folder / "response.json").read_text())
                if meta["status"] != "ok":
                    continue
                if meta["input_sha256"] != input_signature(case):
                    raise ValueError(
                        f"Manifest input differs from the DeEAR request: {folder}"
                    )
                paths.append(checked_audio(folder).resolve())
            except FileNotFoundError:
                continue
        return deear.predict(self.audio, paths) if paths else {}

    def score(self, case, wav):
        fields = case["input"]
        lang = language(fields["language"])
        control = self.controls.rule_for(case)
        grouping = {
            "protocol": PROTOCOL,
            "language": lang,
            "split": case.get("split"),
            "attribute": attribute(control["attribute"]),
            "control_target": control.get("target"),
        }
        if wav is None or silence(wav):
            return {
                **grouping,
                **dict.fromkeys(COMPONENTS, 0.0),
                "score": 0.0,
                "overall_score": 0.0,
                "status": "invalid_output",
            }

        candidate_sha = deear.sha256(wav)
        judged = self.controls.score(case, wav, lang, candidate_sha)
        # Keep the listening queue visible independently of ASR/quality models.
        decision = judged["tier"]
        result = {
            **grouping,
            "control": judged,
            "control_tier": decision,
            "adherence_score": TIERS[decision] if decision is not None else None,
        }
        if decision is None:
            result["review_required"] = True
        try:
            expressive = self.deear_scores.get(wav.resolve())
            if expressive is None:
                raise ScorerUnavailable(f"No DeEAR prediction for {case['id']}")
            gt, provenance = self.speech.gt_quality(case, self.ctx.base)
            hypothesis = self.speech.asr.transcript(wav, lang)
            edits = text_error_rate(fields["text"], hypothesis, lang)
            error_rate = edits["cer" if lang == "zh" else "wer"]
            measured = self.speech.measure(wav)
        except (ScorerUnavailable, FileNotFoundError, ImportError) as exc:
            if decision is not None:
                raise
            return {
                **result,
                "scorer_error": str(exc),
                "score": None,
                "overall_score": None,
            }
        weighted = points(
            error_rate, decision, measured, gt, expressive["score_expressive"]
        )
        return {
            **result,
            **edits,
            **measured,
            **expressive,
            **weighted,
            **provenance,
            **{f"gt_{key}": gt[key] for key in QUALITY_WEIGHTS},
            "transcript": hypothesis,
            "error_rate": error_rate,
            "score": weighted["overall_score"],
        }


def score(case, wav, ctx):
    if not hasattr(ctx, "_instruct_tts"):
        ctx._instruct_tts = InstructTTSScorer(ctx)
    return ctx._instruct_tts.score(case, wav)


def aggregate(rows):
    scoreable = [row for row in rows if row["score"] is not None]
    groups = {
        lang: macro(
            [row for row in scoreable if row["language"] == lang],
            "attribute",
            ATTRIBUTES,
        )
        for lang in LANGUAGES
    }
    overall = [group["score"] for group in groups.values()]
    axis = {}
    for attr in ATTRIBUTES:
        selected = [row for row in rows if row["attribute"] == attr]
        counts = {
            tier: sum(row.get("control_tier") == tier for row in selected)
            for tier in TIERS
        }
        axis[attr] = {
            "n": len(selected),
            **counts,
            "invalid_output": sum(
                row["status"] == "invalid_output" for row in selected
            ),
            "review_required": sum(
                row.get("review_required", False) for row in selected
            ),
        }
    queue = [
        {"id": row["id"], **row["control"]}
        for row in rows
        if row.get("review_required")
    ]
    rooms = {}
    for target in ("dry", "wet"):
        selected = [
            row
            for row in rows
            if row["attribute"] == "reverb" and row.get("control_target") == target
        ]
        rooms[target] = {
            "n": len(selected),
            **{
                tier: sum(row.get("control_tier") == tier for row in selected)
                for tier in TIERS
            },
            "invalid_output": sum(
                row["status"] == "invalid_output" for row in selected
            ),
            "review_required": sum(
                row.get("review_required", False) for row in selected
            ),
        }
    return {
        "protocol": PROTOCOL,
        "score": mean(overall)
        if None not in overall and len(scoreable) == len(rows)
        else None,
        "languages": groups,
        "controls": axis,
        "reverb_targets": rooms,
        "review_queue": queue,
    }
