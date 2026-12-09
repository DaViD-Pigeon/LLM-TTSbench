# ASR scoring protocol

Protocol: `asr-corpus-wer-cer-v2`. Shared speech text rules: `speech-text-v1`.

The 50-case ASR set contains 28 English and 22 Mandarin recordings. Score English
with WER and Mandarin with CER. Chinese WER is not computed.

## Code organization

```text
evaluation/
  text_errors.py         # Shared speech normalization, units and S/D/I counts
  asr/
    __init__.py          # Protocol ID
    scoring.py           # score(case, answer, ctx=None), aggregate(rows)
    overall_score.py     # Corpus WER/CER -> task score
    __main__.py          # python -m evaluation.asr
  tts/
    asr.py               # WAV -> transcript (Whisper / Paraformer)
    scoring.py           # Uses the same text_errors.py
    overall_score.py     # Existing accuracy and audio-quality weights
    __main__.py          # python -m evaluation.tts
  instruct_tts/
    scoring.py           # Uses the same text_errors.py
  understanding/asr.py   # Compatibility imports for old callers
```

`understanding_csv/scripts/score_prompt_pilot.py` retains response parsing and
experiment grouping, and delegates ASR measurements and aggregation to
`evaluation.asr.scoring`. The shared text scorer does not import audio models,
PyTorch, or Transformers. Understanding ASR compares the model's returned text
directly with the reference; it does not transcribe the input WAV again.

## Shared normalization and counting

Both references and hypotheses follow the existing Basic TTS rules:

1. Apply Unicode NFKC, replace the curly apostrophe `’` with ASCII `'`, and lowercase.
2. For Mandarin, convert to simplified Chinese using `zhconv==1.4.3` (`zh-cn`).
3. Delete ASCII punctuation and Unicode punctuation characters. Preserve `'` in
   English. Punctuation is deleted, not replaced with spaces.
4. Split English on whitespace. For Mandarin, remove whitespace and count characters.
5. Use unit-cost Levenshtein alignment. Count substitutions (S), deletions (D),
   insertions (I) and reference units (N). Equal-cost mismatches prefer substitution,
   then deletion, then insertion.

There is no number expansion, contraction expansion, or special treatment of the
word `unknown`. For example, `We're` differs from `were`, `ten` differs from `10`,
and `twenty-one` becomes `twentyone`. These examples preserve Basic TTS behavior
and make it explicit for understanding ASR.

An empty hypothesis incurs N deletions. An empty normalized reference is a dataset
error. Raw WER/CER may exceed 1 and are retained without clipping.

## Aggregation

Within each language, add S, D, I and N **before** division:

```text
English WER = (sum(S_en) + sum(D_en) + sum(I_en)) / sum(N_en)
Mandarin CER = (sum(S_zh) + sum(D_zh) + sum(I_zh)) / sum(N_zh)
ASR score = 50 * (max(0, 1 - English WER) + max(0, 1 - Mandarin CER))
```

Do not average per-utterance error rates or merge English words and Chinese
characters into one denominator. A missing language gives `score: null`.

TTS and InstructTTS share the same text metric; their task scores retain their
existing per-utterance accuracy/quality weights and language aggregation. Their
diagnostic corpus WER/CER uses accumulated edit counts, like ASR.

## Manifests and reports

The runtime loader accepts:

- Runtime rows: `id`, `task: "asr"`, `input: {language, audio}`,
  `reference: {text}`.
- Released HF `asr/manifest.jsonl`: `id`, `split`, `stratum`, `language`,
  `gt_audio`, `duration_s`, `gt: {text}`. Audio names remain
  `asr/gt_wavs/public#en#001.wav` etc. The loader maps `gt.text` to
  `reference.text`, never to model input.
- Original `understanding_csv/dataset/cases.jsonl`, selecting the ASR task.

Relative runtime audio paths are resolved from the manifest directory by default.
The loader makes released audio paths relative to that directory. No release
manifest or WAV needs to be renamed or rewritten.

Each scored case reports `protocol`, `text_protocol`, `language`, `metric`,
`substitutions`, `deletions`, `insertions`, `reference_units`, `error_rate`,
`wer` **or** `cer`, and a diagnostic per-case `score`. Compatibility aliases
`edits` and `units` are retained. `aggregate()` returns corpus counts in
`by_language`, raw rates in `error_rates`, and the final task `score`.

The main run reader lists missing responses/resources in `pending` and withholds
the task score until the selected manifest is complete. Invalid recorded outputs
are scored as empty transcripts. The pilot adapter retains its existing policy:
recorded failed/invalid responses are empty transcripts; unrecorded cases are
listed and excluded from observed corpus counts. If any ASR case in the supplied
manifest is unrecorded, the pilot's ASR task `score` is also `null`.

## Commands

Main archive reader (plain transcript in each `output.txt`, with the usual
`response.json` receipt):

```bash
python -m pip install -e '.[asr]'
python -m evaluation.asr /path/to/Code2Audio_TestSet/asr/manifest.jsonl \
  --run-dir runs/asr-text --out reports/asr-text.json
```

This is equivalent to `python -m evaluation ... --task asr`. A historical runtime
archive is organized as `<run-dir>/asr/<id>/`, as before.

Existing pilot archive reader (`answer_text` contains the JSON object
`{"text": "..."}`; grouping keys are `model`, `representation`, `prompt_style`):

```bash
cd understanding_csv
python -m pip install -r requirements.txt
python scripts/score_prompt_pilot.py \
  --cases dataset/cases.jsonl --results runs/results.jsonl --out runs/scores
```

The pilot also accepts the released ASR manifest when response `case_id` values
match its `id` values. It writes `case_scores.jsonl` and `summary.json`; summaries
are versioned `pilot_v2`, with the ASR text protocol recorded in `scoring_policy`.
Parsing remains specific to each archive format; normalized transcript scoring
and corpus aggregation are identical.

## Migration

Basic TTS's current WER/CER values retain their semantics. The old understanding
runtime used Whisper English normalization; the old pilot stripped apostrophes
and split punctuation differently. Re-score their saved responses to compare
them under the new protocol. The compatibility helper `evaluation.metrics.edit_counts`
now uses the shared rules, including for historical generation entry points.
Previously saved reports are not overwritten automatically. The other five
understanding task scorers and their normalization remain unchanged.
