# LLMTTS Understanding 318

The benchmark contains 318 case records and 312 bundled audio clips. The benchmark
starts with the 300 cases selected for audio understanding on 2026-12-08 and adds
18 companion recordings to complete the spoken content QA pairs. It includes
250 human-selected cases, 50 seeded URMP samples, and 18 cases marked
`pair_completion`. Bundled WAVs are mono 16 kHz signed PCM16.

| Task | Case records | Bundled WAVs | Composition |
| --- | ---: | ---: | --- |
| Speech transcription | 50 | 50 | 28 English LibriSpeech and 22 Mandarin AISHELL-1 |
| Spoken content QA | 68 | 68 | 34 complete SLURP pairs |
| Sound event classification | 50 | 50 | FSD50K eval, 10 classes with 4–6 clips each |
| Sound event detection | 50 | 44 | DESED, with six WAVs omitted |
| Acoustic scene QA | 50 | 50 | 43 Clotho-AQA and 7 original spoken questions |
| Music transcription | 50 | 50 | URMP, 25 solo and 25 two-part performances |
| **Total** | **318** | **312** | |

## Files

- [cases.jsonl](cases.jsonl) contains all 318 case IDs, original sources, references, and intended relative WAV paths. [index.csv](index.csv) provides a flat index.
- [bundled_cases.jsonl](bundled_cases.jsonl) contains the 312 cases with WAVs in this directory. Use it as the input manifest for rendering and inference with the bundled audio.
- [speech_qa_pairs.csv](speech_qa_pairs.csv) lists 34 pairs. Each row gives the A and B case IDs, WAV paths, and selection methods. Files are organized as `audio/speech_qa/<pair_id>/A_<case_id>.wav` and `audio/speech_qa/<pair_id>/B_<case_id>.wav`.
- [distribution.json](distribution.json) records audio coverage, identifies the six omitted DESED WAVs, and lists the 50 bundled URMP WAVs whose source redistribution terms remain pending confirmation.
- [dataset_info.json](dataset_info.json) records the full study inventory, selection counts, source license status, and manifest hashes.
- [LICENSES.md](LICENSES.md) documents source terms and attribution. Refer to the per-record license and credit in the manifest or index.
- [SHA256SUMS](SHA256SUMS) covers the distributed files. From this directory, run `sha256sum -c SHA256SUMS` to verify them.

## Evaluation

The 34 SLURP pairs use identical questions and choices for A and B with distinct correct answer letters. Individual spoken content QA accuracy uses 68 recordings. Paired accuracy uses 34 groups and counts a pair as correct when both answers match. Among the 18 added companion recordings, 17 were rejected in the original review and one had no recorded decision. The pair index preserves the earlier statuses.

Use `gt` for scoring. Reference event and note times are relative to the start of each WAV. For `question_mode=spoken_mcq`, the question and choices are in the audio, and the manifest transcript supports auditing and grading. The full set contains 25 direct prompt-pilot cases, 8 other cases from the same source groups, and 285 source-disjoint cases, recorded as `pilot_exposure`.

Install the dependencies, then render the 312 bundled WAVs and build text prompts from the repository root.

```bash
python -m pip install -r understanding_csv/requirements.txt
python understanding_csv/scripts/render_pilot_spectrograms.py \
  --cases understanding_csv/dataset/bundled_cases.jsonl \
  --audio-root understanding_csv/dataset --out /tmp/llmtts-artifacts
python understanding_csv/scripts/build_model_requests.py \
  --cases understanding_csv/dataset/bundled_cases.jsonl \
  --artifacts /tmp/llmtts-artifacts/artifacts.jsonl \
  --representation text --prompt-style transform --out /tmp/llmtts-requests.jsonl
```

To render all 318 cases, supply the omitted WAVs at the paths in `cases.jsonl`
and verify their SHA-256 digests against the manifest.
