# LLMTTS Understanding 318

The benchmark contains 318 case records and 318 bundled audio clips. The benchmark
starts with the 300 cases selected for audio understanding on 2026-12-08 and adds
18 companion recordings to complete the spoken content QA pairs. It includes
250 human-selected cases, 50 seeded URMP samples, and 18 cases marked
`pair_completion`. Bundled WAVs are mono 16 kHz signed PCM16.

| Task | Case records | Bundled WAVs | Composition |
| --- | ---: | ---: | --- |
| Speech transcription | 50 | 50 | 28 English LibriSpeech and 22 Mandarin AISHELL-1 |
| Spoken content QA | 68 | 68 | 34 complete SLURP pairs |
| Sound event classification | 50 | 50 | FSD50K eval, 10 classes with 4–6 clips each |
| Sound event detection | 50 | 50 | DESED, 29 single-event, 13 overlapping, 3 repeated, and 5 negative clips |
| Acoustic scene QA | 50 | 50 | 43 Clotho-AQA and 7 original spoken questions |
| Music transcription | 50 | 50 | URMP, 25 solo and 25 two-part performances |
| **Total** | **318** | **318** | |

## Files

- [cases.jsonl](cases.jsonl) contains all 318 case IDs, original sources, references, and relative WAV paths. [index.csv](index.csv) provides a flat index.
- [bundled_cases.jsonl](bundled_cases.jsonl) contains the same 318 case records and serves as the input manifest for rendering and inference.
- [speech_qa_pairs.csv](speech_qa_pairs.csv) lists 34 pairs. Each row gives the A and B case IDs, WAV paths, and selection methods. Files are organized as `audio/speech_qa/<pair_id>/A_<case_id>.wav` and `audio/speech_qa/<pair_id>/B_<case_id>.wav`.
- [distribution.json](distribution.json) records complete audio coverage and lists the 56 bundled WAVs whose source redistribution terms remain pending confirmation.
- [dataset_info.json](dataset_info.json) records the full study inventory, selection counts, source license status, and manifest hashes.
- [LICENSES.md](LICENSES.md) documents source terms and attribution. Refer to the per-record license and credit in the manifest or index.
- [SHA256SUMS](SHA256SUMS) covers the distributed files. From this directory, run `sha256sum -c SHA256SUMS` to verify them.
- All 318 records include `csv_path`, `png_path`, and `spectrogram` metadata with dimensions, coordinates, and SHA-256. Paths are relative to this directory. The same metadata is indexed in [spectrograms.jsonl](spectrograms.jsonl). Assets are stored under `spectrograms/text/` and `spectrograms/png/` and can be loaded without the WAVs.

## Precomputed model inputs

The original CSV protocol is unchanged: 16 kHz mono audio, 1,024-sample periodic Hann window, 64-sample hop, centered STFT with zero padding, and a full-scale-sinusoid dB reference. Mean power pooling over eight frequency bins and ten frames produces 64 frequency rows at 125 Hz / 40 ms steps. The final band includes Nyquist; the final time block uses only remaining frames. Values are clipped to [-80, 0] dB, rounded to integers, and saved as headerless CSV.

PNG uses the unpooled STFT: 513 frequency rows, 15.625 Hz per row and 4 ms per column. It is an 8-bit grayscale image with black at -80 dB and white at 0 dB, low frequencies at the bottom, no labels and no contrast normalization. A 10-second clip is 2500 pixels wide and 513 high. PNG preserves more acoustic detail than CSV and serves as a high-resolution visual reference, not a matched-information control. Provider-side image resizing should be recorded separately.

## Evaluation

The 34 SLURP pairs use identical questions and choices for A and B with distinct correct answer letters. Individual spoken content QA accuracy uses 68 recordings. Paired accuracy uses 34 groups and counts a pair as correct when both answers match. Among the 18 added companion recordings, 17 were rejected in the original review and one had no recorded decision. The pair index preserves the earlier statuses.

Use `gt` for scoring. Reference event and note times are relative to the start of each WAV. For `question_mode=spoken_mcq`, the question and choices are in the audio, and the manifest transcript supports auditing and grading. The full set contains 25 direct prompt-pilot cases, 8 other cases from the same source groups, and 285 source-disjoint cases, recorded as `pilot_exposure`.

Build text or image requests directly from the released manifest. The request builder checks asset hashes and never reads `gt` or the original WAV. No audio-processing dependencies are needed for this step.

```bash
python understanding_csv/scripts/build_model_requests.py \
  --cases understanding_csv/dataset/bundled_cases.jsonl \
  --representation text --prompt-style transform --out /tmp/llmtts-requests.jsonl
```

Use `--representation image` for PNG. To reproduce or audit the release, install `understanding_csv/requirements.txt` and run `python understanding_csv/scripts/prepare_dataset_spectrograms.py` (or add `--verify-only` to check the existing files). See the [understanding guide](../README.md) for HF download and path resolution examples.
