# Source credits and terms

The recordings, original annotations and new task annotations come from multiple sources. The copy in this directory uses mono 16 kHz PCM16 audio. Source clip times and recording identifiers are recorded in `cases.jsonl`. `source_attribution` and `index.csv` contain recording-level credits when supplied by the source. The license entry in each row describes the audio.

| Source | Terms and attribution records |
| --- | --- |
| LibriSpeech test-clean | OpenSLR lists CC BY 4.0. Credit LibriSpeech contributors and the underlying LibriVox project. [Release](https://www.openslr.org/12/) |
| AISHELL-1 test | The exact OpenSLR release is listed under Apache-2.0. Credit Beijing Shell Shell Technology Co., Ltd. The Apache-2.0 text is in [licenses/AISHELL-1-Apache-2.0.txt](licenses/AISHELL-1-Apache-2.0.txt). The provider's general application page also describes research use. [Release](https://www.openslr.org/33/) · [Provider](https://opendata.aishelltech.com/) |
| SLURP-real | The source lists CC BY-NC 4.0 for the recordings and CC BY 4.0 for text. Credit the SLURP contributors. [Source terms](https://github.com/pswietojanski/slurp/blob/master/README.md) |
| FSD50K eval | Per-clip titles, Freesound uploaders and license links are taken from the official `FSD50K.metadata.zip`, member `eval_clips_info_FSD50K.json`. [Release](https://zenodo.org/records/4060432) |
| DESED public eval | Per-clip uploader and license labels come from `license_public_eval.tsv` inside the official archive. Missing or blank terms are marked `unverified` in the manifest. [Archive](https://zenodo.org/records/4560759) · [DCASE data listing](https://dcase-repo.github.io/dcase_datalist/datasets/sounds/desed2019_eval_real.html) |
| Clotho-AQA | The release lists MIT for the original questions and answers. Its audio has individual Freesound terms. The official `clotho_aqa_metadata.csv` supplies the uploader, source URL and license for each case. The MIT text is included in `licenses/Clotho-AQA-MIT.txt`. [Release](https://zenodo.org/records/6473207) |
| URMP | The 50 bundled recordings and their note annotations derive from the University of Rochester Multi-Modal Music Performance dataset by Bochen Li and colleagues, via `urmp_yourmt3_16k.tar.gz`. The YourMT3 record's attached license and narrative describe MusicNet variants. The URMP audio license records remain `unverified` pending confirmation of source redistribution terms. [URMP](https://labsites.rochester.edu/air/projects/URMP.html) · [Archive](https://zenodo.org/records/10009959) |
| Original spoken QA | English scripts and synthetic recordings were created for the benchmark. Project distribution terms are tracked separately. The manifest records the local Kokoro model and voice asset hashes. [Kokoro model](https://huggingface.co/hexgrad/Kokoro-82M) |

The bundle includes audio under noncommercial terms. The five FSD50K files marked
CC Sampling+ 1.0 are also subject to its terms for noncommercial distribution of
whole copies. Preserve the original credit, license link, and modification
notice with each distributed recording. [Sampling+ 1.0 terms](https://creativecommons.org/licenses/sampling+/1.0/)

[distribution.json](distribution.json) identifies the six DESED and 50 URMP WAVs
bundled with source redistribution terms pending confirmation. Their manifest
records retain the `unverified` status and original source attribution.
