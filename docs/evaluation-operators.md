# 生成任务与 ASR 的评测算子

| 任务 | 测量 | Python 入口 |
| --- | --- | --- |
| 基础 TTS | 英文 WER、中文 CER、DNSMOS-BAK、NISQA-MOS、UTMOSv2 | `evaluation.text_errors`、`evaluation.tts.asr`、`evaluation.tts.quality` |
| 理解 ASR | 英文语料级 WER、中文语料级 CER；两种语言等权 | `evaluation.text_errors`、`evaluation.asr.scoring`、`evaluation.asr.overall_score` |
| InstructTTS | 复用语音识别和音质算子，增加 APS 声学测量、单条听审、DeEAR 表现力 | `evaluation.instruct_tts.controls`、`evaluation.instruct_tts.review.listen`、`evaluation.instruct_tts.deear` |
| 歌声合成 | 歌词 CER、ROSVOT 音高、Essentia 声线、SingMOS、AudioBox CE | `evaluation.singing`、`evaluation.rosvot`、`AudioScorers.svs_voice_gender`、`singmos`、`aesthetic` |
| 给谱器乐 | YourMT3+ 转录、严格音符 F1、音高与起音 F1、目标乐器覆盖率、AudioBox PQ/CE | `evaluation.yourmt3_worker`、`AudioScorers.instruments`、`evaluation.instrument_scoring.adherence_evidence`、`AudioScorers.aesthetic` |
| MusicGen | MuQ-MuLan 音文余弦、AnyAudio-Judge 逐项 yes 概率、AudioBox PQ/CE | `AudioScorers.muq.cosine`、`audio_judge.probabilities`、`aesthetic` |
| 环境声 TTA | PAM、LAION-CLAP 音文余弦、AnyAudio-Judge 逐项 yes 概率、AudioBox PQ | `AudioScorers.pam.score`、`clap`、`audio_judge.probabilities`、`aesthetic` |

各任务的整批计分入口和版本见[交接指南](experiment-guide.md#各任务评分入口)。其中环境声与给谱器乐的历史表使用专门的汇总公式。[TTA 复算](tta-scoring.md) · [给谱器乐复算](instrument-scoring.md)

## 单独测量一段音频

ASR 与 TTS 共用文本归一化及编辑计数，ASR 不计算中文 WER。任务包和命令分别为 `evaluation/asr/`、`python -m evaluation.asr`，与 TTS 对齐。旧理解入口保留为转调层。[ASR 协议与文件组织](asr-scoring.md)

```python
from evaluation.backends import AudioScorers

audio = AudioScorers({"muq_checkpoint": "MuQ-MuLan-large"}, base="weights")
cosine = audio.muq.cosine("candidate.wav", "A quiet piano lullaby")
```

在 Judge 环境中运行逐项判断。

```python
from evaluation.backends import AudioScorers

audio = AudioScorers({"tta_judge_checkpoint": "AnyAudio-Judge-30B", "judge_dtype": "float32"}, base="weights")
probabilities = audio.audio_judge.probabilities("candidate.wav", [
    {"dimension": "乐器", "question": "能听到钢琴吗？"},
    {"dimension": "风格", "question": "有摇篮曲风格吗？"},
])
```

- MuQ 环境安装 `pip install -e ".[muq]"`。把联合权重目录 `MuQ-MuLan-large`、音频塔配置目录 `MuQ-large-msd-iter` 和文本塔配置及 tokenizer 目录 `xlm-roberta-base` 并排放置。运行时校验联合权重的 SHA-256，使用 24 kHz 单声道音频，每条描述单独编码。可用 `muq_device` 指定设备。[MuQ-MuLan 权重](https://huggingface.co/OpenMuQ/MuQ-MuLan-large)
- Judge 环境安装 `pip install -e ".[audio-judge]"`，再将官方源码加入 `PYTHONPATH`，准备本地 SFT 权重。MusicGen 跑批使用 FP32，TTA 使用 BF16。通过 `judge_dtype` 和 `judge_device_map` 指定精度与设备分布，问题按输入顺序返回。[AnyAudio-Judge 源码](https://github.com/CuCl-2/AnyAudio-Judge) · [跑批权重版本](https://huggingface.co/cucl2/AnyAudio-Judge-30B/tree/7fd66d33d978dfc48105e16cab3893580b0899a6)
- PAM 环境安装 `pip install -e ".[evaluation,pam]"`，还需要官方 `PAM` 包及其依赖、CLAP 2023 权重和 GPT-2 tokenizer。把源码根目录加入 `PYTHONPATH`，把权重路径配置为 `pam_checkpoint`。LAION-CLAP 的配置项为 `clap`，AudioBox 使用 `aesthetics_checkpoint`。[PAM 源码](https://github.com/soham97/PAM)
- 给谱器乐在 YourMT3+ 的独立 Python 环境中运行 `python -I evaluation/yourmt3_worker.py --help`。所需输入为含 `id`、`audio` 和 `audio_sha256` 的 JSON 数组、包含 `model_helper.py` 和 `amt/src` 的源码目录，以及含 `logs/2024/<experiment>/checkpoints/last.ckpt` 的模型目录。将输出目录传给 `instrument_predictions`，`instrument_backend` 取 worker 中的 `MODEL`。同一份转录可计算三项谱面测量。
- InstructTTS 的 `listen(case, wav, api_key=...)` 使用 FFmpeg 转换音频并显式调用远端听审服务，返回带音频与规则哈希的 APS 记录。它接受评分侧的 `input`、`reference.control` 和 `id`。可将记录保存为 JSONL 并通过 `instruct_tts_reviews` 复用。

MusicGen 满分 100 分，音质 PQ/CE 各占 30/20 分，MuQ 占 20 分，无人声、乐器种类、风格三项各占 5/15/10 分。[计分与离线测量格式](music-scoring.md)
