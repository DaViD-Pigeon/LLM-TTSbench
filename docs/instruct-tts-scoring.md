# InstructTTS 单次出音评测

每题从已有模型输出归档读取一段音频。生成时仍使用原文本和完整指令，评测时按题单固定的一个 APS 主评维度计分。

| 分项 | 分值 | 计分 |
| --- | ---: | --- |
| 字词准确度 | 30 | 英文 Whisper large-v3 WER，中文 Paraformer-zh CER。按 `30 × clip(1 − 错误率, 0, 1)`。 |
| APS 遵循 | 20 | 完全符合 20，部分符合 10，完全不符合 0。 |
| DNSMOS-BAK | 10 | `权重 × clip(候选 / 5, 0, 1)`，量程为 [0, 5]。 |
| NISQA-MOS | 10 | 同上。 |
| UTMOSv2 | 15 | 同上。 |
| DeEAR | 15 | `15 × clip(score_expressive, 0, 1)`。同时保留综合原分与三个模型子项。 |

各语言内五个属性等权，中英等权。报告保留各题分项、ASR 原文、编辑数和 APS 判据。明确无效的模型输出计 0。缺失音频、判别依赖或听审结果保留待测，待测时任务分为空。

## 写一条规则

规则放在题单的 `reference.control` 中，或用一个按 case ID 索引的 JSON 文件通过 `instruct_tts_controls` 提供。规则不会进入生成提示词，已有模型输出可直接重评。每条规则提供 `attribute`、`metric` 和可供听审复核的 `criterion`。自动测量填 `full` 和 `partial` 两个闭区间，前者完全包含于后者。区间内优先判 20，外圈判 10，两个区间之外判 0。可用 `null` 表示无界。

| 属性 | 可用测量 | 额外字段 |
| --- | --- | --- |
| 嗓音呈现 | `voice_posterior` | `target` 为 `male` 或 `female`，区间使用目标类别概率。 |
| 语速 | `syllables_per_s` 或 `rate_ratio` | `syllables` 是按语段排序的音节数；比值为第 2 段除以第 1 段。 |
| 音量 | `lufs` 或 `gain_db` | 整句 LUFS，或有效帧 RMS 的第 2 段减第 1 段，保留原增益。 |
| 音高 | `f0_hz` 或 `pitch_delta_st` | SwiftF0 有声帧 F0 中位数，或两段中位数的半音差。 |
| 混响 | `review` | `target` 为 `dry` 或 `wet`，听审单段音频。 |

段间测量用 `segments` 明确两处按顺序出现的文本锚点。评分器使用 Whisper 盲转写的词级时间戳定位。锚点缺失、重复、对齐重叠或有效证据不足的题进入听审。全句绝对阈值应先在独立开发集上标定。示例中的阈值展示规则格式。

```json
{
  "pitch-example": {
    "attribute": "pitch",
    "metric": "pitch_delta_st",
    "criterion": "第二段的音区比第一段低。",
    "segments": ["That's crazy", "You mean socialize"],
    "full": [null, -2],
    "partial": [null, -0.5]
  },
  "wet-example": {
    "attribute": "reverb",
    "metric": "review",
    "target": "wet",
    "criterion": "清楚可闻的短空间尾声为完全符合，轻微但可辨的尾声为部分符合，听不到空间尾声为完全不符合。"
  }
}
```

报告的 `review_queue` 每行包含 `id`、`candidate_sha256` 和 `control_sha256`。听审后将这三个字段连同 `tier` 和 `reason` 写入 JSONL，通过 `instruct_tts_reviews` 读入。有效档位是 `full`、`partial` 和 `none`。三项标识都匹配才采用听审结果。干声题以没有明显空间尾声为完全符合，略超出轻微房间反射为部分符合，明显空间尾声为完全不符合。听审混响时只评价该属性。

## 补实验用的评分器版本

ASR、DNSMOS、NISQA、UTMOSv2 沿用[基础 TTS 的固定配置](basic-tts-scoring.md#补实验用的评分器版本)。APS 的音高测量使用 `swift-f0==0.3.0`，ECAPA 权重修订为 `db1222153bd60337e900be22add7af180452adc0`。DeEAR 的源码和权重修订见下方运行配置。需要单条听审时，仓库适配器使用 Ark 模型 `doubao-seed-2-1-lite-260915`；检查任务报告中的 `review_queue`，复用结果前核对其 WAV 和规则哈希。[听审实现](../evaluation/instruct_tts/review.py)

## 运行

安装基础 TTS v2 的依赖和权重，再安装 `.[instruct-tts]`。ECAPA 使用 [JaesungHuh 官方实现](https://github.com/JaesungHuh/voice-gender-classifier/blob/main/model.py) 的 `model.py` 与 [Hugging Face checkpoint](https://huggingface.co/JaesungHuh/voice-gender-classifier/tree/db1222153bd60337e900be22add7af180452adc0) 的 `model.safetensors`，两份文件放在同一目录。评分器验证文件哈希。

DeEAR 使用 [官方推理脚本](https://github.com/FreedomIntelligence/ExpressiveSpeech/tree/347959570a61fd67058b64c79a84b4d348497bc0) 和 [DeEAR Base](https://huggingface.co/FreedomIntelligence/DeEAR_Base/tree/8a381030001e5778e17f4d8da04c70010bdac377)。模型目录沿用作者结构，包含 `DeEAR_Base/` 和 `XGBoost/xgboost_model.json`。脚本与主权重有固定哈希，逐条无 padding 批次推理。可以为 DeEAR 指定独立 Python。

```json
{
  "tts_whisper": "/weights/whisper-large-v3",
  "tts_paraformer": "/weights/paraformer-zh",
  "tts_dnsmos_dir": "/weights/dnsmos",
  "tts_nisqa_dir": "/weights/nisqa",
  "tts_utmos_checkpoint": "/weights/utmos/fold0_s42_best_model.pth",
  "instruct_ecapa": "/weights/ecapa",
  "instruct_deear_inference": "/path/to/ExpressiveSpeech/inference.py",
  "instruct_deear_model": "/weights/deear",
  "instruct_deear_python": "/path/to/deear-env/bin/python",
  "instruct_tts_controls": "controls.json",
  "instruct_tts_reviews": "reviews.jsonl"
}
```

协议版本为 `instruct-tts-fixed-30-20-10-10-15-15-v3`。评分读取候选音频、目标文本和 APS 判据。首次跑分可以省略未生成的听审文件。

```bash
python -m evaluation.instruct_tts /path/to/manifest.jsonl \
  --run-dir /path/to/archived-output --config /path/to/scorers.json \
  --out /path/to/instruct-tts-report.json
```

也可以在通用评分入口加 `--task instruct_tts --instruct-tts-protocol v1`。旧版双输出入口保留原权重，OVRL 和 SQUIM-PESQ 也按固定量程计分。
