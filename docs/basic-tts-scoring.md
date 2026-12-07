# 基础 TTS 评分与渲染

## 新版 Overall

协议 `tts-gt-50-15-15-20-v2` 使用冻结的 50 条样本，中英文各 25 条。令 `E` 为英文 WER 或中文 CER。对每项音质指标 `m`，令 `q_m = clip((m−1)/(m_GT−1), 0, 1)`，其中 `m_GT` 由同一条原始参考音频直接测得。

$$
\mathrm{Overall}=50\max(0,1-E)+15q_{\mathrm{BAK}}+15q_{\mathrm{NISQA}}+20q_{\mathrm{UTMOSv2}}.
$$

逐句计分后分别计算中英文的均值，再中英等权聚合。归档中标为 `invalid_output` 的截断或渲染失败计 0 分，原始指标均值以成功测得该指标的样本为分母。未完成或缺少评分产物的题目保留为待处理。采用下文音质试跑时的模型版本和推理配置。补跑使用原请求的模型和提示词，只调整旧批次因 token 上限截断的请求到 High 和 `max_completion_tokens=65536`。

安装 `.[evaluation,tts]`、与 PyTorch 版本匹配的 torchvision，以及官方 UTMOSv2。复现该批次时使用 `cc2700db57bb83ee13dc31ebe1b868c254e15d09` 版本的 UTMOSv2 代码和对应的 `fusion_stage3` 第 0 折权重。将以下配置保存为 `tts-scorers.json`，路径可以相对于配置文件。`tts_asr_device` 和 `tts_quality_device` 都默认使用 CPU。[UTMOSv2 源码](https://github.com/sarulab-speech/UTMOSv2/tree/cc2700db57bb83ee13dc31ebe1b868c254e15d09)

```json
{
  "tts_whisper": "/path/to/whisper-large-v3",
  "tts_paraformer": "/path/to/paraformer-zh",
  "tts_dnsmos_dir": "/path/to/dnsmos",
  "tts_nisqa_dir": "/path/to/directory-containing-nisqa-tar",
  "tts_utmos_checkpoint": "/path/to/fold0_s42_best_model.pth"
}
```

```bash
python -m evaluation.tts cases.jsonl --run-dir runs/tts --config tts-scorers.json \
  --tts-protocol v2 --out runs/tts/scores.json
```

`cases.jsonl` 使用评测题单格式，每条包含 `id`、`task`、`input.language`、`input.text` 和 `reference.audio`。音频路径相对题单所在目录。可用 `--tts-gt-baseline` 复用按 `id` 归档的原始 GT 分数，每行含 `task: "tts"`、`gt_sha256` 和 `raw` 中的三项指标。`basic_tts/manifest.jsonl` 采用数据发布格式，提供原文、GT 路径和三项原始分。[Hugging Face 基础 TTS 数据集](https://huggingface.co/datasets/hwprojectteam/Code2Audio_TestSet/tree/main/basic_tts)

## 历史 50/30/20 计分

`tts-gt-50-30-20-v1` 使用 2026-12-06 冻结包中 `task=tts` 的 50 条记录。英文用 Whisper large-v3 的 WER，中文用 Paraformer-zh 的 CER。先去标点和空白差异，中文转简体后逐字符计数，英文保留词内撇号并按词计数。逐条报告识别结果、原始错误率、两项候选和 GT 质量分，以及各项得分。[Seed-TTS-Eval ASR](https://github.com/BytedanceSpeech/seed-tts-eval/blob/main/run_wer.py)

逐句总分由三项相加。字词准确分是 `50 × max(0, 1−WER/CER)`。DNSMOS-OVRL 和 SQUIM-PESQ 分别是 `30 × clip((候选−1)/(GT−1), 0, 1)` 和 `20 × clip((候选−1)/(GT−1), 0, 1)`。2026-12-07 已发布横评从原始 GT 音频直接测量两项质量锚点，两种渲染共用 `runs/20261207-basic-tts-batch/references/gt-baseline-direct.jsonl`。参考分必须大于 1，评分前检查参考音频哈希。冻结包中的 `scoring-v3/gt-baseline.jsonl` 对应更早的 Griffin–Lim 重建音基准。

```bash
python -m evaluation.tts cases.jsonl --run-dir runs/tts --config tts-scorers.json \
  --tts-protocol v1 --tts-gt-baseline anchors-v1.jsonl --out runs/tts/scores-v1.json
```

`--run-dir` 指向 `model_clients run` 保存的模型试跑目录。模型端只收到待朗读文本。`--config` 可提供 `tts_whisper`、`tts_paraformer` 本地权重路径和 `tts_asr_device`。复现该批次须显式提供原始音频锚点。v1 省略 `--tts-gt-baseline` 时从 Griffin–Lim 重建音计算历史锚点。`python -m evaluation` 对含 GT 的基础 TTS 也支持 `--tts-protocol`。

已测得原始指标时，可单独复算一条。下面 DNSMOS 得 15 分。

```bash
python -m evaluation.tts.overall_score --wer 0.2 \
  --dnsmos 2 --gt-dnsmos 3 --squim-pesq 2 --gt-squim-pesq 3
```

## 模型配置与音质试跑

试行协议 `tts-quality-v2-pilot` 使用单条音频的原始分。输入为 16 kHz 单声道成品，保留原有增益和静音。原始 GT 与模型音频用同样的流程分别评分，GT 分数用于对照。英文 WER 和中文 CER 继续衡量文本准确率。

| 指标 | 用途 |
| --- | --- |
| DNSMOS P.835 BAK | 背景噪声的听感，使用 TorchMetrics 的非个性化权重。 |
| NISQA v2.0 MOS | 感知质量，使用面向传输语音的官方 `nisqa.tar`。同时记录噪声、断续、音色失真和响度四项供诊断。 |
| UTMOSv2 | 合成语音自然度。试跑使用官方 `fusion_stage3` 第 0 折、`sarulab` 推理域、一次采样，逐条固定随机种子 42。 |

音质分在成功渲染的成品上计算，失败样本计入覆盖率的分母。按语言和渲染器分别报告均值、样本数及有效音频覆盖率。横向比较采用两路都成功渲染的同题对，公布配对样本数及分差。上述试跑只汇总原始分。正式 Overall 采用本节开头的新版权重。

评分入口为 `python -m evaluation.tts.quality`。JSONL 每行至少包含音频路径 `audio` 和文件哈希 `sha256`，相对路径以清单所在目录为基准。提供 DNSMOS、NISQA 本地权重目录和 UTMOSv2 checkpoint。安装 TorchMetrics、librosa 及对应 Torch 版本的 torchvision，再安装官方 UTMOSv2 实现。NISQA 权重使用 CC BY-NC-SA 4.0 许可。 [DNSMOS P.835](https://arxiv.org/abs/2110.01763) · [NISQA v2.0](https://github.com/gabrielmittag/NISQA) · [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2)

```bash
python -m evaluation.tts.quality quality-inputs.jsonl \
  --dnsmos-dir /path/to/dnsmos \
  --nisqa-dir /path/to/directory-containing-nisqa-tar \
  --utmos-checkpoint /path/to/fold0_s42_best_model.pth \
  --out runs/quality-scores.jsonl
```

2026-12-07 的试跑覆盖 50 条原始 GT，以及 GPT 6.2 Astra 的 29 条 Griffin–Lim 成品和 36 条 Csound 成品。

| 全部有效音频 | 数量 | DNSMOS-BAK | NISQA MOS | UTMOSv2 |
| --- | ---: | ---: | ---: | ---: |
| 原始 GT | 50 | 3.95 | 3.95 | 2.90 |
| Astra Griffin–Lim | 29 | 3.54 | 1.93 | 1.05 |
| Astra Csound | 36 | 4.09 | 2.81 | 1.54 |

21 个同题对中，Csound 相较 Griffin–Lim 在 BAK、NISQA MOS 和 UTMOSv2 上的逐句平均分差依次为 +0.53、+0.97 和 +0.46。配对样本中 Csound 的 BAK 为 4.09，同题原始 GT 为 3.89。BAK 单独解释为背景安静程度。逐条分数、中英文统计和权重版本归档于服务器批次的 `quality-v2-pilot`。

## 渲染路线

频谱路线由 `model_clients run` 驱动。模型返回 `513 × T` 的 STFT 幅度 dB 矩阵，范围为 −80 到 0 dB。固定配置使用 16 kHz、1024 点 FFT、25 ms Hann 窗、4 ms 帧移、128 次 Griffin–Lim、动量 0.99、相位种子 0 和统一增益 0.25。模型回复、渲染参数和 WAV 哈希可在运行目录复查。[频谱配置](../llm_ttsbench/config.py) · [渲染代码](../utils/render.py)

Csound 路线用三个 FOF 共振峰发声。渲染器过滤旧谱的摩擦噪声事件，给辅音保留闭塞、过渡和时长。按 [Csound 提示词](../examples/native_renderers/prompts/csound/prompt.txt) 生成的归档 `output.txt` 和 `response.json` 放在 `runs/native-tts/csound/trials/<id>/`。收据包含 `status: "ok"`、空的 `tool_events` 和 `output_sha256`。在 `csound.json` 中填写可执行文件的路径，例如 `{"csound": "/usr/bin/csound"}`。

```bash
python examples/native_renderers/extract.py --run runs/native-tts --engine csound
python examples/native_renderers/render_native.py --run runs/native-tts \
  --repo . --config csound.json --engine csound
```

WAV 写入 `runs/native-tts/listening/<id>/csound.wav`，渲染收据保存在相应的 trial 目录。
