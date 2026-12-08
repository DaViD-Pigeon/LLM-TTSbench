# 基础 TTS 评分与渲染

## 补实验用的评分器版本

| 项目 | 已记录的配置 |
| --- | --- |
| ASR | 英文 `openai/whisper-large-v3` 修订 `06f233fe06e710322aca913c1bc4249a0d71fce1`；中文 FunASR `paraformer-zh` 修订 `911f10d0fa17c0240c297d41aeb5a0d8c8ec30d8`。输入 16 kHz 单声道。 |
| DNSMOS | P.835 非个性化 BAK，批次使用 TorchMetrics 1.8.2。 |
| NISQA | 多维 NISQA v2.0，权重修订 `fe84f0f252abec382b24367d5b22498a7ce34dbb`。 |
| UTMOSv2 | 源码 `cc2700db57bb83ee13dc31ebe1b868c254e15d09`，权重修订 `506474f2b33dc77c234d668cc419be1861899cad`，`fusion_stage3` fold 0、一次采样、种子 42。 |

按当前固定量程复算用 `--tts-protocol v2`，报告名为 `tts-fixed-50-15-15-20-v4`。其余命令和路径见[实验交接指南](experiment-guide.md)。

## 新版 Overall

协议 `tts-fixed-50-15-15-20-v4` 使用冻结的 50 条样本，中英文各 25 条。令 `E` 为英文 WER 或中文 CER。DNSMOS-BAK、NISQA MOS 和 UTMOSv2 均使用固定量程 [0, 5]，逐项计算 `q_m = clip(m/5, 0, 1)`。报告保留模型输出的原始指标。GT 音频单独测量，作为对照。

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

`cases.jsonl` 中每条至少包含 `id`、`task`、`input.language` 和 `input.text`。`reference.audio` 可随题单保存供对照。数据发布版的 `basic_tts/manifest.jsonl` 提供原文、GT 路径和原始 GT 音质分。[Hugging Face 基础 TTS 数据集](https://huggingface.co/datasets/hwprojectteam/Code2Audio_TestSet/tree/main/basic_tts)

已测得原始指标时，可直接复算逐句分数。

```bash
python -m evaluation.tts.overall_score --wer 0.2 \
  --dnsmos-bak 3 --nisqa-mos 3 --utmosv2 3
```

## 历史指标组合

`--tts-protocol v1` 保留 50 分字词准确度、30 分 DNSMOS-OVRL 和 20 分 SQUIM-PESQ，对应报告版本 `tts-fixed-50-30-20-v2`。`--tts-protocol legacy` 保留早期的 60/20/20 权重和多语种 Whisper 转写，对应 `tts-fixed-60-20-20-v1`。两者均将 OVRL 按 [1, 5]、SQUIM-PESQ 按 TorchAudio 宽带输出层的 [1, 4.6439] 线性映射。旧参数 `--tts-gt-baseline` 可随历史命令传入，固定量程评分会忽略它。[TorchAudio SQUIM-PESQ 量程](https://github.com/pytorch/audio/blob/v2.8.0/src/torchaudio/models/squim/objective.py)

```bash
python -m evaluation.tts cases.jsonl --run-dir runs/tts --config tts-scorers.json \
  --tts-protocol v1 --out runs/tts/scores-v1.json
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
