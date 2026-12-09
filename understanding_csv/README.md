# LLM-TTSbench 音频理解评测

理解任务从录音提取声学信息，把 WAV 编码为按频率和时间排列的整数 dB 矩阵。模型根据频谱、转换说明和题目返回 JSON。评分脚本读取存档回复和测试清单中的真值，可离线复算分数。

## 任务与测试集

定稿包含 318 条用例。测试集按任务组织，语音内容问答按 34 个 A/B 组存放 68 段录音。同组题干和选项一致，两段录音对应不同的正确选项。

| 任务 | 用例 | 随附 WAV | 模型答案 |
| --- | ---: | ---: | --- |
| 语音转写 `asr` | 50 | 50 | 原语言逐字转写 |
| 语音内容问答 `speech_qa` | 68 | 68 | 选项字母 |
| 声事件分类 `event_classification` | 50 | 50 | 候选类别中的一个标签 |
| 声事件检测 `event_detection` | 50 | 50 | 事件标签、起止时间，可返回空列表 |
| 声学场景问答 `audio_qa` | 50 | 50 | 是非、单词短答或录音内选择题的选项字母 |
| 音乐转录 `music_transcription` | 50 | 50 | MIDI 音高、起止时间、声部 |
| **合计** | **318** | **318** | |

`dataset/cases.jsonl` 和 `dataset/bundled_cases.jsonl` 都包含完整 318 条，以及预生成的 `csv_path`、`png_path` 和 `spectrogram` 元数据。路径相对于清单所在的 `dataset/`；元数据保存尺寸、坐标、编码版本和 SHA-256。直接构造请求即可，无需读取 WAV 或重新计算 STFT。`gt` 只供评分。 [数据卡](dataset/README.md) · [A/B 配对索引](dataset/speech_qa_pairs.csv) · [音频发布清单](dataset/distribution.json)

## 架构

| 模块 | 职责 |
| --- | --- |
| [`render_pilot_spectrograms.py`](scripts/render_pilot_spectrograms.py) | 校验 WAV 格式和 SHA-256，导出整数 CSV、灰度 PNG 与频谱坐标。 |
| [`prepare_dataset_spectrograms.py`](scripts/prepare_dataset_spectrograms.py) | 批量生成发布产物，把相对路径与校验和写回两份题单和索引；`--verify-only` 核验已下载的数据。 |
| [`build_model_requests.py`](scripts/build_model_requests.py) | 根据任务组装系统消息、频谱说明、题目和输出格式。评分真值留在清单中。 |
| [`prepare_nuwa_jobs.py`](scripts/prepare_nuwa_jobs.py) | 按用例筛选请求，填写模型、凭据槽位、推理选项和输出 token 上限。 |
| [`run_nuwa_pilot.py`](scripts/run_nuwa_pilot.py) | 调用 NUWA 的 Chat Completions 接口，保存响应、用量和状态，支持按请求摘要断点续跑。 |
| [`score_prompt_pilot.py`](scripts/score_prompt_pilot.py) | 校验 JSON 答案，读取真值，输出逐条和分任务指标。 |

数据流从 JSONL 题单开始。发布时由编码器读取 WAV，生成频谱文件及其索引；调用时请求构造器直接加载 manifest 指定的 CSV/PNG 并核验 SHA-256，把模型可见的题面和频谱写入待调用清单。调用完成后，结果 JSONL 可用于离线评分。全语音问答的情境、题目和选项随录音输入。

## 频谱编码与 Prompt

编码器读取 16 kHz 单声道 PCM16 WAV。对边界补零后，用 1,024 点 Hann 窗与 64 样本帧移计算单边 STFT，得到 513 个非负频率格。文本模式每 8 个频率格和 10 帧平均功率，再以满幅正弦为参照转为 dB，裁到 −80 至 0 dB 并取整。末频带包含 8 kHz，末时间块使用剩余帧。

CSV 共 64 行，频率由低到高，行起点相隔 125 Hz，列起点相隔 40 ms。例如，零起始索引 `matrix[4][25]` 对应约 500–625 Hz 和 1.000–1.040 秒。图像模式发送原始分辨率灰度 PNG，纵向由下往上每格 15.625 Hz，横向每帧 4 ms。

PNG 从未池化的 STFT 直接生成，固定高度 513 像素，宽度为 `ceil(样本数 / 64)`；10 秒录音为 2500 × 513。黑色为 −80 dB，白色为 0 dB，采用 8-bit 灰度，约 0.314 dB/级，无坐标轴、文字或自动对比度调整。CSV 为 `64 × ceil(STFT 帧数 / 10)`，无表头，整数值 −80 至 0。PNG 保留了比 CSV 更多的时频信息，定位为高分辨率视觉参考，不作为等信息量的模态对照；模型供应商可能另行缩放图像，调用时应记录实际图像处理配置。

`--prompt-style transform` 随请求提供编码流程、坐标、dB 范围与任务的 JSON 输出格式。`explained` 另附读谱提示。`minimal` 只有基础输入说明和任务要求，`axes` 加入坐标说明。`timing` 增加时序要求，用于只包含声事件检测或音乐转录的题单。 [Prompt 源文件](scripts/build_model_requests.py)

## 脚本入口

以下命令从 `understanding_csv/` 运行。

| 命令 | 用途 |
| --- | --- |
| `python scripts/render_pilot_spectrograms.py --cases <manifest> --audio-root <dir> --out <dir>` | 生成频谱和产物清单。 |
| `python scripts/build_model_requests.py --cases <manifest> --representation text --prompt-style transform --out <jsonl>` | 从已发布题单加载 CSV 并离线组装 Prompt；`image` 加载 PNG。旧的独立产物索引仍可通过 `--artifacts` 指定。 |
| `python scripts/prepare_nuwa_jobs.py --requests <jsonl> --model <id> --case-id <id> --out <jsonl>` | 把模型配置写入调用清单。`--case-id` 可重复使用，省略时使用全部请求。 |
| `python scripts/run_nuwa_pilot.py --jobs <jsonl> --out <jsonl>` | 发起推理并归档结果。 |
| `python scripts/score_prompt_pilot.py --cases <manifest> --results <jsonl> --out <dir>` | 对存档结果评分。`--results` 可传多份用例互不冲突的结果。 |

## 理解结果目录

下列目录与文件名对应快速开始中的参数。频谱文件名包含用例 ID 和内容哈希前 16 位。

```text
dataset/
  cases.jsonl
  bundled_cases.jsonl
  spectrograms.jsonl
  spectrograms/text/<case_id>-<hash>.csv
  spectrograms/png/<case_id>-<hash>.png
runs/
  requests.jsonl
  jobs.jsonl
  results.jsonl
  scores/
    case_scores.jsonl
    summary.json
```

| 文件 | 记录内容 |
| --- | --- |
| `dataset/spectrograms.jsonl` | 每条 WAV 的编码版本、时长、矩阵形状、坐标、相对于 `dataset/` 的产物路径和校验和；相同元数据也嵌入两份题单。 |
| `requests.jsonl` | 提交前可预览的系统消息、用户消息、表示与 Prompt 版本。 |
| `jobs.jsonl` | 所选请求及模型 ID、凭据槽位和输出上限。 |
| `results.jsonl` | 请求摘要、HTTP 状态、网关模型 ID、答案、结束原因、用量以及保留的响应内容。 |
| `scores/case_scores.jsonl` | 每个用例的格式校验状态与任务指标。 |
| `scores/summary.json` | 按模型、表示、Prompt 风格和任务聚合的指标，以及未运行的用例 ID。 |

续跑时，已有同一请求摘要的结果会被跳过，错误记录也保留。重试可另存结果文件。评分时，同一模型、表示、Prompt 风格和用例保留一条最终响应。

## 快速开始

在支持 POSIX 的环境中，从仓库根目录进入本目录。直接读取已随仓库发布的频谱组装 Prompt，再选一条英文转写用例检查调用和评分链路。

```bash
cd understanding_csv
python -m pip install -r requirements.txt

python scripts/build_model_requests.py \
  --cases dataset/bundled_cases.jsonl \
  --representation text --prompt-style transform --out runs/requests.jsonl
python scripts/build_model_requests.py \
  --cases dataset/bundled_cases.jsonl \
  --representation image --prompt-style transform --out runs/image-requests.jsonl
python scripts/prepare_nuwa_jobs.py \
  --requests runs/requests.jsonl --case-id ASR-029 \
  --model gpt-5.6-sol --key-slot 1 --reasoning-effort low \
  --out runs/jobs.jsonl
```

HF 数据集 [hwprojectteam/Code2Audio_TestSet](https://huggingface.co/datasets/hwprojectteam/Code2Audio_TestSet) 的六个理解任务目录也提供同样的文件。HF `manifest.jsonl` 的 `csv_path`、`png_path` 相对于下载后的 HF 仓库根目录；使用 `--asset-root` 指定该目录。构造请求不需要下载 `gt_wavs/`：

```bash
hf download hwprojectteam/Code2Audio_TestSet --repo-type dataset \
  --include 'asr/manifest.jsonl' --include 'asr/spectrograms/**' --local-dir /tmp/code2audio
python scripts/build_model_requests.py \
  --cases /tmp/code2audio/asr/manifest.jsonl --asset-root /tmp/code2audio \
  --representation image --prompt-style transform --out runs/hf-asr-images.jsonl
```

仅在更新数据或复现编码时运行 `python scripts/prepare_dataset_spectrograms.py`。核验下载后的全部 WAV/CSV/PNG、尺寸和发布清单，运行 `python scripts/prepare_dataset_spectrograms.py --verify-only`。

`runs/jobs.jsonl` 中的 `system_text` 和 `user_text` 是本例实际提交的消息。启动调用时，终端按提示读取两行隐藏输入。无交互运行通过 `NUWA_API_KEY_1` 和 `NUWA_API_KEY_2` 注入凭据，`--key-slot` 选择对应槽位。

```bash
python scripts/run_nuwa_pilot.py --jobs runs/jobs.jsonl --out runs/results.jsonl --workers 1
python scripts/score_prompt_pilot.py \
  --cases dataset/cases.jsonl --results runs/results.jsonl --out runs/scores
```

## 理解评分

| 任务 | 评分口径 |
| --- | --- |
| 语音转写 | 与 TTS 共用文本归一化。分别累加英文 WER、中文 CER 的 S/D/I/N，再按语言等权计分。不计算中文 WER。 |
| 语音内容问答 | 汇总单条准确率与完整 A/B 配对准确率。一对中两道题都答对，该对才计为正确。 |
| 声事件分类 | 汇总总体准确率、逐类召回和宏平均召回。 |
| 声事件检测 | 按类别及时间做一对一匹配。起点容差 200 ms，终点容差取 200 ms 和参考事件时长 20% 的较大值。报告微平均和宏平均 F1。 |
| 声学场景问答 | 按题型报告准确率。公开场景题另计算判断题和单词短答准确率的宏平均。 |
| 音乐转录 | 报告音高加起音 F1 和再计入止音的 F1，分单、双声部汇总。起音容差 50 ms，止音容差取 50 ms 和参考音符时长 20% 的较大值。声部标签参与格式校验。 |

未运行的用例从已观测指标的分母排除，并在汇总中列出；ASR 在所传 manifest 的题目未全部返回或缺少一种语言时，任务分数为 `null`。已调用但无有效答复的用例按空转写、错误答案或空事件和音符列表计分。 [评分适配脚本](scripts/score_prompt_pilot.py)

ASR 算子集中到 [`evaluation/asr/`](../evaluation/asr/)，与生成的 `evaluation/tts/` 平级；本脚本只负责 JSON 答案解析和实验分组，转调同一套 ASR 计分。`pilot_v2` 报告记录 `speech-text-v1` 文本协议。保留英文撇号、删除其他标点、中文繁转简；数字词不转换为阿拉伯数字。旧 ASR 结果需从已保存回复重新评分，才能与新版比较。[完整协议及运行命令](../docs/asr-scoring.md)

## 模型复测与 Token 预算

GPT-5.6 Sol 和 DeepSeek V4 Flash 在新版 CSV 上共完成 46 个请求条件，经 48 次调用取得 46 条格式有效的答案。对照包含旧样本复跑、新样本与语音问答静音条件。 [复测计划](retest/plan.json) · [调用状态](retest/transport.json) · [评分汇总](retest/summary.json)

成功请求的最高输入用量为 62,718 token，按 1.5 倍预留 **94,077 个输入 token**。峰值样本时长约 19.4 秒。30 秒音频为 64 × 750 的整数矩阵，这一时长的网关用量尚未实测。 [预算说明](TOKEN_BUDGET.md) · [逐请求用量](retest/token_usage.json)
