# LLM-TTSbench

LLM-TTSbench 用双向频谱程序接口评测前沿 LLM 的声音理解与生成能力。生成任务要求模型提交 Python `draw()`，返回线性 STFT 幅度谱，再用固定的 Griffin–Lim 重建 WAV。理解任务将录音编码为量化 Python 文本、原始分辨率 PNG，或与文本逐格对应的量化 PNG。生成谱采用 16 kHz 采样率、513 个频率格、4 ms 帧移和 −80 至 0 dB 范围。

- **生成**覆盖基础 TTS、句级 InstructTTS、环境音生成、文本生成器乐、按乐谱演奏与歌声合成。
- **理解**覆盖开放式 ASR、语音选择题、声音事件分类、声音事件检测、声学场景问答与音乐转录。

## 架构

| 模块 | 职责 |
| --- | --- |
| [`prompts/`](prompts/) | 按生成和理解组织十二项任务模板。组装题面时只读取该任务允许公开的 `input` 字段。 |
| [`model_clients/`](model_clients/) | 将题目和所选的频谱表示组装为独立的 Chat Completions 请求。校验返回的模型标识与结束状态，归档请求、回复与渲染产物，支持断点续跑。 |
| [`utils/`](utils/) | 加载 JSONL 题单、验证事件和音符结构、导出频谱文本与图片，在受限环境执行 `draw()` 并重建音频。 |
| [`evaluation/`](evaluation/) | 从 WAV 或理解答案读取证据。各任务实现 `score()` 和 `aggregate()`，输出逐例指标、任务分和覆盖情况，可对同一存档离线复算。 |
| [`llm_ttsbench/`](llm_ttsbench/) | 四个模块共用的频谱网格、信号处理、受限 Python 执行与响应处理。 |

数据流从 JSONL 开始。`model_clients` 组合 `prompts` 与 `utils` 的输入，取得回答后将文件写入 `--run-dir`。`evaluation` 读取同一题单里的 `reference` 和已保存的回答或 WAV，无需再次调用被测模型。生成和理解的聚合各自独立完成，全部任务有分数后两个方向等权。

## 脚本入口

| 命令 | 用途 |
| --- | --- |
| `python -m utils <audio> <output_dir>` | 从录音导出 `spectrum.py`、`spectrum.png`、`matched.png` 和 `input.json`。 |
| `python -m model_clients request <manifest> --model <id>` | 离线打印即将提交的请求。配合 `--task` 和 `--mode` 检查题面和输入载体。 |
| `python -m model_clients run <manifest> --model <id> --run-dir <dir>` | 调用兼容 Chat Completions 的端点并归档结果。每个模型和输入条件使用独立的输出目录。 |
| `python -m evaluation <manifest> --run-dir <dir> --out <report>` | 对存档结果评分，输出 JSON 报告。用 `--config` 指定评分器、模型权重和校准文件。 |
| `python -m evaluation.calibrate <calibration.jsonl> --out <calibration.json>` | 用独立的中英文语音估算 DNSMOS-OVRL 和 SQUIM-PESQ 校准锚点。每行校准记录包含 `language` 和 `audio`。 |

## 基础 TTS 评分

新版协议 `tts-gt-50-15-15-20-v2` 逐句满分 100。字词准确度占 50 分，英文用 Whisper large-v3 的 WER，中文用 Paraformer-zh 的 CER。DNSMOS-BAK、NISQA MOS 和 UTMOSv2 分别占 15、15 和 20 分。每项以原始分 1 为零分、该句原始 GT 的实测值为满分，超出区间的候选分封顶或归零。先逐句计分，再按中英等权聚合。[完整评分协议](docs/basic-tts-scoring.md) · [50 条 GT WAV 和实测分](https://huggingface.co/datasets/hwprojectteam/Code2Audio_TestSet/tree/main/basic_tts)

```bash
python -m pip install -e '.[evaluation,tts]'
python -m evaluation.tts cases.jsonl --run-dir runs/tts --config tts-scorers.json \
  --tts-protocol v2 --out runs/tts/scores.json
```

命令读取含 `reference.audio` 的评测题单和 `model_clients run` 归档的候选音频。新版需要本地 ASR 与三个音质模型，配置字段和权重版本见[新版评分用法](docs/basic-tts-scoring.md#新版-overall)。历史 `50/30/20` 批次可用 `--tts-protocol v1` 复算。省略该参数时沿用历史默认值。

基础 TTS 提供两条渲染路线。频谱路线使用 128 次 Griffin–Lim、动量 0.99 和固定相位种子。原生路线使用 Csound 的三共振峰 FOF 发声并关闭额外摩擦噪声。[渲染参数与复现命令](docs/basic-tts-scoring.md#渲染路线)

## InstructTTS 单次生成评分

用 `python -m evaluation.instruct_tts` 评估已有输出。总分包含字词准确度 30、单属性指令遵循 20、DNSMOS-BAK 10、NISQA-MOS 10、UTMOSv2 15 和 DeEAR 15。[评分规则与配置](docs/instruct-tts-scoring.md)

## SVS 歌声合成评分

每条 100 分，生成质量由 AudioBox CE 和 SingMOS-Pro 各计 25 分。遵循度按中英文歌词 CER 20 分、ROSVOT 旋律命中率 20 分、Essentia 男声或女声听感 10 分计。题单字段、模型配置和评分命令见[歌声合成评分说明](docs/svs-scoring.md)。

## 快速开始

需要 Python 3.11 或以上。在虚拟环境安装核心依赖。运行需要音质或音频相似度评分的任务时，安装 `.[evaluation]` 并配置对应权重。

```bash
python -m pip install -e .
```

题单是 JSONL 文件，每行至少包含 `id`、`task` 和 `input`。`reference` 保存评分真值，音频路径相对于题单所在目录。可以把下面两行保存为 `cases.jsonl`，并准备 TTS 参考音频和 ASR 输入录音。

```jsonl
{"id":"tts-en-001","task":"tts","input":{"language":"en","text":"The lamp is on."},"reference":{"audio":"clips/tts-en-001.flac"}}
{"id":"asr-en-001","task":"asr","input":{"language":"en","audio":"clips/asr-en-001.wav"},"reference":{"text":"The lamp is on."}}
```

设置 `MODEL_ID` 为端点接受的模型标识、`CHAT_BASE_URL` 为带 API 版本的地址，并在需要认证时设置 `CHAT_API_KEY`。先预览请求，再运行一项任务并离线评分。

```bash
python -m model_clients request cases.jsonl --task asr --mode text --model "$MODEL_ID"
python -m model_clients run cases.jsonl --task asr --mode text --model "$MODEL_ID" \
  --base-url "$CHAT_BASE_URL" --api-key-env CHAT_API_KEY --run-dir runs/asr-text
python -m evaluation cases.jsonl --task asr --run-dir runs/asr-text --out runs/asr-text/scores.json
```

理解输入支持 `text`、`png` 和 `matched_png`。可以在相同的题单上分别运行 `text` 和 `matched_png`，比较文本与图像载体。单个英文 ASR 样例能检查请求和评分链路，完整 ASR 任务分需要同时覆盖中英文。
