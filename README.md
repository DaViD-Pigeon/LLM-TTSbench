# LLM-TTSbench

LLM-TTSbench 用双向频谱程序接口评测前沿 LLM 的声音理解与生成能力。生成任务要求模型提交 Python `draw()`，返回线性 STFT 幅度谱，再用固定的 Griffin–Lim 重建 WAV。理解任务将录音编码为整数 dB CSV、量化 Python 文本、原始分辨率 PNG，或与 Python 文本逐格对应的量化 PNG。生成谱采用 16 kHz 采样率、513 个频率格、4 ms 帧移和 −80 至 0 dB 范围。

- **生成**覆盖基础 TTS、句级 InstructTTS、环境音生成、文本生成器乐、按乐谱演奏与歌声合成。
- **理解**覆盖开放式 ASR、语音选择题、声音事件分类、声音事件检测、声学场景问答与音乐转录。

## 补跑理解实验

六项理解任务的 318 条用例均已随仓库发布整数 CSV 和原始高分辨率 PNG。manifest 中的 `csv_path`、`png_path` 和 `spectrogram` 保存相对路径与校验信息，脚本可直接加载，无需重新处理 WAV。CSV 保持 64 行、40 ms、整数 dB；PNG 为 513 行、4 ms、8-bit 灰度。HF 六个任务目录同步提供相同产物。 [理解评测指南与直接加载命令](understanding_csv/README.md) · [六任务正式评分协议](docs/understanding-scoring.md)

## 补跑生成实验

从一次模型调用开始，取得第一段 WAV 后对同一归档离线评分，再扩至整批。六个任务的入口及其与历史成绩的可比口径见[实验交接指南](docs/experiment-guide.md)。历史被测模型和预算见[模型调用](docs/model-calls.md)，三条路线的引擎和参数见[渲染配置](docs/rendering.md)。

## 架构

| 模块 | 职责 |
| --- | --- |
| [`prompts/`](prompts/) | 按生成和理解组织十二项任务模板。组装题面时只读取该任务允许公开的 `input` 字段。 |
| [`model_clients/`](model_clients/) | 将题目和所选的频谱表示组装为独立的 Chat Completions 请求。校验返回的模型标识与结束状态，归档请求、回复与渲染产物，支持断点续跑。 |
| [`utils/`](utils/) | 加载 JSONL 题单、验证事件和音符结构、导出频谱文本与图片，在受限环境执行 `draw()` 并重建音频。 |
| [`evaluation/`](evaluation/) | 从 WAV 或理解答案读取证据。各任务实现 `score()` 和 `aggregate()`，输出逐例指标、任务分和覆盖情况，可对同一存档离线复算。 |
| [`llm_ttsbench/`](llm_ttsbench/) | 四个模块共用的频谱网格、信号处理、受限 Python 执行与响应处理。 |

数据流从 JSONL 开始。`model_clients` 组合 `prompts` 与 `utils` 的输入，取得回答后将生成结果按模型、任务、渲染器和题号分目录归档。`evaluation` 读取同一题单里的 `reference` 和已保存的回答或 WAV，无需再次调用被测模型。生成和理解的聚合各自独立完成，全部任务有分数后两个方向等权。

## 脚本入口

| 命令 | 用途 |
| --- | --- |
| `python -m utils <audio> <output_dir>` | 从录音导出 `spectrum.py`、`spectrum.png`、`matched.png` 和 `input.json`。 |
| `python -m model_clients request <manifest> --model <id>` | 离线打印即将提交的请求。配合 `--task` 和 `--mode` 检查题面和输入载体。 |
| `python -m model_clients run <manifest> --model <id> --runs-root runs` | 调用兼容 Chat Completions 的端点并归档结果。生成结果按下方目录约定保存。 |
| `python -m evaluation <manifest> --model <name> --renderer <name> --out <report>` | 对存档结果评分，输出 JSON 报告。用 `--config` 指定评分器和模型权重。 |
| `python -m evaluation.calibrate <calibration.jsonl> --out <calibration.json>` | 测量独立中英文语音上的历史 DNSMOS-OVRL 和 SQUIM-PESQ 校准锚点，用于诊断。 |

## 生成结果目录

六个生成任务共用一个目录约定。默认根目录为 `runs/`，生成和评分时可用 `--runs-root` 指向同一块存储。

```text
runs/<model_name>/<task_name>/<rendername>/<case_id>/
```

例如 `runs/gpt-6.2-astra/basic_tts/griffin-lim/public#en#001/` 中，`drawing.py` 是生成的 Python 源码，`audio.wav` 是交给评价算子的最终音频。`render.json` 记录 WAV 校验和，`response.json` 记录样本、渲染器、源码校验和与完成状态。内置调用还保留 `request.json`、`output.txt` 和渲染中间产物。

| 路径部分 | 取值约定 |
| --- | --- |
| `model_name` | 默认取 `--model`。端点 ID 带组织前缀或斜杠时，生成端另传 `--model-name` 作为单层目录名，评分端用这个目录名作为 `--model`。 |
| `task_name` | 与发布清单同名，取 `basic_tts`、`instruct_tts`、`tta`、`text_to_music`、`score_to_instrument` 或 `singing`。 |
| `rendername` | 内置频谱渲染器写入 `griffin-lim`。使用其他渲染器的生产脚本按实际渲染方式传入名称，例如 `midi`、`csound`。 |
| `case_id` | 五份带 `gt_audio` 的正式清单取 WAV 文件名去掉扩展名。TTA 使用随代码固定的原始 ID 对照表，编号为 `public#sound#001` 至 `040`、`private#sound#001` 至 `010`。筛选、重排或单独重跑题目都使用同一编号。自定义运行题单可提供顶层 `case_id`，缺省沿用 `id`。 |

### 生成与离线评测

以下命令使用同一清单、模型目录和渲染器。`--case-id` 可接收目录编号或原始 ID，省略时处理整份清单。只选一题时可查看逐题分项，任务汇总仍遵循原有的分组覆盖要求。

```bash
python -m model_clients run manifests/basic_tts.jsonl --model "$MODEL_ID" \
  --model-name gpt-6.2-astra --renderer griffin-lim --case-id 'public#en#001' \
  --base-url "$CHAT_BASE_URL" --api-key-env CHAT_API_KEY

python -m evaluation manifests/basic_tts.jsonl --model gpt-6.2-astra \
  --renderer griffin-lim --case-id 'public#en#001' --config tts-scorers.json \
  --out reports/basic_tts-astra-griffin-lim.json
```

外部调用脚本完成 MIDI、Csound 等渲染后，交给同一个归档接口。它复制源码与最终 WAV，记录两者的校验和，最后写入完成回执。相同输入可以重复登记，已有内容发生冲突时会报出对应目录。Python 脚本也可调用 `model_clients.archive.archive_render(archive, case, code, wav)`，其中 `archive` 为 `utils.run_archive.RunArchive`，`case` 来自 `utils.manifest.load_manifest`。

```bash
python -m model_clients.archive manifests/score_to_instrument.jsonl \
  --model gpt-6.2-astra --renderer midi --case-id 'public#mono#001' \
  --code candidate.py --audio rendered.wav

python -m evaluation manifests/score_to_instrument.jsonl --model gpt-6.2-astra \
  --renderer midi --config instrument-scorers.json --out reports/instrument-astra-midi.json
```

外部 Python 源码归档为 `drawing.py`，其他格式保留扩展名，例如 `source.csd`。评测按指定渲染器逐题读取完成回执并校验源码和音频；缺少回执或文件的题目列入 `pending`。原始题目 ID 和目录编号分别保存在报告的 `id` 和 `case_id` 中。使用 GitHub 清单并需要 GT 时，`--data-root` 指向下载的 Hugging Face 数据集根目录。读取历史 `<run-dir>/<内部任务名>/<原始 id>/` 归档时，仍可使用 `evaluation --run-dir <dir>`。

## 基础 TTS 评分

新版协议 `tts-fixed-50-15-15-20-v4` 逐句满分 100。字词准确度占 50 分，英文用 Whisper large-v3 的 WER，中文用 Paraformer-zh 的 CER。DNSMOS-BAK、NISQA MOS 和 UTMOSv2 分别占 15、15 和 20 分。三个音质指标各自从固定量程 [0, 5] 线性映射，超出区间的分数封顶或归零。GT 音频单独评分，作为对照。先逐句计分，再按中英等权聚合。[完整评分协议](docs/basic-tts-scoring.md) · [50 条 GT WAV 和实测分](https://huggingface.co/datasets/hwprojectteam/Code2Audio_TestSet/tree/main/basic_tts)

理解 ASR 与基础 TTS、InstructTTS 的文本错误率共用 `evaluation/text_errors.py`：英文 WER、中文 CER，不计算中文 WER。ASR 的协议、逐条算子、聚合和 CLI 放在与 `evaluation/tts/` 平级的 `evaluation/asr/`。按语言先累计 S/D/I/N，再将英文 WER 和中文 CER 对应的正确度等权汇总。入口为 `python -m evaluation.asr <manifest> --run-dir <run> --out <report>`，也支持已发布的 HF ASR manifest。[ASR 协议、目录及兼容说明](docs/asr-scoring.md)

```bash
python -m pip install -e '.[evaluation,tts]'
python -m evaluation.tts manifests/basic_tts.jsonl --model gpt-6.2-astra --renderer griffin-lim \
  --config tts-scorers.json --tts-protocol v2 --out reports/basic_tts-astra.json
```

命令读取题单中的目标文本以及 `model_clients run` 归档的候选音频。默认使用 `v2` 指标组合。历史 `50/30/20` 和 `60/20/20` 的指标组合分别用 `--tts-protocol v1` 和 `--tts-protocol legacy`，也采用固定量程。[模型配置和评分用法](docs/basic-tts-scoring.md#新版-overall)

基础 TTS 提供两条渲染路线。频谱路线使用 128 次 Griffin–Lim、动量 0.99 和固定相位种子。原生路线使用 Csound 的三共振峰 FOF 发声并关闭额外摩擦噪声。[渲染参数与复现命令](docs/basic-tts-scoring.md#渲染路线)

## TTA 的 Csound 配置

后续 TTA 生成默认启用摩擦、气流、沙沙声与噪声瞬态。通用 Csound 渲染入口根据 `probes.json` 中的 `task=tta` 加载环境音乐器，支持带限噪声及扫频控制，白噪声和粉红噪声种子分别固定为 0.5 和 347。[TTA Prompt](examples/native_renderers/prompts/csound-general/prompt.txt) · [配置与渲染命令](docs/rendering.md#tta-环境声)

## InstructTTS 单次生成评分

用 `python -m evaluation.instruct_tts` 评估已有输出。总分包含字词准确度 30、单属性指令遵循 20、DNSMOS-BAK 10、NISQA-MOS 10、UTMOSv2 15 和 DeEAR 15。[评分规则与配置](docs/instruct-tts-scoring.md)

## SVS 歌声合成评分

每条 100 分，生成质量由 AudioBox CE 和 SingMOS-Pro 各计 25 分。遵循度按中英文歌词 CER 20 分、ROSVOT 旋律命中率 20 分、Essentia 男声或女声听感 10 分计。题单字段、模型配置和评分命令见[歌声合成评分说明](docs/svs-scoring.md)。

## 快速开始

需要 Python 3.11 或以上。在虚拟环境安装核心依赖。运行需要音质或音频相似度评分的任务时，安装 `.[evaluation]` 并配置对应权重。

```bash
python -m pip install -e .
```

仓库的六份生成题单可直接从 `manifests/` 加载。自定义运行题单使用 JSONL，每行至少包含 `id`、`task` 和 `input`。`reference` 保存评分真值，音频路径相对于题单所在目录。可以把下面两行保存为 `cases.jsonl`，并准备 TTS 参考音频和 ASR 输入录音。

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
