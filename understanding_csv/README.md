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

正式评分协议为 `understanding-fixed-v1`。同事接入新模型请按下方快速开始操作；完整公式、有效输出和缺失样本规则见[六任务正式评分协议](../docs/understanding-scoring.md)。

## 架构

| 模块 | 职责 |
| --- | --- |
| [`render_pilot_spectrograms.py`](scripts/render_pilot_spectrograms.py) | 校验 WAV 格式和 SHA-256，导出整数 CSV、灰度 PNG 与频谱坐标。 |
| [`prepare_dataset_spectrograms.py`](scripts/prepare_dataset_spectrograms.py) | 批量生成发布产物，把相对路径与校验和写回两份题单和索引；`--verify-only` 核验已下载的数据。 |
| [`build_model_requests.py`](scripts/build_model_requests.py) | 根据任务组装系统消息、频谱说明、题目和输出格式。评分真值留在清单中。 |
| [`run_model.py`](scripts/run_model.py) | 通用 Chat Completions / Ferry / Codex 调用，配置端点与模型，校验响应并断点续跑。 |
| [`codex_tool_policy.py`](scripts/codex_tool_policy.py) | 核验 Codex 完整工具日志，允许已验证的空资源查询，其他外部辅助无效。 |
| [`score_prompt_pilot.py`](scripts/score_prompt_pilot.py) | 校验 JSON 答案，读取真值，输出逐条和分任务指标。 |

数据流从 JSONL 题单开始。发布时由编码器读取 WAV，生成频谱文件及其索引；调用时请求构造器直接加载 manifest 指定的 CSV/PNG 并核验 SHA-256，把模型可见的题面和频谱写入待调用清单。调用完成后，结果 JSONL 可用于离线评分。全语音问答的情境、题目和选项随录音输入。

## 频谱编码与 Prompt

编码器读取 16 kHz 单声道 PCM16 WAV。对边界补零后，用 1,024 点 Hann 窗与 64 样本帧移计算单边 STFT，得到 513 个非负频率格。文本模式每 8 个频率格和 10 帧平均功率，再以满幅正弦为参照转为 dB，裁到 −80 至 0 dB 并取整。末频带包含 8 kHz，末时间块使用剩余帧。

CSV 共 64 行，频率由低到高，行起点相隔 125 Hz，列起点相隔 40 ms。例如，零起始索引 `matrix[4][25]` 对应约 500–625 Hz 和 1.000–1.040 秒。图像模式发送原始分辨率灰度 PNG，纵向由下往上每格 15.625 Hz，横向每帧 4 ms。

PNG 从未池化的 STFT 直接生成，固定高度 513 像素，宽度为 `ceil(样本数 / 64)`；10 秒录音为 2500 × 513。黑色为 −80 dB，白色为 0 dB，采用 8-bit 灰度，约 0.314 dB/级，无坐标轴、文字或自动对比度调整。CSV 为 `64 × ceil(STFT 帧数 / 10)`，无表头，整数值 −80 至 0。PNG 保留了比 CSV 更多的时频信息，定位为高分辨率视觉参考，不作为等信息量的模态对照；模型供应商可能另行缩放图像，调用时应记录实际图像处理配置。

正式理解评测统一使用 `transform`，CLI 和 Python 构造函数也默认采用这一版。它随请求提供编码流程、坐标、dB 范围与任务的 JSON 输出格式。其他风格仅保留用于显式选择的消融或历史复现：`explained` 另附读谱提示，`minimal` 只有基础输入说明和任务要求，`axes` 加入坐标说明，`timing` 增加时序要求且只适用于声事件检测或音乐转录。[Prompt 源文件](scripts/build_model_requests.py)

文本输入直接使用 CSV 的内容：读取 UTF-8 文件，核验可用的 SHA-256、矩阵形状及整数 dB 范围，再按逗号和换行序列化，拼入 `user_text`。调用端将完整 `user_text` 作为 Chat Completions 的 `messages` 中 user 消息的字符串 `content` 发送，顺序为频谱说明、CSV 数值、任务指令和 JSON 输出格式。CSV 数值本身占用输入 token；请求不发送 CSV 文件附件或路径供模型读取。

## 快速开始：接入自己的模型

建议 Python 3.11+。从 GitHub clone 后，在仓库根目录执行以下命令。凭据由环境注入，命令与结果文件不保存密钥。先用 `--case-id` 做链路检查，再用独立输出目录跑完整任务；正式任务分要求完整样本。

```bash
git clone https://github.com/DaViD-Pigeon/LLM-TTSbench.git
cd LLM-TTSbench
python -m pip install -r understanding_csv/requirements.txt

# TASK 可换为 asr / speech_qa / event_classification /
# event_detection / audio_qa / music_transcription
TASK=event_classification
DATA_ROOT=/tmp/code2audio
hf download hwprojectteam/Code2Audio_TestSet --repo-type dataset \
  --include "$TASK/manifest.jsonl" --include "$TASK/spectrograms/**" \
  --local-dir "$DATA_ROOT"

python understanding_csv/scripts/build_model_requests.py \
  --cases "$DATA_ROOT/$TASK/manifest.jsonl" --asset-root "$DATA_ROOT" \
  --representation text --prompt-style transform \
  --out "runs/my-model/$TASK/text-requests.jsonl"

# MODEL_ID、CHAT_BASE_URL、CHAT_API_KEY 由运行环境设置；例如方舟的
# CHAT_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
python understanding_csv/scripts/run_model.py \
  --requests "runs/my-model/$TASK/text-requests.jsonl" \
  --model "$MODEL_ID" --provider chat --base-url "$CHAT_BASE_URL" \
  --api-key-env CHAT_API_KEY --reasoning-effort high --max-tokens 65536 \
  --workers 3 --out "runs/my-model/$TASK/text"

python understanding_csv/scripts/score_prompt_pilot.py \
  --cases "$DATA_ROOT/$TASK/manifest.jsonl" \
  --results "runs/my-model/$TASK/text/results.jsonl" \
  --out "runs/my-model/$TASK/text/scores"
```

`hf` CLI 可通过 `python -m pip install huggingface_hub` 安装。HF `id` 会自动转换为 `case_id`，资产路径相对于 HF 仓库根目录。构造请求与评分均不需要 WAV。如果使用 GitHub 自带清单，将 `--cases` 换成 `understanding_csv/dataset/cases.jsonl`，省略 `--asset-root` 即可；该清单含全部318条，构造器会组装全部六任务。需要单任务时优先使用对应的 HF manifest。

PNG 路线将构造器的 `--representation text` 改为 `image`，请求文件及输出目录另起名称，例如 `image-requests.jsonl`、`image/`。通用 runner 默认传 `detail=high`。CSV和PNG分别运行、分别计分，不能把相同ID的两路请求放进同一个运行目录。评分时可用 `--results text/results.jsonl image/results.jsonl` 合并不同表示。

### Ferry 与 Codex

Ferry 必须已经在本机启动并提供目标型号。模型 ID 使用网关实际接受的精确标识，不能静默替换型号。

```bash
python understanding_csv/scripts/run_model.py \
  --requests "runs/my-model/$TASK/text-requests.jsonl" \
  --model "$FERRY_MODEL_ID" --provider ferry \
  --out "runs/my-model/$TASK/ferry-text"
```

默认 Ferry 地址为 `http://127.0.0.1:8790/v1`，也可显式传 `--base-url`。保存原始 SSE，最终答案移除已知网关排队前缀。需要认证的非本机网关通过 `--api-key-env` 指定密钥变量。

Codex 使用已有 ChatGPT 登录，先运行 `codex login`，并确认 CLI 支持所选模型及所用隔离参数。请求在临时空目录中执行，关闭工具能力、历史记忆和外部项目指令；回传完整事件日志供审计。

```bash
python understanding_csv/scripts/run_model.py \
  --requests "runs/my-model/$TASK/image-requests.jsonl" \
  --model "$CODEX_MODEL_ID" --provider codex \
  --workers 3 --out "runs/my-model/$TASK/codex-image"
```

Codex 不接受 `--base-url`；不继承 OpenAI API 覆盖参数，图像处理使用 CLI 默认值。65,536 token 为事后上限检查。只有完整日志证实为空资源目录查询的工具调用可计入有效输出；其他或无法核验的工具调用无效，最终文本及日志保留。

### 参数与运行方式

| 参数 | 默认值与用途 |
| --- | --- |
| `--reasoning-effort` | `high`；端点不支持时可显式 `omit`，报告中需说明协议差异。 |
| `--max-tokens` | `65536`；Codex 为事后校验，其他通道为请求参数。 |
| `--token-limit-field` | `max_tokens`；部分端点需显式选择 `max_completion_tokens`。 |
| `--returned-model` | 默认等于请求模型；仅用于声明同一模型的实际返回别名。 |
| `--image-detail` | `high`；可显式设 `auto` / `low` / `default`，Codex固定CLI默认。 |
| `--workers` | `3`；改变并发不改变已存档请求。 |
| `--case-id` | 可重复，选择链路测试样本；完整任务不要使用该参数。 |
| `--timeout` | Chat 2400秒、Ferry读流120秒、Codex1800秒；Ferry整体排队上限默认4小时。 |
| `--attempts` | Chat最多4次，Ferry/Codex最多3次；仅传输失败重试。 |

重复运行同一命令会跳过所有已有最终回执，包括终态错误；请求与配置哈希不一致则拒绝复用目录。更换模型、端点、预算或输入文件时使用新目录。CLI不会因为低准确率或JSON格式错误自动重采样。各模型可独立运行下一任务，无需等待其他模型；同一模型按任务顺序推进即可。正在运行的历史批次使用冻结脚本，不受公共入口更新影响。

## 结果与正式计分

```text
runs/my-model/<task>/text/
  protocol.json              # 端点、精确模型、预算、表示和请求哈希
  jobs.jsonl                 # 完整提交内容，不含GT
  results.jsonl              # 供离线评分的最终回复，每个ID一条
  cases/<id-hash>/
    job.json
    attempts/001/            # 请求、原始HTTP/SSE或Codex事件、传输错误
    response.json            # 原子保存的最终回执，断点续跑依据
  scores/
    case_scores.jsonl
    summary.json
```

在 `summary.json` 中查看 `groups[].tasks[task].task_score`（0–100）、`complete`、`valid_output_rate` 与 `unrecorded_case_ids`。只有完整50条（语音QA为68条）及规定的语言/题型/配对构成齐全时，才发布正式任务分；部分结果的 `task_score=null`。其他 `metrics` 字段是分维度诊断，不应把局部样本指标当作正式成绩。

| 任务 | 正式任务分 |
| --- | --- |
| ASR | 50 × [max(0,1−英文语料WER) + max(0,1−中文语料CER)]；不计算中文WER。 |
| 语音 QA | 100 × 34个A/B对的全对率，同时报告单条准确率。 |
| 声音分类 | 100 × 十类召回率的算术平均，同时报告整体准确率。 |
| SED | 100 × 事件级语料微F1；起点200ms，终点max(200ms,参考时长20%)。 |
| 场景 QA | 100 × 判断题27条、单词短答16条、全语音选择题7条的三组等权准确率。 |
| 音乐转录 | 100 × 音高+起音语料F1；起音50ms，另报含止音、单/双声部。 |

无效回复保留在固定分母，SED/音乐按空预测处理；完整JSON中的有效空事件列表允许用于无目标片段。GT只作为文本、标签或时序参考，不参与音质归一化。具体答案格式、匹配约束和工具规则见[正式协议](../docs/understanding-scoring.md)。

```bash
python -m unittest discover -s understanding_csv/tests -v
```

原 `prepare_nuwa_jobs.py`、`run_nuwa_pilot.py` 作为历史复现入口保留，其默认预算和响应校验不代表当前正式协议。新模型请使用 `run_model.py`。只有更新输入数据或复现编码时才运行 `prepare_dataset_spectrograms.py`；`--verify-only` 可核验GitHub自带的WAV/CSV/PNG资产。

## 历史复测与 Token 预算

GPT-5.6 Sol 和 DeepSeek V4 Flash 在新版 CSV 上共完成 46 个请求条件，经 48 次调用取得 46 条格式有效的答案。对照包含旧样本复跑、新样本与语音问答静音条件。 [复测计划](retest/plan.json) · [调用状态](retest/transport.json) · [评分汇总](retest/summary.json)

成功请求的最高输入用量为 62,718 token，按 1.5 倍预留 **94,077 个输入 token**。峰值样本时长约 19.4 秒。30 秒音频为 64 × 750 的整数矩阵，这一时长的网关用量尚未实测。 [预算说明](TOKEN_BUDGET.md) · [逐请求用量](retest/token_usage.json)
