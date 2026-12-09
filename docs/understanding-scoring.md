# 理解任务正式评测协议

版本：`understanding-fixed-v1`。适用于 2026-12-09 发布的六项任务、318 条样本。代码入口为 [`score_prompt_pilot.py`](../understanding_csv/scripts/score_prompt_pilot.py)，同事运行新模型的步骤见[使用指南](../understanding_csv/README.md)。脚本保留原文件名兼容既有调用，正式结果使用每项任务的 `task_score`。

## 输入与调用

统一使用 `transform` Prompt，不给模型 GT、原始 WAV、来源信息或 A/B 配对关系。题目要求的文本问题和候选项由请求构造器提供；7 条全语音选择题的文本题干、选项虽存在于审计清单中，但不进入模型输入。请求独立，不共享历史对话。

CSV 是完整整数 dB 矩阵文本，64 频带、40 ms 步长。PNG 是未池化的 513 频率格、4 ms 步长灰度频谱。PNG 包含更多声学信息，两路分别报告，不能视为等信息量对照。输入资产使用已有 SHA-256 核验，不重新归一化或转换编码。

正式基准参数为 `reasoning_effort=high`、输出预算 65,536 token。Chat Completions 默认发送 `max_tokens=65536`；端点要求 `max_completion_tokens` 时显式选择并记录。方舟 PNG 使用 `detail=high`，Codex 使用 CLI 默认图像预处理。模型不支持某参数时，明确记录配置差异；不能静默回退模型、推理档位或输入模态。

通用 runner 支持 `chat`、`ferry`、`codex`。Chat Completions 校验实际返回的模型 ID、`finish_reason=stop`、无工具调用或拒绝，归档原始响应和用量。端点别名可通过 `--returned-model` 明确声明，不把不同模型视为同一版本。Ferry 的排队前缀仅从最终答案移除，原始 SSE 保留。Codex 记录精确 `--model` 参数，但 CLI 不独立回传底层 checkpoint 标识；65,536 为回传输出用量的事后校验，不是请求端强制上限。

原正式批次的七款非 GPT 模型使用方舟；GPT Astra/Sol CSV 使用 Ferry，Terra/Luna CSV 和四款 GPT PNG 使用 Codex。对新模型可选择自己的兼容端点，报告真实通道。模型按自己的任务完成情况独立推进，未完成的模型不阻止其他模型继续。原批次允许四款 GPT 在语音 QA 未全部结束时提前进入分类；这只是调度策略，既有回复不重新采样。

## 有效输出与重试

答案必须是单个 JSON 对象，键和类型符合下表；不接受 Markdown 代码块、解释文字、重复 JSON 键、NaN 或无穷大。事件和音符的时间须满足 `0 <= start_s < end_s <= duration_s`。接口失败、截断、型号不符、格式错误或未获准工具辅助都保留并计错。

Codex 采用 `codex-no-external-evidence-v2`：仅允许经完整日志核验、返回空目录的 `list_mcp_resources` / `list_mcp_resource_templates`，并单独记录。非空结果、其他工具调用、无法核验的事件均无效。实际调用按完成事件去重，严格零工具率只用于附加审计，不替代有效输出率。

Chat Completions 连接错误、超时、408/429/5xx 最多累计尝试 4 次；Ferry/Codex 传输失败最多 3 次。格式或答案质量不触发重试。终态错误的回执在续跑时也跳过，原始尝试保留。中断的未完成请求可恢复。多通道补跑应保留逐条来源，只对未完成 ID 调用，并在合并结果时确保每个模型/输入/Prompt/ID 只有一条最终记录；评分器拒绝重复记录。当前普通 runner 不自动决定跨模型的 Astra 补跑时机。

## 六项任务与答案格式

| 任务 | 样本 | 答案 JSON | 正式任务分（0–100） |
| --- | ---: | --- | --- |
| `asr` | 50，英文 28 / 中文 22 | `{"text":"..."}` | `50 × [max(0,1−英文语料WER) + max(0,1−中文语料CER)]` |
| `speech_qa` | 68，34 个完整 A/B 对 | `{"choice":"A"}` 或 B | `100 × 两条均正确的配对数 / 34` |
| `event_classification` | 50，十类 | `{"class":"Cough"}` | `100 × 十类召回率的算术平均` |
| `event_detection` | 50 | `{"events":[{"class":"Dog","start_s":0.0,"end_s":1.0}]}` | `100 × 事件级语料微平均F1` |
| `audio_qa` | 50，27 / 16 / 7 | `{"answer":"yes"}`；全语音题 `{"choice":"A"}` | `100 × (判断题准确率 + 单词短答准确率 + 全语音选择题准确率) / 3` |
| `music_transcription` | 50，单声部25 / 双声部25 | `{"notes":[{"pitch_midi":60,"start_s":0.0,"end_s":1.0,"voice":"v1"}]}` | `100 × 音高加起音语料F1` |

ASR 与 TTS 共用 `speech-text-v1` 文本归一化，按语言累计替换、删除、插入和参考单位数后计算错误率；不平均句级错误率、不计算中文 WER。原始 WER/CER 可以超过 100%。空字符串是有效 JSON 答案，但按空转写计错。详见 [ASR 协议](asr-scoring.md)。

语音 QA 对内两题均正确才得分，同时报告单条准确率。各次调用看不到配对信息。分类必须输出题面十类候选标签之一，按每类参考数计算召回率，另报整体准确率。

SED 使用类别、起点、终点约束下的一对一最大匹配。起点容差 200 ms，终点容差 `max(200 ms, 参考时长 × 20%)`；重叠和重复事件分别计数。汇总全部片段 TP/FP/FN 后算 `2TP/(2TP+FP+FN)`，另报类别宏平均 F1、片段全对率。5 条无目标片段允许有效空列表；格式错误的空预测不能算作片段全对。

场景 QA 的判断题与单词短答采用 Unicode NFKC、casefold、标点和空白归一化后的精确匹配。4 条对话推断与3条直接提问合并为7条 `spoken_mcq`，按正确选项字母评分。三类等权；历史 `public_macro_accuracy` 仅是前两类的诊断值，不是正式任务分。

音乐匹配要求 MIDI 音高完全一致、起音偏差不超过 50 ms，音符一对一匹配。辅助报告含止音 F1，止音容差 `max(50 ms, 参考音符时长 × 20%)`，并分别报告单/双声部。voice 是非空字符串，用于格式校验，不参与匹配。预测音符只接受四个字段，GT 中的 instrument 等来源字段不属于模型输出。

## 完整性与结果文件

GitHub 清单使用 `case_id`，HF 使用 `id`，构造请求和评分均自动适配。HF 的资产路径相对于整个下载仓库，使用 `--asset-root` 指定；无需为了评分下载 WAV。`gt` 只供评分，不能拼进 Prompt。public/private 是已公开发布的评测划分，不表示 private 的答案受访问控制；正式 50/68 条结果使用完整 manifest，保留配对。

`summary.json` 按模型、表示和 Prompt 风格分组，每任务包含 `complete`、`task_score`、`expected_cases`、`manifest_cases`、`processed_cases`、`unrecorded_case_ids` 和 `valid_output_rate`。只有完整50/68条及要求的语言、题型或配对构成齐全，才给正式任务分。缺失回复或只选 public/private 子集时，正式分数为 `null`；已观测指标仍供诊断。已完成但无效的样本保留在固定分母中。

模型未提供某种输入能力时，该条件记为未评测，不用其他模态或模型替代。六项分别报告，不把未完成任务填成零分，也不通过 GT 音质分进行归一化。

## 离线验证

```bash
python -m unittest discover -s understanding_csv/tests -v
```

控制覆盖六任务满分/全错、HF ID 适配、缺失样本、成对计分、类别平衡、三组等权、时间一对一匹配、声部无关性，以及截断/型号/工具校验、断点续跑和传输重试。发布时另外用现有正式回复对比冻结评分器，复用结果不重新调用模型。
