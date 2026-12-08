# 被测模型与调用配置

内置客户端支持兼容 Chat Completions 的 HTTP 端点。`--base-url` 填到 API 版本，例如以 `/v1` 结尾，客户端会拼接 `/chat/completions`。`--api-key-env` 传环境变量名。`--model` 发给提供方，`--model-name` 指定归档用的单层目录名。有部署别名时，用 `--expected-model` 指定预期回传 ID。默认流式接收；仅支持普通 JSON 的端点可加 `--no-stream`。[客户端实现](../model_clients/chat.py)

## 六任务基线使用的模型

2026-12-07 至 12-08 的六任务基线包含以下 11 个模型。表中采用成绩表的展示名。接入时由端点维护方提供当前模型 ID，记录到实验回执，并选择固定的本地模型目录名。

| 模型系列 | 成绩表中的名称 |
| --- | --- |
| GPT | GPT 6.2 Astra、GPT 6.2 Sol、GPT 6.1 Terra、GPT 6 Luna |
| GLM | GLM 5.4、GLM 5.3 Flash |
| DeepSeek | DeepSeek V4.1 Flash、DeepSeek V4 Pro |
| Kimi | Kimi K3.1 Pro |
| Seed | Seed 2.1 Pro、Seed 2.1 Lite |

记录实际请求模型、响应中的模型名、实际发送的预算以及服务返回的用量。部署名称随端点变化。服务未暴露底层 checkpoint 修订时，在记录中注明可核实到的模型名称及调用日期。

## 提示与输出预算

六种任务各有生成提示。频谱调用只读取公开输入字段并附上频谱网格约束。历史双路实验对同一题分开请求频谱代码和原生合成代码；保留两份独立的模型回答。[频谱提示模板](../prompts/generation/)

| 设置 | 仓库 CLI | 历史双路批次 |
| --- | --- | --- |
| 推理档位 | 显式加 `--reasoning-effort high` 才会发送该字段 | 在支持的路由请求 High，按实际回执记录 |
| 输出预算 | 生成请求的 `max_tokens` 为 16,384；当前 CLI 未提供预算参数 | 基础 TTS 初轮 16,384，部分截断项按 65,536 补跑。后续五任务的目标为 65,536。客户端只提供用量回执时，单独标注实际用量 |
| 渲染目标 | `model_clients run` 支持 `griffin-lim` | 原生 Csound、MIDI 使用外部调用和渲染，再登记到统一目录 |

需要严格对齐 65,536 预算时，使用认可该限额的提供方客户端，保存实际发送的 `max_tokens` 或 `max_completion_tokens`、实际推理档位、`finish_reason` 与用量。仅以部署别名和 High 档位不足以确定输出预算。对接新模型的预览、单条运行及断点续跑命令见[实验指南](experiment-guide.md)。
