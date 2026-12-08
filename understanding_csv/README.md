# 音频理解评测

六项理解任务使用同一套音频编码流程。输入为 16 kHz 单声道 PCM16 WAV。编码器用 1,024 点 Hann 窗与 4 ms 帧移计算单边 STFT，在频率和时间上平均功率，再转换成以满幅正弦为参照的整数 dB。无表头 CSV 的 64 行按频率从低到高排列，列每 40 ms 向前推进，数值范围为 −80 至 0 dB。Prompt 解释转换过程、坐标和任务输出格式。 [编码源文件](scripts/render_pilot_spectrograms.py) · [Prompt 源文件](scripts/build_model_requests.py)

定稿包含 318 条用例，语音问答的 68 段录音按 34 个 A/B 组保存。数据卡列出随仓库提供的 WAV 和来源。 [数据卡](dataset/README.md) · [用例清单](dataset/cases.jsonl) · [发布音频清单](dataset/bundled_cases.jsonl) · [配对索引](dataset/speech_qa_pairs.csv)

## 从 WAV 到模型请求

在仓库根目录进入本目录并安装依赖。命令为随附录音生成频谱和请求，调用示例选取一条英文语音转写。可重复使用 `--case-id` 选择多条。

```bash
cd understanding_csv
python -m pip install -r requirements.txt

python scripts/render_pilot_spectrograms.py \
  --cases dataset/bundled_cases.jsonl --audio-root dataset --out rendered
python scripts/build_model_requests.py \
  --cases dataset/bundled_cases.jsonl --artifacts rendered/artifacts.jsonl \
  --representation text --prompt-style transform --out runs/requests.jsonl
python scripts/prepare_nuwa_jobs.py \
  --requests runs/requests.jsonl --case-id ASR-029 \
  --model gpt-5.6-sol --key-slot 1 --reasoning-effort low \
  --out runs/jobs.jsonl
```

`runs/jobs.jsonl` 中的 `system_text` 和 `user_text` 是提交的消息。运行脚本时在终端按提示输入两行 NUWA 凭据，输入会隐藏。无交互环境通过 `NUWA_API_KEY_1`、`NUWA_API_KEY_2` 注入凭据。 `--key-slot` 对应所用凭据编号。 [调用源文件](scripts/run_nuwa_pilot.py)

```bash
python scripts/run_nuwa_pilot.py --jobs runs/jobs.jsonl --out runs/results.jsonl --workers 1
python scripts/score_prompt_pilot.py \
  --cases dataset/cases.jsonl --results runs/results.jsonl --out runs/scores
```

## 复测

新版在 NUWA 上用 GPT-5.6 Sol 和 DeepSeek V4 Flash 完成了 46 个请求条件，共发出 48 次调用。按已成功返回有效答案的最大输入量乘 1.5，建议预留 **94,077 个输入 token**。预算说明记录了 30 秒音频对应的矩阵大小。 [Token 预算](TOKEN_BUDGET.md) · [复测计划](retest/plan.json) · [请求状态](retest/transport.json) · [评分汇总](retest/summary.json)
