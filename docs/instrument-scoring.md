# 给谱器乐评分

历史基线为 `score-to-instrument-yourmt3-coverage-v1`，两种路线的候选 WAV 都经同一转录器和音质模型评分。当前通用 `--task score_to_instrument` 使用早期的严格 F1 65、音高与起音 F1 20、aesthetic 15，并按单声部和多声部等权。与历史表对齐时采用以下五项及分母。[当前 CLI 算式](../evaluation/generation/score_to_instrument.py)

| 证据 | 批次版本 | 分值 |
| --- | --- | --- |
| 严格音符 F1、音高与起音 F1、目标乐器召回率 | YourMT3+ `YPTF.MoE+Multi (noPS)`，checkpoint SHA-256 `ae38e415c79efd5592dcb9b658cdb99ddb11d4c4e1eaa364cab04a052473fc25` | 三个原值分别乘 20、15、15 |
| 制作质量 PQ、悦耳度 CE | Facebook AudioBox Aesthetics，权重修订 `9b1dd8e5df9af7216e836a98974fe3b82c56ded6` | 各将原值按 `clip((x−1)/9, 0, 1)` 映射后乘 30、20 |

在 YourMT3+ 环境运行以下命令。`jobs.json` 为 JSON 数组，每项含原始 `id`、可读取的 `audio` 路径、该 WAV 的 `audio_sha256`。worker 校验 checkpoint 并保存模型配置和转录文件。配置中的 `instrument_predictions` 指向转录输出目录，`instrument_backend` 填 `YourMT3+ YPTF.MoE+Multi (noPS)`。[Worker 和模型路径约定](../evaluation/yourmt3_worker.py)

```bash
"$YOURMT3_PYTHON" -I evaluation/yourmt3_worker.py --source "$YOURMT3_SOURCE" \
  --model-dir "$YOURMT3_MODELS" --jobs jobs.json --out transcriptions
```

在评测环境，调用 `audio.instruments(wav)` 读取与 WAV 哈希对应的转录，再调用 `adherence_evidence(case["input"]["notes"], predicted)`。从结果读取 `instrument_note_f1.f1`、`pitch_onset_f1.f1`、`instrument_coverage.recall`。音质取 `audio.aesthetic(wav)` 的原始 `pq` 和 `ce`。批次对 50 个逐题总分取均值，已确认的无效输出按 0 分保留，另报有效数 / 50。[音符匹配与覆盖率](../evaluation/instrument_scoring.py) · [算子配置](evaluation-operators.md)

用配置好的 `AudioScorers` 对一条成功候选复算时，可按下例保留五项证据。转录和音质都使用这条候选归档的最终 `wav`。

```python
from evaluation.instrument_scoring import adherence_evidence

predicted = audio.instruments(wav)
evidence = adherence_evidence(case["input"]["notes"], predicted)
beauty = audio.aesthetic(wav)
components = {
    "pq": 30 * min(1, max(0, (beauty["pq"] - 1) / 9)),
    "ce": 20 * min(1, max(0, (beauty["ce"] - 1) / 9)),
    "strict": 20 * evidence["instrument_note_f1"]["f1"],
    "pitch_onset": 15 * evidence["pitch_onset_f1"]["f1"],
    "coverage": 15 * evidence["instrument_coverage"]["recall"],
}
score = sum(components.values())
```
