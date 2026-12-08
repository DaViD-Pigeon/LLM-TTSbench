# TTA 环境声评分

与既有双路实验对比时使用 `tta-pq-pam-clap-anyaudio-30b-v1`。每题满分 100，按发布清单 `rubric` 中冻结的声源和细节要求计分。当前公开的通用 `python -m evaluation --task tta` 实现早期 CLAP 70、aesthetic 30、按数据集等权的汇总。下面是使用公开算子重算正式批次的方法。[正式清单](../manifests/tta.jsonl) · [当前 CLI 算式](../evaluation/generation/tta.py)

| 项目 | 批次使用的模型或配置 | 分数 |
| --- | --- | --- |
| 制作质量 PQ | Facebook AudioBox Aesthetics，权重 `9b1dd8e5df9af7216e836a98974fe3b82c56ded6`，包版本 0.0.4 | `30 × clip((PQ−1)/9, 0, 1)` |
| 声音质量 PAM | PAM 官方实现，Microsoft MS-CLAP 修订 `c47d441165daa21986ead0850660917636a81775` 的 `CLAP_weights_2023.pth`，44.1 kHz、7 秒窗口 | `20 × PAM` |
| 音文匹配 | `laion/clap-htsat-unfused`，归档配置修订 `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a`，使用题目整句 caption | `15 × clip((cosine−L)/(H−L), 0, 1)` |
| 声源与细节 | `cucl2/AnyAudio-Judge-30B` SFT，修订 `7fd66d33d978dfc48105e16cab3893580b0899a6`，BF16，logits 模式 | 各问句 `points × p_yes` 相加，共 35 分 |

校准集来自独立 ESC-50 的 100 段音频。冻结锚点为错配均值 `L=0.0856389563716948`、正确配对均值 `H=0.5929807433485985`。原批使用 Torch/Torchaudio 2.8.0、Transformers 4.57.6、Accelerate 1.16.0、torchlibrosa 0.1.0。归档环境里的 LAION-CLAP 主权重 `pytorch_model.bin` SHA-256 为 `1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb`。[配置字段与安装](evaluation-operators.md) · [算子实现](../evaluation/audio_judge.py)

对每个有效 WAV，从 `case["rubric"]["adherence"]` 取第一项 CLAP 的 `operator.caption`，余下各项保留原序、原 `question` 和 `points`。第一问的 `dimension` 为「目标声源」，其余为「事件细节」。用 `AudioScorers.aesthetic(wav)["pq"]`、`pam.score(wav)`、`clap(wav, caption)` 和 `audio_judge.probabilities(wav, questions)` 得到四组原值。核对 Judge 项权重和为 35，并保存逐问概率及音频哈希。原批完整 50 题按 public 0.8、private 0.2 汇总，确定的无效输出计零，缺测项保留待补。

以下示例计算一条有效候选的四个分项。`audio` 为已按上表配置的 `AudioScorers`，`wav` 为归档 WAV，`case` 来自正式清单。

```python
clap, *checks = case["rubric"]["adherence"]
questions = [{"dimension": "目标声源" if q["key"] == "source" else "事件细节",
              "question": q["question"]} for q in checks]
probabilities = audio.audio_judge.probabilities(wav, questions)
cosine = audio.clap(wav, clap["operator"]["caption"])
low, high = 0.0856389563716948, 0.5929807433485985
pq = audio.aesthetic(wav)["pq"]
components = {
    "pq": 30 * min(1, max(0, (pq - 1) / 9)),
    "pam": 20 * audio.pam.score(wav),
    "clap": 15 * min(1, max(0, (cosine - low) / (high - low))),
    "judge": sum(q["points"] * p for q, p in zip(checks, probabilities, strict=True)),
}
score = sum(components.values())
```
