# MusicGen 固定评分口径

MusicGen 按 v2 计分，满分 100 分。

| 部分 | 指标 | 分值 |
|---|---|---:|
| 质量 | AudioBox PQ | 30 |
| 质量 | AudioBox CE | 20 |
| 遵循 | MuQ-MuLan 音文相似度 | 20 |
| 遵循 | 不含 vocal | 5 |
| 遵循 | 乐器种类是否匹配 | 15 |
| 遵循 | 乐曲风格是否匹配 | 10 |

三类 checklist 始终固定。问题中的目标乐器、风格由 instruct 提取，在听候选音频或查看裁判结果之前冻结。裁判使用公开 SFT 版 AnyAudio-Judge-30B，revision `7fd66d33d978dfc48105e16cab3893580b0899a6`。

例如：无可辨认人声；能听到钢琴、小提琴、木琴这三类乐器；是否为悲伤且富有旋律的音乐。乐器项要求所有明确指定的种类都出现，未声明排他时不因额外乐器扣分。乐器种类不等同于演奏人数或声部计数；三项之外的结构细节不另加分。原题未指定乐器时保留原题，乐器项询问是否能听到乐器或电子音色演奏，种类不限，由 Judge 按 15 分评分。风格目标采用题面明确的流派、情绪或音乐特征。

当前版本的分数映射是实现选择，并非用户指定的校准公式：MuQ 为 `20 * clip(raw_cosine, 0, 1)`；三项 Judge 分别为 `5 * p_yes`、`15 * p_yes` 和 `10 * p_yes`，其中 `p_yes` 来自官方 yes/no logits 算法。另报 `p_yes >= 0.5` 的二值结果。原始 cosine、逐项分数和运行版本全部保留。此映射未经独立人工校准，不能把软分解释为真实通过概率；未来调整映射需要另开协议版本，不能按本批 GT 相除或调参。

PQ、CE 沿用固定 1–10 量程线性换算，与 GT 无关。运行失败或缺少任何一项时保留待测，不以剩余项目重分配权重。正式 50 题的三个裁判问句见 [MusicGen 清单](../manifests/text_to_music.jsonl)，计分公式见 [评分实现](../evaluation/music_scoring.py)。

使用 `music_measurements` 配置离线测量文件。评分器校验裁判版本、WAV SHA-256、描述以及题单提供的三个问句。同一音频、题面、维度和问句可复用 v1 的逐项原始概率。正式清单中变更的问句必须重新交给裁判。仅在三项概率均相同时，逐题总分的变化为 `5 × (p_乐器 − p_无人声)`。缺失测量保留待测，归档的无效生成计零。历史 CLAP 公式可通过 `music_protocol: legacy-clap` 重放。

## 为新 WAV 准备测量文件

本协议修订为 `music-adherence-muq20-fixed3-20261208-v2`。MuQ-MuLan-large 联合权重为 `2e01c796b71dca71b45251384c04cd7b237c9020`，音频塔配置为 `0562a57814f6f8bbd9fdea0a25921a2fce1a841a`，XLM-R 配置与 tokenizer 为 `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`。AudioBox PQ/CE 使用发布快照 `9b1dd8e5df9af7216e836a98974fe3b82c56ded6`。MusicGen 的 30B SFT 裁判用 FP32、Torch 2.8.0、Transformers 4.57.6。MuQ 使用 `muq==0.1.0`、Transformers 4.53.2，两个推理环境分别安装。[MuQ 权重](https://huggingface.co/OpenMuQ/MuQ-MuLan-large/tree/2e01c796b71dca71b45251384c04cd7b237c9020) · [AudioBox 权重](https://huggingface.co/facebook/audiobox-aesthetics/tree/9b1dd8e5df9af7216e836a98974fe3b82c56ded6) · [算子安装](evaluation-operators.md)

1. 从 `load_manifest` 得到当前 case。取 `case["input"]["description"]`，按 `no_vocal`、`instruments`、`style` 顺序取正式 `rubric.adherence` 中对应的三个完整对象。
2. 对最终 WAV 计算 SHA-256。用完整 description 计算 `audio.muq.cosine(wav, description)`，用 `audio.aesthetic(wav)` 读取 PQ 和 CE。另在 Judge 环境显式配置 `judge_dtype="float32"`；按历史跑法逐问调用 `audio.audio_judge.probabilities(wav, [q])[0]`，用 `q["key"]` 保存每个原始概率。
3. 在下列结构中写入真实读数。每个 `(id, sha256)` 一行记录，`rows` 是 JSON 数组，`id` 取 manifest 原始 ID。可把多条音频合并到一个文件。评分配置的 `music_measurements` 指向该文件，再运行[离线评分命令](experiment-guide.md#用同一条-wav-离线评分)。

```python
from evaluation.music_scoring import JUDGE_MODEL, JUDGE_REVISION, VERSION

row = dict(id=case["id"], sha256=wav_sha256, description=description,
           questions=questions, muq_cosine=cosine, probabilities=probabilities,
           pq=pq, ce=ce)
measurements = dict(protocol={"version": VERSION}, judge_model=JUDGE_MODEL,
                    judge_revision=JUDGE_REVISION, rows=[row])
```
