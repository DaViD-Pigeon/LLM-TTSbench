# SVS 歌声合成评分

协议 `svs-ce-singmos-rosvot-essentia-gender-v3` 评估按给定歌词和单声部乐谱演唱的独唱。每条总分为生成质量 50 分加指令遵循 50 分。下表中的 `clip` 将数值限制在 0 到 1。

| 维度 | 满分 | 逐条计算 |
| --- | ---: | --- |
| 悦耳度 | 25 | AudioBox Aesthetics 的 CE，得分为 `25 × clip((CE − 1) / 9)` |
| 歌声自然度 | 25 | SingMOS-Pro，得分为 `25 × clip((MOS − 1) / 4)` |
| 歌词 | 20 | Whisper large-v3 只读取歌声与语言，得分为 `20 × max(0, 1 − CER)`。中英文均按字符计算，忽略标点、空格和大小写，中文统一为简体。 |
| 旋律 | 20 | ROSVOT 从波形转录音符及起止时间。每 10 ms 检查目标谱上有音符的帧，唱对同一 MIDI 音高计为命中。得分为 `20 × 命中数 / 目标有音符帧数`。 |
| 男声或女声听感 | 10 | 用 Essentia 的 Discogs-EffNet 和预训练二分类头，对各时间窗的男声、女声概率取均值。最大概率类别匹配题面得 10 分，预测不符或有效有声帧少于 20 帧得 0 分。 |

这五项直接从候选音频、目标歌词和乐谱计算。歌声类别指合成指令指定的听感。任务总分先在中英文各自取句均分，再对两种语言等权平均。

## 题单

`voice_gender` 可取 `female` 或 `male`。以往带 `voice_part` 的题单自动将 soprano 和 alto 映射为女声，将 tenor 和 bass 映射为男声。两个字段同时存在时必须一致。两个字段都缺失的历史样例沿用早期评分，单独汇总。

```jsonl
{"id":"sing-en-la","task":"svs","input":{"language":"en","lyrics":"La","notes":[{"pitch":64,"onset":0.1,"offset":0.9,"lyric":"La"}],"voice_gender":"female"}}
```

## 安装和配置

批次使用 Whisper large-v3 修订 `06f233fe06e710322aca913c1bc4249a0d71fce1` 计算两种语言的歌词 CER，Essentia 版本为 `2.1b6.dev1389`，分类器为 `gender-discogs-effnet-1`。音质评分使用本地 [AudioBox 快照](https://huggingface.co/facebook/audiobox-aesthetics/tree/9b1dd8e5df9af7216e836a98974fe3b82c56ded6)。其余三个评分器的源码、模型和文件名见下方配置说明。

安装 `python -m pip install -e '.[evaluation,svs]'`。将模型路径写入 `scorers.json`，相对路径以配置文件所在目录为准。以下示例假定配置文件位于项目根目录。

```json
{
  "whisper": "weights/whisper-large-v3",
  "aesthetics_checkpoint": "weights/audiobox-aesthetics",
  "svs_singmos_repo": "weights/SingMOS",
  "svs_singmos_weights": "weights/singmos-pro.pth",
  "svs_singmos_cache": "weights/s3prl-cache",
  "svs_rosvot_repo": "weights/rosvot",
  "svs_rosvot_python": "weights/rosvot-env/bin/python",
  "svs_gender_essentia": "weights/essentia-gender"
}
```

- Whisper 和 AudioBox 使用 Hugging Face 格式的完整本地模型目录。AudioBox 目录包含 `config.json` 和 `model.safetensors`。[Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) · [AudioBox Aesthetics](https://huggingface.co/facebook/audiobox-aesthetics)
- SingMOS 使用作者的 `v1.1.2` 代码和 `singmos_pro` 权重，配置中的 `svs_singmos_weights` 指向该权重文件。在 `svs_singmos_cache` 中将 S3PRL 上游文件保存为 `70a1c0d7bd4d235fe73bc359f70cc91a165d2405f6608fb01c504b8ba1244ac6.wav2vec_vox_new.pt`。加载器会校验代码、上游文件和预测头的 SHA-256。[SingMOS 源码](https://github.com/South-Twilight/SingMOS/tree/v1.1.2) · [预测头](https://github.com/South-Twilight/SingMOS/releases/tag/ckpt_v3) · [S3PRL 权重](https://huggingface.co/s3prl/converted_ckpts/blob/main/wav2vec_vox_new.pt)
- ROSVOT 使用提交 `3c8332bf43adae35f6e4d64971862f2f6139b310`。在该检出中应用本仓库的 `evaluation/rosvot-inference.patch`，按作者说明解压 `checkpoints.zip` 到检出的根目录，在单独的 Python 环境安装推理依赖。补丁支持 CPU，并导出 MIDI 量化前的音符时间。运行时校验推理入口和三个模型的权重。[ROSVOT 代码与权重说明](https://github.com/RickyL-2000/ROSVOT/tree/3c8332bf43adae35f6e4d64971862f2f6139b310)
- Essentia 需要 `discogs-effnet-bsdynamic-1.onnx` 和 `gender-discogs-effnet-1.onnx` 两个文件，放在配置指定的同一目录下。评分器启动时校验二者的 SHA-256，并使用 CPU 推理。[作者的分类头说明](https://essentia.upf.edu/models/classification-heads/gender/gender-discogs-effnet-1.json) · [固定版本的两个 ONNX 文件](https://huggingface.co/spaces/aaatmy/essentia-music-tagger/tree/177ec3a6d2f71f96a1783785cb24a13a846dba51/models)

## 运行

```sh
python -m evaluation cases.jsonl --task svs --run-dir runs/my-model \
  --config scorers.json --out runs/my-model/svs-scores.json
```

报告的 `tasks.svs.cases` 提供每条的 `scoring_protocol`、五个分项、转写、音高命中证据和歌声类别概率。静音或生成失败的样本计零分。模型权重或渲染产物缺失的样本列在 `pending`。
