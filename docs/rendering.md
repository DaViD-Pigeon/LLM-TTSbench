# 生成实验的渲染配置

同一题、同一被测模型的两条路线各取一次独立回答。输入输出的区别决定了应给模型哪份接口说明，以及评分器最终读取哪一段音频。

| 任务 | 通用频谱路线 | 原生路线 |
| --- | --- | --- |
| 基础 TTS、InstructTTS、歌声合成 | `griffin-lim` | `csound`，语音型三共振峰 FOF |
| TTA 环境声 | `griffin-lim` | Csound 通用事件，可用打击、摩擦与气流噪声 |
| 给谱器乐、MusicGen | `griffin-lim` | `midi`，mido + FluidSynth + 固定 SoundFont |

## Griffin–Lim

无参数 Python `draw()` 返回 `513 × T` 线性频率轴的幅度 dB 矩阵。配置名为 `spectrobench-v1`，16 kHz 单声道，FFT 1024 点、Hann 窗 400 点、帧移 64 点，取值 −80 至 0 dB。题面指定时长时，帧数为 `round(duration_s * 16000 / 64) + 1`。重建为 128 次迭代、动量 0.99、相位种子 0、幅度参考 100、公共增益 0.25，输出 PCM16 WAV。`model_clients run` 自动完成执行、渲染和回执写入。[参数](../llm_ttsbench/config.py) · [渲染入口](../utils/render.py)

## Csound

历史基线使用 Csound 6.18.1。语音和歌声使用固定三共振峰 FOF orchestra，关闭附加摩擦噪声。后续 TTA 使用 `csound-general` 提取器，默认启用打击、摩擦与气流噪声。仓库的 `native.orc` SHA-256 为 `892ebda268aa75b73168bdb2ae2d31b64ff2428a3a087416ea593065011d94ea`。混音读取模型的 `master_db`、`wet` 和 `rt60`，导出 48 kHz PCM16。[Orchestra](../examples/native_renderers/native.orc) · [混音与提取器配置](../examples/native_renderers/render_native.py)

仓库附带可以回放的 Csound 语音示例。先由调用端生成该接口要求的回答，保留 trial 目录里的 `output.txt` 和 `response.json`。随后按示例运行提取与渲染。下面假设 `csound.json` 中的 `csound` 指向本机可执行文件；运行后从 `listening/<id>/csound.wav` 取音频，用统一归档命令登记。TTA 的渲染入口通过 `probes.json` 中的 `id`、`task` 识别样例，为 `task=tta` 自动启用环境音配置。语音、歌声、环境声的提示应分别与实际使用的控制接口配套。[语音提示和 trial 格式](basic-tts-scoring.md#渲染路线) · [外部结果登记](experiment-guide.md)

```bash
python examples/native_renderers/extract.py --run runs/native-tts --engine csound
python examples/native_renderers/render_native.py --run runs/native-tts \
  --repo . --config csound.json --engine csound
```

### TTA 环境声

后续调用使用通用事件 Prompt 中的 TTA 声明，允许生成摩擦、风、雨、火焰、水声和材质冲击。乐器 35 提供带包络、带宽、中心频率扫描和幅度调制的白噪声与粉红噪声混合。乐器 36 提供扫频音调。模型按题面选择声源和时序，白噪声和粉红噪声种子分别固定为 0.5 和 347。[通用事件 Prompt](../examples/native_renderers/prompts/csound-general/prompt.txt) · [环境音乐器](../examples/tta_expansion/environment.orc)

在新运行目录中保存 `csound-general/trials/<id>/output.txt` 和相应调用回执，并用 `probes.json` 指明任务。

```json
[{"id": "friction-001", "task": "tta"}]
```

```bash
python examples/native_renderers/extract.py --run runs/native-tta --engine csound-general
python examples/native_renderers/render_native.py --run runs/native-tta \
  --repo . --config csound.json --engine csound-general
```

音频写入 `listening/<id>/csound-general.wav`。回执记录 `frication=true` 及完整 orchestra 的 SHA-256，配置变化会使渲染缓存失效。直接调用 Python 适配器时传入 `general=True, allow_impacts=True, allow_frication=True`。旧 TTA 程序里的事件 32 按原滤波噪声包络渲染，新的噪声层使用事件 35。

## MIDI + FluidSynth

两项器乐任务的模型接口为 Python `draw()` 返回 `mido.MidiFile`，包含 General MIDI 乐器、节拍和音符时间线。批次使用 mido 1.3.3，由外部执行器在隔离环境中运行候选并保存 `arrangement.mid`。仓库内置调用器只生成频谱；接入 MIDI 时需要自己的调用和执行脚本。

基线使用 FluidSynth 2.6.1、GeneralUser GS 2.0.3，音色库 SHA-256 为 `9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe`。下列命令导出 48 kHz、有符号 16 位 WAV，gain 0.5、混响开、chorus 关。[音色库固定修订](https://github.com/mrbumpy409/GeneralUser-GS/tree/684543d5e5efaef08d02be50dcda8d552478fa60)

```bash
fluidsynth -ni -T wav -O s16 -r 48000 -g 0.5 -R 1 -C 0 \
  -F fluidsynth.wav "$SOUNDFONT" arrangement.mid
```

按该题 `duration_s` 取前 `round(duration_s * 48000)` 帧并以 PCM16 保存为 `audio.wav`。批次会拒绝时长不足、静音或非有限波形。交接时保留产生 MIDI 的源代码、MIDI 文件、SoundFont 哈希和最终 WAV；交给评分器的是裁切后的 WAV。
