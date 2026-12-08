# 补跑一个生成实验

从当前仓库根目录运行以下命令。下面以 MusicGen 的一条频谱结果为例。用同一个模型目录、渲染器和题号贯穿调用、归档和评分。文末的表给出其余五个任务的评分入口。

## 调用模型并取得第一段 WAV

使用 Python 3.11 或以上的虚拟环境。准备好兼容 Chat Completions 的端点，将请求的模型 ID、带 API 版本的 URL 和访问令牌分别放入 `MODEL_ID`、`CHAT_BASE_URL` 和 `CHAT_API_KEY`。历史模型清单和每条路由的预算见[模型调用](model-calls.md)。

```bash
python -m pip install -e .
MANIFEST=manifests/text_to_music.jsonl
MODEL_NAME=my-model
CASE_ID='public#instrumental#001'
RUNS_ROOT=runs

python -m model_clients request "$MANIFEST" --model "$MODEL_ID" --case-id "$CASE_ID"
python -m model_clients run "$MANIFEST" --model "$MODEL_ID" --model-name "$MODEL_NAME" \
  --base-url "$CHAT_BASE_URL" --api-key-env CHAT_API_KEY \
  --renderer griffin-lim --runs-root "$RUNS_ROOT" --case-id "$CASE_ID"
```

预览会打印实际请求。第二条命令收到回复后执行 `draw()` 并渲染。在 `$RUNS_ROOT/$MODEL_NAME/text_to_music/griffin-lim/$CASE_ID/` 查看 `response.json` 的 `status`。成功时可试听 `audio.wav`，也可核对 `drawing.py`、`request.json`、`output.txt` 和 `render.json` 中的 WAV 哈希。

比较原生路线时，用该路线的提示重新调用一次模型。取得原始代码和最终 WAV 后，以同一个 `MODEL_NAME` 登记到相应渲染器目录。例如下列输入由 MIDI 调用和 FluidSynth 导出产生。三种渲染器的参数、命令和产物见[渲染配置](rendering.md)。

```bash
python -m model_clients.archive "$MANIFEST" --model "$MODEL_NAME" --renderer midi \
  --runs-root "$RUNS_ROOT" --case-id "$CASE_ID" --code candidate.py --audio rendered.wav
```

外部调用方另存原始请求、回复、实际使用的模型 ID 和渲染参数。`archive` 登记的是源码、WAV 和校验回执。内置频谱与外部渲染的评分目录结构相同。

## 用同一条 WAV 离线评分

MusicGen 先对候选 WAV 计算 MuQ、三个正式问句的裁判概率及 PQ/CE。把测量 JSON 的路径填入评分配置，例如 `{"music_measurements":"measurements.json"}`；该相对路径以配置文件所在目录为准。测量文件的字段和权重版本见 [MusicGen 评分](music-scoring.md)。首次测量要准备对应模型和环境，已有完整测量时可以直接复算。

```bash
python -m evaluation "$MANIFEST" --model "$MODEL_NAME" --renderer griffin-lim \
  --runs-root "$RUNS_ROOT" --case-id "$CASE_ID" --config music-scorers.json \
  --out reports/music-griffin-lim-one.json
```

在 `tasks.text_to_music.cases[0]` 核对 `id`、`case_id`、`protocol`、六个 `components` 和 `score`。若条目在 `pending`，先看其中的 `status` 和 `error`。对照 MIDI 时把 `--renderer` 改成 `midi`，使用对应 WAV 的测量，并另取报告名。需要 GT 的任务用 `--data-root` 指向已下载的 HF 数据集根目录。[正式数据集](https://huggingface.co/datasets/hwprojectteam/Code2Audio_TestSet)

## 扩至整批，检查结果

沿用单条跑通的命令，生成和评测两边都去掉 `--case-id`，为整批报告另取文件名。按任务查看 `tasks.<内部任务名>.n`、`cases`、`pending`、`score` 及各项有效样本数。六份正式清单各有 50 条。单题报告的顶层 `overall` 可为空；有分组覆盖要求的任务即使单题成功，也可能只有逐题分。比较实验时同时交付每条路线的有效音频数、总题数和采用的聚合口径。

| 现象 | 处理 |
| --- | --- |
| `transport_error` | 核对端点、模型回传 ID 和错误信息，恢复后重跑原命令。已有成功回执会校验并复用。 |
| `invalid_output` | 在回执中查截断、工具调用或渲染错误。终态无效输出按该任务规则计分，重跑相同命令会复用回执。 |
| `missing`、`missing_artifact` | 核对两端的 runs 根目录、模型目录、渲染器、题号及回执对应的文件。 |
| `scorer_unavailable` 或缺少听审 | 读取报告中的具体原因，补齐权重、对应 WAV 的测量或听审记录后，仅重跑评分。 |
| 请求或文件哈希冲突 | 核对原请求与产物。改模型参数、提示或同名渲染器的实现时，另用一个 `--runs-root` 保存新实验。 |

归档交给下一位同事时附上 Git 提交、HF 修订、完整命令、候选归档位置、评分配置及测量文件位置、JSON 报告。报告自带 `manifest_sha256`、`scorer_config_sha256` 和软件包版本。模型权重修订、原生引擎版本、SoundFont 或 orchestra 哈希也应随实际实验记录。

## 各任务评分入口

| 正式任务目录 | 报告中的任务名 | 接手时使用的说明 |
| --- | --- | --- |
| `basic_tts` | `tts` | `python -m evaluation.tts`，字准与三项音质。[模型及配置](basic-tts-scoring.md) |
| `instruct_tts` | `instruct_tts` | `python -m evaluation.instruct_tts`，含 APS 和 DeEAR。[模型及听审](instruct-tts-scoring.md) |
| `singing` | `svs` | `python -m evaluation`，正式题单含目标声线。[五项测量与配置](svs-scoring.md) |
| `text_to_music` | `text_to_music` | `python -m evaluation` 读取已绑定候选 WAV 的测量。[六项计分与缓存](music-scoring.md) |
| `score_to_instrument` | `score_to_instrument` | YourMT3+ 基线使用单独转录和五项汇总。通用 CLI 实现早期三项公式。[两种口径与复算](instrument-scoring.md) |
| `tta` | `tta` | 正式批次需要四组算子和固定 CLAP 锚点。通用 CLI 实现早期两项公式。[算子、锚点与复算](tta-scoring.md) |
