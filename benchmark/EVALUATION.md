# Model Integration and Evaluation Protocol

English · [简体中文](#模型接入与评测协议)

This document explains the data interface, scoring, and resuming runs. The main README covers environment setup, data acquisition, and UniFE commands. The metrics guide defines the metrics and scoring model configurations. [Main README](README.md) · [Metrics guide](METRICS.md)

## Protocol and Test Scope

All tasks evaluate full utterances offline at 16 kHz. PLC scores reported here apply to this protocol. The official real-time track and native 48 kHz performance use different settings.

| Scope | Dataset ID | Condition | Entries per condition | Reference target |
| --- | --- | --- | --- | --- |
| Main | `libri2mix` | `mix_single` | 3,000 | s1 |
| Main | `libri2mix` | `mix_clean`, `mix_both` | 3,000 | s1 for TSE with fixed enrollment |
| Main | `ears_wham` | `denoise` | 886 | clean |
| Main | `ears_reverb` | `dereverb` | 886 | clean |
| Main | `plc22` | `plc` | 966 | CleanReference |
| Main | `plc24` | `plc` | 800 | val_clean |
| Main | `md` | `denoising`, `dereverberation`, `interference`, `bandwidth_limitation`, `clipping`, `packet_loss`, `combined` | 125 | Targets from the MD manifest. Reverberation and combined distortions use the early response up to 5 ms after the target speech peak. |
| Optional | `wham` | `mix_single`, `mix_clean`, `mix_both` | 3,000 | s1. The last two conditions evaluate TSE. |
| Optional | `whamr` | `denoise_dereverb`, `dereverb` | 3,000 | s1_anechoic |
| Optional | `whamr` | `mix_clean_reverb`, `mix_both_reverb` | 3,000 | s1_anechoic for TSE with fixed enrollment |

- `main` covers six datasets, 14 conditions, and 13,413 entries, including MD. It can be run without WSJ0.
- `all` adds WHAM and WHAMR, for eight datasets, 21 conditions, and 34,413 entries. These extensions require a WSJ0 license.
- `--datasets md` selects the 875 MD entries. All are restoration tasks and run without enrollment.

PLC 2024 uses the 800 samples with paired references. For WHAMR, `denoise_dereverb` reads `mix_single_reverb/`, and `dereverb` reads `s1_reverb/`. The manifest defines the evaluation scope, pairs, and sample languages. [pairs.csv](dataset/metadata/pairs.csv)

## Installation and Data Locations

Install the pinned dependencies and use the download guide for evaluation audio and scoring models. Follow the dataset acquisition guide for the remaining datasets. [Environment setup](README.md#environment-setup) · [Downloads](README.md#download-evaluation-audio-and-scoring-weights) · [Dataset acquisition](README.md#dataset-acquisition)

By default, the scripts use `dataset/`. Use a JSON file to override individual dataset locations. Omitted keys use the default location.

```json
{
  "plc22": "/path/to/PLC2022",
  "plc24": "/path/to/PLC2024",
  "md": "/path/to/MultiDistortion_evalset/data"
}
```

Save this file as `work/data_roots.json` and pass `--roots work/data_roots.json` to the preparation command. Resolve relative paths from the configuration file's directory. For MD, point to the generated `data/` directory. For the other datasets, point to their dataset directories. For the official Libri2Mix, WHAM, and WHAMR layouts, the root can point to `wav16k/min/`. The scripts support the `test/` and `tt/` prefixes.

## 1. Prepare Fixed Model Inputs

```bash
python evaluation/evaluate.py prepare \
  --datasets main --work-dir work/main
```

| Output | Contents |
| --- | --- |
| `inputs.jsonl` | Model-facing input paths, tasks, languages, lengths, enrollment paths, and output paths. Scoring reference paths are kept in the scoring manifest. |
| `audio/` | 16 kHz mono float32 WAV inputs |
| `enrollment/` | Fixed five-second, 16 kHz PCM16 TSE references |
| `scoring.jsonl`, `preparation.json` | Reference locations, data protocol, and content checks |

Preparation leaves the source audio intact. It converts PLC 2024 inputs and references to 16 kHz using the same `scipy.signal.resample_poly` settings, a ratio of 1/3, `window=('kaiser', 5.0)`, and `padtype='constant'`. The other datasets use the existing 16 kHz audio. The manifest's `num_samples` defines the expected length.

By default, Libri2Mix uses the fixed enrollment audio distributed on Hugging Face. To rebuild it from LibriSpeech, pass `--enrollment-mode rebuild --librispeech-root /path/to/LibriSpeech`. Use `--enroll-dir` during preparation to use another copy of the same enrollment audio. In either case, the fixed CSV defines the expected PCM16 values. WHAM and WHAMR reconstruct fixed enrollment from data the user has licensed. [Enrollment manifests](dataset/metadata/enrollment/README.md)

To select a trial subset, run:

```bash
python evaluation/evaluate.py prepare \
  --datasets main --limit-per-dataset 10 --work-dir work/trial
```

`--limit-per-dataset N` selects N entries per dataset in round-robin order across conditions. The example selects 60 entries. `--limit N` selects the first N entries per condition. Use one limit per run. Add `--conditions` to select particular conditions, for example `--datasets libri2mix --conditions mix_clean mix_both`. Reports label subsets, limited runs, and runs with a subset of metrics as trials.

## 2. Run Model Inference

Save outputs under `output/wav/<model_name>/<output_relpath>`. Each output must be a 16 kHz mono WAV with finite samples and exactly `num_samples` samples. Models can resample, window, or compensate for fixed algorithmic delay internally. Restore the original input timeline before saving, since scoring uses the output as provided. TSE uses the enrollment listed in the manifest. The scoring stage uses reference audio.

### Use the Data Interface and Runner

Copy `adapter_example.py` to `my_adapter.py`, load the model once, and implement `enhance(item)`. Use `load_model_input(item)` to read the waveform and fixed enrollment. Return a one-dimensional float32 NumPy waveform with the input length. The example passes the input through as a baseline. Replace that step with your model call. [Adapter example](scripts/adapter_example.py) · [Input loader](scripts/model_data.py)

```bash
python evaluation/evaluate.py run \
  --work-dir work/main --adapter my_adapter:enhance \
  --model-id my_model_v1 --output-dir output/wav/my_model
```

Use `--model-id` to identify the weights and inference configuration. The runner exposes the selected device, for example from `--device cuda:0`, to the adapter through `BENCHMARK_DEVICE`. Use that value to choose the device.

### Run Inference Independently

Read `inputs.jsonl` line by line. Load `input_path` and, for TSE, `enrollment_path`. Save each output under its `output_relpath`. Each line has the following form.

```json
{
  "id": "libri2mix/mix_clean/example.wav",
  "dataset": "libri2mix",
  "condition": "mix_clean",
  "language": "en",
  "task": "tse",
  "input_path": "/path/to/work/main/audio/libri2mix/mix_clean/example.wav",
  "sample_rate": 16000,
  "num_samples": 80000,
  "output_relpath": "Libri2Mix/mix_clean/example.wav",
  "enrollment_path": "/path/to/work/main/enrollment/libri2mix/example.wav"
}
```

Use the IDs, lengths, and paths in the generated manifest. For tasks other than TSE, `enrollment_path` is null. [Example Python loop](README.md#method-2-run-inference-yourself-and-follow-the-output-layout)

The identity baseline checks the input and output pipeline.

```bash
python evaluation/evaluate.py identity \
  --work-dir work/main --output-dir output/wav/identity
```

## 3. Independent Scoring

```bash
python evaluation/evaluate.py score \
  --work-dir work/main --output-dir output/wav/my_model \
  --report-dir output/reports/my_model --workers 4 --device cuda:0
```

The default computes all nine metrics. Reports combine ASR scores in a single WER/CER column. Counts N, S, D, and I are accumulated by word for English and by character for Chinese, then aggregated as `Σ(S+D+I) / ΣN`. Whisper large-v3 transcribes the clean reference to generate reference text. Use `--metrics wer` for ASR or `--metrics core` to check the basic metrics.

Use `--device cpu` for CPU scoring or `--devices cuda:0 cuda:1` for multiple GPUs. `--workers` sets how many processes compute basic metrics per device. Neural scoring models are loaded one at a time. The scorer reads `evaluation/models/models.json` by default. Download the scoring models first. Use `--model-config` to specify another configuration. [Scoring model downloads](README.md#download-scoring-models)

| Result file | Contents |
| --- | --- |
| `report.md` | Trial or full evaluation status, elapsed time, failure count, and metrics by task and condition. ASR results share a WER/CER column. |
| `summary.json` | Structured metrics, protocol, model, and environment details. `scoring_complete` indicates whether scoring has finished. `main_complete` indicates whether all nine main evaluation metrics are complete and valid. |
| `per_file.csv`, `per_file.jsonl` | Per-file metrics, WER/CER type and counts, input baseline, and failure details |
| `metric_details.jsonl` | ASR transcripts, phonemes, and other metric details |
| `progress.sqlite3` | Recorded progress for resuming. Multi-device logs are in `logs/`, and shard results are in `shards/`. |

PESQ computation failures receive a score of 1, and LPS receives a score of 0 when the reference phoneme sequence is empty. These reasons are recorded in `metric_fallbacks`. Other errors retain a failure flag. [Metric definitions](METRICS.md)

### Resuming, Reference Cache, and Report Status

To resume an interrupted stage, add `--resume` to that stage's original command and keep its work, output, report, and progress files. Resume with the same manifests, code, model, dependencies, configuration, and number of shards. Use new directories for a changed configuration. Successful entries are checked before reuse. Missing, corrupted, and failed entries are processed again.

Clean reference transcripts, phonemes, and speaker embeddings are shared through `work/cache/references.sqlite3`. The cache distinguishes the audio content, model, language, decoding process, and numerics so other systems can reuse matching entries. In independent scoring, change the cache location with `--reference-cache PATH` or disable it with `--no-reference-cache`. Deleting the cache causes the next run to recompute reference features. The generated audio stays in the output directory.

Preparation, inference, and scoring run independently. To recompute metrics for the same input manifest and predictions, use a new report directory. Independent scoring reports cover scoring time. The UniFE pipeline example reports the time for the whole pipeline. Reports show the run scope and completion status separately. `scoring_complete=true` means the current scoring run has finished. When publishing a comparison, include model and weight versions, inference settings, the evaluation scope, and any overlap with training data.

---

# 模型接入与评测协议

本文件说明数据接口、评分和续跑规则。环境准备、数据获取及 UniFE 命令见
[主 README](README_ZH.md)，指标公式与模型配置见 [METRICS.md](METRICS.md)。

## 协议与测试范围

所有任务按 16 kHz、完整语句离线评测；PLC 不代表官方实时赛道或原生 48 kHz 表现。

| 范围 | 数据集 ID | 条件 | 每条件条数 | 参考目标 |
| --- | --- | --- | --- | --- |
| 主评测 | `libri2mix` | `mix_single` | 3000 | s1 |
| 主评测 | `libri2mix` | `mix_clean`、`mix_both` | 3000 | s1，固定 enrollment 的 TSE |
| 主评测 | `ears_wham` | `denoise` | 886 | clean |
| 主评测 | `ears_reverb` | `dereverb` | 886 | clean |
| 主评测 | `plc22` | `plc` | 966 | CleanReference |
| 主评测 | `plc24` | `plc` | 800 | val_clean |
| 主评测 | `md` | `denoising`、`dereverberation`、`interference`、`bandwidth_limitation`、`clipping`、`packet_loss`、`combined` | 125 | MD 数据集清单中的目标；混响及联合失真为目标语音峰后 5 ms 的早期响应 |
| 可选 | `wham` | `mix_single`、`mix_clean`、`mix_both` | 3000 | s1；后两项为 TSE |
| 可选 | `whamr` | `denoise_dereverb`、`dereverb` | 3000 | s1_anechoic |
| 可选 | `whamr` | `mix_clean_reverb`、`mix_both_reverb` | 3000 | s1_anechoic，固定 enrollment 的 TSE |

- `main`：六套数据、十四个条件，共 13413 条，包含 MD 数据集，不需要 WSJ0。
- `all`：增加 WHAM/WHAMR，共八套数据、二十一个条件、34413 条，需自行取得 WSJ0 授权。
- `--datasets md`：仅评测 MD 数据集的 875 条；全部为恢复任务，不需要 enrollment。

PLC 2024 只使用 800 条有参考的配对样本。WHAMR 的 `denoise_dereverb`、`dereverb`
分别读取 `mix_single_reverb/`、`s1_reverb/`。
评测范围、配对及语言以 [pairs.csv](dataset/metadata/pairs.csv) 为准。

## 安装与数据位置

先按[环境准备](README_ZH.md#环境准备)安装固定依赖，再按[下载说明](README_ZH.md#下载评测音频与评分权重)从 Hugging Face 获取评测音频，并运行脚本下载评分模型。其余数据按[数据集获取](README_ZH.md#数据集获取)准备。
默认使用 `dataset/`。外部数据通过 JSON 配置覆盖，未列出的数据集仍使用默认位置：

```json
{
  "plc22": "/path/to/PLC2022",
  "plc24": "/path/to/PLC2024",
  "md": "/path/to/MultiDistortion_evalset/data"
}
```

将文件保存为 `work/data_roots.json`，在准备命令添加 `--roots work/data_roots.json`。
相对路径以该配置文件目录为基准。`md` 指向构建后的 `data/`，其他数据根指向对应数据集目录。
使用 Libri2Mix/WHAM/WHAMR 官方布局时，数据根可指向 `wav16k/min/`，支持 `test/`、`tt/` 前缀。

## 1. 准备固定模型输入

```bash
python evaluation/evaluate.py prepare \
  --datasets main --work-dir work/main
```

生成：

| 文件或目录 | 用途 |
| --- | --- |
| `inputs.jsonl` | 模型输入接口：路径、任务、语言、长度、enrollment 和输出相对路径，不含评分参考路径 |
| `audio/` | 16 kHz、单声道 float32 WAV 输入 |
| `enrollment/` | 固定 5 秒、16 kHz、PCM16 的 TSE 参考语音 |
| `scoring.jsonl`、`preparation.json` | 评分参考定位、数据协议与内容校验信息 |

原始数据保持不变。PLC 2024 的输入和参考以相同的 `scipy.signal.resample_poly`
规则转换到 16 kHz：比例 1/3，`window=('kaiser', 5.0)`、`padtype='constant'`。
其余数据读取既有 16 kHz 版本；长度以清单的 `num_samples` 为准。

Libri2Mix 默认使用从 Hugging Face 下载的固定 enroll，无需另行下载 LibriSpeech。独立重建时使用
`--enrollment-mode rebuild --librispeech-root /path/to/LibriSpeech`；提供自定义的相同 enroll
副本时使用 `--enroll-dir`。两种来源均按 [固定 CSV](dataset/metadata/enrollment/README.md)
核验 PCM16 采样值。WHAM/WHAMR 从用户已授权的数据中恢复固定 enroll。

选取试跑子集：

```bash
python evaluation/evaluate.py prepare \
  --datasets main --limit-per-dataset 10 --work-dir work/trial
```

`--limit-per-dataset N` 在每套数据中按条件轮流选取，共 N 条；上例为 60 条。
`--limit N` 则取每个条件的前 N 条，两种限制互斥。
`--conditions` 可进一步选择条件，例如 `--datasets libri2mix --conditions mix_clean mix_both`。
子集、限量或部分指标运行均在报告中标为“试跑”。

## 2. 模型推理

输出统一保存到 `output/wav/<模型名>/<output_relpath>`。
音频必须为 16 kHz、单声道 WAV，采样值有限，长度严格等于 `num_samples`。
模型可内部重采样、分窗或补偿固定算法延迟，最终须恢复输入时间轴；评分端不修正输出。
TSE 使用清单指定的 enrollment，参考音频仅供评分。

### 使用数据接口和运行器

复制 [adapter_example.py](scripts/adapter_example.py) 为 `my_adapter.py`，加载一次模型并实现
`enhance(item)`。使用 [load_model_input(item)](scripts/model_data.py) 获取波形和固定 enrollment，
返回与输入等长的一维 float32 NumPy 波形。示例默认返回原输入，需要替换为真实模型调用。

```bash
python evaluation/evaluate.py run \
  --work-dir work/main --adapter my_adapter:enhance \
  --model-id my_model_v1 --output-dir output/wav/my_model
```

`--model-id` 应标识权重与推理配置。通过 `--device cuda:0` 提供给适配器的设备信息
位于环境变量 `BENCHMARK_DEVICE`；模型需据此选择设备。

### 自行推理

逐行读取 `inputs.jsonl`，使用 `input_path`，TSE 另读 `enrollment_path`，
按 `output_relpath` 保存输出。每行格式示例：

```json
{
  "id": "libri2mix/mix_clean/example.wav",
  "dataset": "libri2mix",
  "condition": "mix_clean",
  "language": "en",
  "task": "tse",
  "input_path": "/path/to/work/main/audio/libri2mix/mix_clean/example.wav",
  "sample_rate": 16000,
  "num_samples": 80000,
  "output_relpath": "Libri2Mix/mix_clean/example.wav",
  "enrollment_path": "/path/to/work/main/enrollment/libri2mix/example.wav"
}
```

实际 ID、长度和路径以生成清单为准。非 TSE 的 `enrollment_path` 为 null。
可直接使用 [README 中的 Python 循环](README_ZH.md#方式-2自行推理按目录和命名规范保存)。
验证输入和保存流程的旁路基线为：

```bash
python evaluation/evaluate.py identity \
  --work-dir work/main --output-dir output/wav/identity
```

## 3. 独立评分

```bash
python evaluation/evaluate.py score \
  --work-dir work/main --output-dir output/wav/my_model \
  --report-dir output/reports/my_model --workers 4 --device cuda:0
```

默认计算全部九类指标；ASR 统一展示为 WER/CER，英文按词、中文按字累计 N、S、D、I，
按 `Σ(S+D+I) / ΣN` 汇总，参考均为 clean 的 Whisper large-v3 转写。
只计算 ASR 使用 `--metrics wer`；基础指标调试使用 `--metrics core`。
CPU 使用 `--device cpu`；多 GPU 使用 `--devices cuda:0 cuda:1`。
`--workers` 为每个设备的基础指标进程数，深度模型逐项加载。
评分器默认读取 `evaluation/models/models.json`。先按[下载说明](README_ZH.md#下载评分模型)运行脚本准备本地评分模型，也可用 `--model-config` 指定其他配置。

| 结果文件 | 内容 |
| --- | --- |
| `report.md` | 试跑/完整评测、完成状态、耗时、失败数量及各任务/条件指标；ASR 统一为 WER/CER 一列 |
| `summary.json` | 结构化指标、协议、模型和环境信息；`scoring_complete` 表示是否结束，`main_complete` 表示主评测九类指标是否完整有效 |
| `per_file.csv`、`per_file.jsonl` | 逐条指标、WER/CER 类型与计数、输入基线及失败原因 |
| `metric_details.jsonl` | ASR 文本、音素及其他指标明细 |
| `progress.sqlite3` | 续跑进度；多设备日志在 `logs/`、分片结果在 `shards/` |

PESQ 计算失败按 1 分、LPS 空参考按 0 分计入，原因记录在 `metric_fallbacks`；
其他异常保留失败标记，详见 [指标定义](METRICS.md)。

### 续跑、参考缓存与报告状态

中断后在该步骤原命令添加 `--resume`，保留工作目录、输出、报告及进度文件。
同一步骤的清单、代码、模型、依赖、配置和分片数必须一致；改变配置时使用新目录。
成功条目会校验并复用，缺失、损坏或失败条目重新处理。

clean 的转写、音素和说话人向量共享缓存在 `work/cache/references.sqlite3`，
按内容、模型、语言、解码流程和数值设置区分，供其他系统复用。
独立评分可用 `--reference-cache PATH` 改位置或用 `--no-reference-cache` 禁用；
删除缓存只会使下次重新计算参考，不影响已有推理音频。

准备、推理和评分可独立启动。输入清单和推理输出不变时，可在新报告目录中重新计算指标，
独立评分报告统计评分耗时，UniFE 串联示例统计完整流程耗时。
报告分别显示运行范围和完成状态；`scoring_complete=true` 表示本轮评分已结束。
发布比较结果时同时提供模型/权重版本、推理设置、评测范围及训练数据重合说明。
