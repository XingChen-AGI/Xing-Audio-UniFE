# 语音恢复与目标说话人提取 Benchmark

简体中文 · [English](README.md) · [Hugging Face 数据集](https://huggingface.co/datasets/XingChen-AGI/Xing-Audio-UniFE_benchmark)

本 benchmark 面向语音降噪、语音恢复与目标说话人提取，提供固定测试输入、目标说话人参考语音和统一评分脚本，
支持在相同数据与指标口径下比较模型表现。

## 评测内容

- **语音降噪**：评估模型从带噪语音中去除背景噪声、恢复目标语音的能力。
- **语音恢复（SR）**：评估模型在混响、说话人干扰、带宽受限、削波、丢包及联合失真下的恢复能力。
- **目标说话人提取（TSE）**：给定固定的 5 秒目标说话人参考语音（enrollment），从多人混合语音中提取目标说话人，
  覆盖无噪、带噪及可选的混响条件。

评测采用以下九类指标：

| 评测维度 | 指标 | 方向 |
| --- | --- | --- |
| 可懂度与内容保持 | WER/CER；STOI；SpeechBERT-F1；LPS | WER/CER 越低越好，其余越高越好 |
| 感知质量 | PESQ-WB；DNSMOS OVRL；UTMOS | 越高越好 |
| 频谱失真 | LLR | 越低越好 |
| 说话人相似度 | Speaker-sim | 越高越好 |

**英文使用词错误率 WER，中文使用字符错误率 CER，报告中统一展示为 WER/CER。**
参考文本由 Whisper large-v3 对参考音频转写得到。指标定义与汇总方法见 [METRICS.md](METRICS.md)。

## 评测数据集

### 公开测试集

采用以下公开数据集的指定测试或验证分区。其中前五套用于主评测，WHAM 和 WHAMR 为可选扩展。
所有模型输入在评测准备阶段统一为 16 kHz、单声道。

| 数据集与分区 | 评测任务 | 评测条目数 | 获取方式 |
| --- | --- | --- | --- |
| Libri2Mix 16 kHz min test | 单说话人去噪、无噪及带噪 TSE | 9000（三个条件各 3000） | 从 Hugging Face 下载音频及固定 enrollment |
| EARS-WHAM v2 test | 去噪 | 886 | 从 Hugging Face 下载 16 kHz 输入与参考音频 |
| EARS-Reverb v2 test | 去混响 | 886 | 从 Hugging Face 下载 16 kHz 输入与参考音频 |
| PLC 2022 blind＋reference | 丢包恢复 | 966 | 提供官方下载与整理脚本 |
| PLC 2024 val v2 | 丢包恢复 | 800 对有参考的样本 | 提供官方下载与整理脚本 |
| WHAM 16 kHz min tt（可选） | 去噪、无噪及带噪 TSE | 9000（三个条件各 3000） | 提供官方配方与本地生成脚本，需自行取得 WSJ0 授权 |
| WHAMR 16 kHz min tt（可选） | 去混响、联合去噪去混响、混响条件下的 TSE | 12000（四个条件各 3000） | 同上，需自行取得 WSJ0 授权 |

Libri2Mix 和 EARS-WHAM 使用 WHAM 噪声，不含 WSJ0 语音；主评测无需 WSJ0 授权。
各数据集的下载链接、生成方法与目录要求见 [数据集获取](#数据集获取)。

### MultiDistortion（MD）数据集

除上述公开测试集外，我们基于公开语音数据集中录音质量较高的干净语音，构建了 **MultiDistortion（MD）数据集**，
用于在相同语音内容下比较模型对不同失真的恢复能力。
干净语音选自 **AIShell3、ABCS AC、EARS、VCTK 和 Libri2Mix S1**，每个来源 25 条，共 125 条，覆盖中文和英文。
每条语音分别生成 **加噪、混响、说话人干扰、限带、削波、丢包和联合失真** 七种条件，
共 **875 对输入与参考音频**；每条时长为 8～12 秒。

MD 数据集按语音恢复任务评测。固定语音、部分噪声和房间脉冲响应从 Hugging Face 下载，合成清单位于 GitHub。
构建脚本下载并处理 DEMAND、NoiseX92 噪声后，在本地生成完整测试集。
素材筛选与构建方法见 [MultiDistortion 数据集说明](dataset/MultiDistortion_evalset/README.md)。

**默认主评测（`main`）包含五套公开测试集与 MultiDistortion 数据集，共六套数据、十四个条件、13413 条输入。**
`all` 在此基础上加入 WHAM、WHAMR，具体范围见 [数据范围参数](#--datasets-main-与---datasets-all)。

使用流程为 **准备输入 → 模型推理 → 独立评分**。首次使用请先完成 [环境准备](#环境准备)，
按[下载说明](#下载评测音频与评分权重)准备评测音频和评分模型，然后在 `benchmark/` 下执行[评测步骤](#评测步骤)。
使用 UniFE 可直接参考 [分步示例](#unife-推理与独立评测)，其他模型按 [模型接入说明](#3-运行自己的模型) 接入。
详细接口见 [EVALUATION.md](EVALUATION.md)。

## 环境准备

以下使用 Linux、Conda 和 Python 3.12。Debian/Ubuntu 先安装下载、PESQ 编译和 LPS 所需系统依赖：

```bash
sudo apt-get update
sudo apt-get install -y build-essential curl espeak-ng libespeak-ng1
```

```bash
conda create -n unife-benchmark python=3.12 pip -y
conda activate unife-benchmark
python -m pip install --upgrade pip
python -m pip install torch==2.12.1+cu126 torchaudio==2.11.0+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-eval.txt
python -m pip check
```

使用上述固定版本的 PyTorch/torchaudio；GPU 运行需要支持 CUDA 12.6 的 NVIDIA 驱动，
CPU 运行选择 `--device cpu`。Hugging Face 上的 EARS 音频已为 16 kHz，评测无需安装其生成依赖；
自行重建数据的额外环境要求见 [数据集获取](#数据集获取)。
评分模型及配置位于 `evaluation/models/`，上游来源和许可见 [evaluation/README.md](evaluation/README.md)。

## 下载评测音频与评分权重

### 下载评分模型

完成环境准备后，在 `benchmark/` 目录下运行：

```bash
conda activate unife-benchmark
python evaluation/download_models.py
```

脚本从固定版本的上游下载六份评分权重、所需的模型配置和分词器，以及 UTMOS 源码，
并在 `evaluation/models/` 生成 `models.json`。此次下载需要联网，评分阶段只读取本地文件。
评分模型子目录不随 GitHub 仓库发布，下载不依赖下方的 `HF_AUDIO_REPO`。

### 下载评测音频

固定评测音频、目标说话人参考语音及 MultiDistortion 构建素材通过 Hugging Face 分发。[Xing-Audio-UniFE_benchmark 数据集][hf-audio]

[hf-audio]: https://huggingface.co/datasets/XingChen-AGI/Xing-Audio-UniFE_benchmark
[hf-audio-files]: https://huggingface.co/datasets/XingChen-AGI/Xing-Audio-UniFE_benchmark/tree/main

在包含 `inference.py` 的 `UniFE/` 目录执行以下命令。下载会保留 Hugging Face 上的路径，音频直接保存到 `benchmark/dataset/`。手动下载时也请保留相同的目录结构。[数据集文件列表][hf-audio-files]

```bash
conda activate unife-benchmark
HF_AUDIO_REPO='XingChen-AGI/Xing-Audio-UniFE_benchmark'
HF_AUDIO_ROOT='benchmark/dataset'

hf download "$HF_AUDIO_REPO" --repo-type dataset --local-dir . \
  --include "$HF_AUDIO_ROOT/Libri2Mix/*.wav" \
  --include "$HF_AUDIO_ROOT/EARS-WHAM/*.wav" \
  --include "$HF_AUDIO_ROOT/EARS-Reverb/*.wav" \
  --include "$HF_AUDIO_ROOT/MultiDistortion_evalset/materials/*.wav"
```

PLC 2022、PLC 2024 和可选的 WHAM、WHAMR 按[数据集获取](#数据集获取)另行准备。MultiDistortion 的最终评测音频仍须按下文在本地合成。

## 评测步骤

先进入 `benchmark/` 并激活环境：

```bash
cd /path/to/UniFE/benchmark
conda activate unife-benchmark
```

### 1. 补齐评测数据和评分模型

先按[下载说明](#下载评测音频与评分权重)准备固定测试音频，并运行脚本下载评分模型。

完整主评测还需要 PLC 2022 和 PLC 2024 数据。首次使用时下载并整理到对应数据目录：

```bash
python scripts/prepare_plc.py plc22
python scripts/prepare_plc.py plc24
```

MultiDistortion 数据集根据固定清单在本地合成。首次使用时，在独立环境中运行构建脚本：

```bash
conda create -n unife-md python=3.12 pip -y
conda activate unife-md
python -m pip install -r dataset/MultiDistortion_evalset/requirements.txt
python dataset/MultiDistortion_evalset/build.py --workers 8
conda activate unife-benchmark
```

构建脚本下载并处理 DEMAND、NoiseX92，结合从 Hugging Face 下载的素材生成 875 对音频，保存到
`dataset/MultiDistortion_evalset/data/`。已有原始噪声可按 [MD 数据集离线构建说明](dataset/MultiDistortion_evalset/README.md#已有原始噪声时离线构建) 复用。

数据已放在其他位置时，使用 `--roots work/data_roots.json` 指定数据根目录映射，
格式见 [数据位置说明](EVALUATION.md#安装与数据位置)。

下载后，Libri2Mix 的固定 5 秒 enrollment 位于 `dataset/Libri2Mix/enroll/`。
默认直接使用，不需要额外下载 LibriSpeech。希望独立复现时，可按下文
[两种 enrollment 方案](#libri2mix-test-min) 从 LibriSpeech test-clean 重建。

### 2. 生成固定输入清单

```bash
python evaluation/evaluate.py prepare \
  --work-dir work/main
```

默认准备六套主评测数据、十四个条件，共 13413 条输入，并按配置提供固定 enrollment。
`work/main/inputs.jsonl` 是交给模型的输入清单；参考音频由评分脚本单独读取。
首次运行或修改配置后使用新工作目录；同配置中断后添加 `--resume` 恢复。

#### `--datasets main` 与 `--datasets all`

`evaluation/evaluate.py prepare` 和 `scripts/run_unife_example.py` 使用相同的数据范围选项。
下表为不设置 `--limit`、`--limit-per-dataset` 或 `--conditions` 时的完整范围：

| 参数 | 包含的数据集 | 条件数 | 评测条目数 |
| --- | --- | --- | --- |
| `--datasets main`（默认） | Libri2Mix、EARS-WHAM v2、EARS-Reverb v2、PLC 2022 blind＋reference、PLC 2024 val、MD 数据集 | 14 | 13413 |
| `--datasets all` | `main` 的六套数据，加上 WHAM 和 WHAMR | 21 | 34413 |
| `--datasets wham whamr` | 只测 WHAM、WHAMR 两套可选扩展 | 7 | 21000 |

**`main` 不包含 WHAM、WHAMR，也不需要 WSJ0。** EARS-WHAM 和 WHAM 是不同的数据集；
Libri2Mix 的 `mix_single`、`mix_clean`、`mix_both` 三个条件均包含在 `main` 中。

使用 `all` 前须取得 **WSJ0 授权**，并按 [WHAM](#wham可选)、[WHAMR](#whamr可选) 小节准备数据。
MultiDistortion 数据集使用构建后的 `data/`；单独评测时选择 `--datasets md`。

每次运行生成独立报告，按任务和条件汇总指标。

### 3. 运行自己的模型

两种接入方式使用相同的输入清单、输出格式和评分脚本。

#### 统一的结果存放格式与评测要求

**推理音频统一保存到 `benchmark/output/wav/<模型名>/`。**
例如 UniFE 使用 `output/wav/UniFE/`；不同模型版本或运行配置使用不同目录名。
每条输出的完整路径为：

```text
output/wav/<模型名>/<inputs.jsonl 中该条记录的 output_relpath>
```

完整主评测的目录形式如下：

```text
output/wav/<模型名>/
├── Libri2Mix/
│   ├── mix_single/<输入文件名>.wav
│   ├── mix_clean/<输入文件名>.wav
│   └── mix_both/<输入文件名>.wav
├── EARS-WHAM/<说话人目录>/<含SNR后缀的输入文件名>.wav
├── EARS-Reverb/<说话人目录>/<输入文件名>.wav
├── PLC2022/<输入文件名>.wav
├── PLC2024/<输入文件名>.wav
└── MultiDistortion_evalset/<失真条件>/<输入文件名>.wav
```

按 `output_relpath` 保留文件名和子目录层级。
可选 WHAM/WHAMR 同样使用清单给出的 `WHAM/<条件>/...`、`WHAMR/<条件>/...` 相对路径。
评分时 `--output-dir` 指向整个模型目录，例如 `output/wav/UniFE`。

| 项目 | 要求 |
| --- | --- |
| 音频格式 | WAV、16 kHz、单声道，采样值有限，不包含 NaN/Inf；推荐 float32 WAV，PCM16 也可评分 |
| 音频长度 | 与对应清单的 `num_samples` 完全一致，保留完整语句 |
| 时间轴 | 从输入第零个采样点开始对应；评分端不移位、补零、截短或择优对齐 |
| 模型内部处理 | 可自行重采样、分块或补偿固定算法延迟，但最终恢复规定采样率、长度与时间轴，并记录处理方法 |
| TSE 目标 | 使用固定清单提供的 5 秒 enrollment，输出指定目标说话人；不重新挑选 enrollment，不用参考音频选择最佳输出 |
| 参考音频 | clean 仅用于评分 |
| 输出集合 | 输出 WAV 集合与本次输入清单逐条对应，每条记录保存一份结果 |
| 运行记录 | 记录模型与权重版本、推理参数、精度、随机种子及长度处理方式；不同设置使用新目录 |
| 评分环境 | 在固定评分环境中计算同一版本的九项指标 |

#### 方式 1：使用我们提供的数据接口和运行器

数据接口负责清单校验、输入与 enrollment 加载及结果保存。用户实现模型加载和单条推理即可。

先复制接口示例到 `benchmark/`：

```bash
cp scripts/adapter_example.py my_adapter.py
```

在模块中加载一次模型，实现 `enhance(item)`；[load_model_input(item)](scripts/model_data.py)
提供输入波形、固定 enrollment（非 TSE 为 `None`）、采样率及路径信息。
返回与输入等长、有限值的一维 float32 NumPy 波形；Tensor 先转为 CPU NumPy。
示例默认返回原输入，请替换为真实模型调用。模型环境需安装 `numpy scipy soundfile` 及自身依赖，然后执行：

```bash
python evaluation/evaluate.py run \
  --work-dir work/main \
  --adapter my_adapter:enhance \
  --model-id my_model_v1 \
  --output-dir output/wav/my_model
```

运行器逐条调用 `enhance(item)`，检查返回值后自动按 `output_relpath` 保存 FLOAT WAV。
模型接入实例见 [UniFE 示例](#unife-推理与独立评测)。

#### 方式 2：自行推理，按目录和命名规范保存

可以使用自己的批处理、分布式推理或其他框架，逐行读取 `work/main/inputs.jsonl`。
使用 `input_path` 加载输入，TSE 另外加载该条记录的 `enrollment_path`，
然后严格按统一规范保存输出。例如自己的 Python 推理循环可以使用：

```python
from pathlib import Path
import json
import numpy as np
import soundfile as sf
from scripts.model_data import load_model_input

output_root = Path("output/wav/my_model")
# 在此初始化自己的模型 model。
with open("work/main/inputs.jsonl", encoding="utf-8") as source:
    for line in source:
        item = json.loads(line)
        data = load_model_input(item)  # 也可以自行加载输入和 enrollment。
        result = model(data["waveform"], enrollment=data["enrollment"])
        # 若 result 为 Tensor，先转为 CPU float32 NumPy 数组。
        result = np.asarray(result, dtype=np.float32)
        if (result.ndim != 1 or len(result) != data["num_samples"]
                or not np.isfinite(result).all()):
            raise ValueError(f"无效模型输出：{item['id']}")
        destination = output_root / item["output_relpath"]
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sf.write(destination, result, data["sample_rate"], subtype="FLOAT")
```

上面的 `model(...)` 需替换为自己模型的真实调用，`enrollment=None` 表示非 TSE 任务。
完成后按下一节独立评分。

只想先检查输入和保存流程时，可运行旁路基线：

```bash
python evaluation/evaluate.py identity \
  --work-dir work/main --output-dir output/wav/identity
```

旁路基线将输入原样保存，可用于检查数据读取、保存和评分流程。评分时将 `--output-dir` 指向对应目录。

### 4. 计算评测指标

回到评分环境，执行：

```bash
conda activate unife-benchmark
python evaluation/evaluate.py score \
  --work-dir work/main \
  --output-dir output/wav/my_model \
  --report-dir output/reports/my_model \
  --workers 4 --device cpu
```

使用 GPU 评分时，将 `--device cpu` 改为 `--device cuda:0`；
多 GPU 可改为 `--devices cuda:0 cuda:1`，按固定清单分片并汇总。
首次评分使用新报告目录。默认计算上述九类指标。
ASR 参考为 Whisper large-v3 对 clean 的转写：**英文计算 WER，中文计算 CER，不进行中文分词**。
ASR 固定 FP32、seed=0、贪婪解码和确定性算法；复测时保持音频、权重、依赖及 GPU 型号一致。
报告统一展示 `WER/CER`：英文按词、中文按字累计 N、S、D、I，按 `Σ(S+D+I) / ΣN` 汇总。
`--metrics wer` 同时处理两种语言，详见 [METRICS.md](METRICS.md)。

结果位于 `output/reports/my_model/`：

- `report.md`：运行范围、完成状态、评分耗时、失败数量及各任务/条件的九项指标。
- `per_file.csv`：逐条指标及失败原因。
- `metric_details.jsonl`：转写、词/字符错误计数及其他明细。
- `summary.json`：结构化汇总；`scoring_complete=false` 表示尚未完成。

PESQ 计算失败按 1 分、LPS 空参考按 0 分计入，原因记录在 `metric_fallbacks`；其他指标异常保留失败标记。
中断后在原命令添加 `--resume`。更换模型、参数或评分配置时使用新目录；详细约束见 [EVALUATION.md](EVALUATION.md)。

## UniFE 推理与独立评测

示例分为 **准备输入 → 模型推理 → 指标评分** 三步，各步骤支持独立运行、选择 GPU 和续跑。

以下命令均从 `benchmark/` 运行。数据放在其他位置时，**只给准备命令**添加
`--roots work/data_roots.json`；格式见 [数据位置说明](EVALUATION.md#安装与数据位置)。

**1. 设置环境与路径。** 从 `UniFE/benchmark/` 运行时，UniFE 源码根目录是上一级目录。

```bash
conda activate unife-benchmark
RUN=UniFE_trial
UNIFE_ROOT=..
UNIFE_WEIGHTS="$UNIFE_ROOT/weights"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

`--unife-root` 指向包含 `unife/` 的源码根目录，`--weights` 指向 UniFE 推理权重目录。
请在启用离线模式前按 [UniFE 安装说明](../README_ZH.md#环境与安装)和[权重下载说明](../README_ZH.md#下载模型权重)准备推理环境和权重。

**2. 准备固定输入。** 首次建议每套主数据取 10 条，共 60 条完整音频：

```bash
python evaluation/evaluate.py prepare \
  --datasets main --limit-per-dataset 10 \
  --enrollment-mode provided \
  --work-dir "work/$RUN"
```

默认使用从 Hugging Face 下载的 Libri2Mix enroll，无需另行下载 LibriSpeech。
重建时在本命令中改用 `--enrollment-mode rebuild --librispeech-root /path/to/LibriSpeech`；
`--enroll-dir` 也在准备阶段指定。`work/$RUN/inputs.jsonl` 供模型推理使用，参考音频由评分脚本读取。

**3. 运行 GPU 推理。** 根据固定输入清单生成模型输出；首次在推理环境补充清单读取所需的 SciPy：

```bash
conda activate unife
python -m pip install scipy==1.18.0
python scripts/infer_unife.py \
  --work-dir "work/$RUN" \
  --output-dir "output/wav/$RUN" \
  --unife-root "$UNIFE_ROOT" \
  --weights "$UNIFE_WEIGHTS" \
  --devices cuda:0 \
  --precision fp32 --chunk-batch-size 1 --threads 4
```

音频保存在 `output/wav/$RUN/`，推理记录及断点进度在 `output/metadata/$RUN/`。

**4. 计算评测指标。** 评分资源由 `evaluation/models/models.json` 配置：

```bash
conda activate unife-benchmark
python evaluation/evaluate.py score \
  --work-dir "work/$RUN" \
  --output-dir "output/wav/$RUN" \
  --report-dir "output/reports/$RUN" \
  --metrics all --devices cuda:0 \
  --workers 4 --torch-threads 4
```

仅计算 ASR（英文 WER、中文 CER）时改为 `--metrics wer`，
并指定独立报告目录，例如 `output/reports/${RUN}_wer`。

输出位置：

```text
work/<运行名>/inputs.jsonl                  # 准备步骤的输入接口
output/wav/<运行名>/                        # 推理输出
output/metadata/<运行名>/inference.json      # 推理设置及权重版本
output/reports/<运行名>/report.md            # 独立评测报告
output/reports/<运行名>/per_file.csv         # 逐条指标及错误
```

试跑应显示“试跑｜完成”、失败数 0，共 60 条结果。
中断后在**该步骤原命令**添加 `--resume`，保持配置和分片数不变。
多 GPU 使用 `--devices cuda:0 cuda:1`；两步可使用不同 GPU 数量，终端持续显示进度。
逐卡日志分别在 `output/metadata/$RUN/logs/` 和 `output/reports/$RUN/logs/`。

**全量运行。** 使用新运行名，例如先设置 `RUN=UniFE_main`，
然后将准备命令中的 `--limit-per-dataset 10` 删除，再按顺序执行准备、推理和独立评分。
`--datasets main` 为六套主数据、13413 条；`--datasets all` 包含 WHAM/WHAMR，34413 条。
数据范围参数只放在准备命令中；推理、评分均以生成的 `work/$RUN` 清单为准。

只测两个 TSE 条件时，准备命令使用 `--datasets libri2mix --conditions mix_clean mix_both`，
全量 6000 条；添加 `--limit 10` 则为每条件 10 条、共 20 条，和 `--limit-per-dataset` 互斥。
只测扩展时准备命令使用 `--datasets wham whamr`，其源数据和 WSJ0 授权要求见对应获取章节。

只测 MD 数据集时，设置新运行名，例如 `RUN=UniFE_MD`，准备命令使用
`--datasets md` 且不加样本限制，共 875 条；后续推理和评分命令不变，无需 enrollment 或 LibriSpeech。

### 可选：UniFE 专用串联示例

以下脚本在评分环境中通过源码加载 UniFE，一次完成数据准备、推理和评分。请使用独立运行名：

```bash
conda activate unife-benchmark
python scripts/run_unife_example.py \
  --name UniFE_pipeline_trial \
  --unife-root "$UNIFE_ROOT" \
  --weights "$UNIFE_WEIGHTS" \
  --datasets main --limit-per-dataset 10 \
  --metrics all --devices cuda:0 \
  --precision fp32 --chunk-batch-size 1 --workers 4 --threads 4
```

可加 `--check-only` 预检，或在原命令添加 `--resume` 续跑。
串联报告耗时覆盖完整流程，独立评分报告只统计评分耗时。

## 目录结构

```text
benchmark/
├── README.md / README_ZH.md
├── LICENSE / DATA_LICENSES.md / LICENSES/
├── EVALUATION.md / METRICS.md
├── requirements-eval.txt
├── dataset/                  # 数据集、固定配对及 enrollment 清单
│   ├── Libri2Mix/ / EARS-WHAM/ / EARS-Reverb/
│   ├── PLC2022/ / PLC2024/ / WHAM/ / WHAMR/
│   ├── MultiDistortion_evalset/ # MD 数据集素材、构建工具及 data/
│   └── metadata/
├── evaluation/               # 评分入口、指标实现、模型下载及权重
├── scripts/                  # 数据准备、模型接口及 UniFE 示例
├── work/                     # 准备好的输入与缓存
└── output/
    ├── wav/<模型名>/
    ├── reports/<模型名>/
    └── metadata/<模型名>/
```

## 数据集获取

从 [Hugging Face 下载的评测音频](#下载评测音频与评分权重)按原目录放入 `dataset/`。
对于另行处理的数据，准备脚本将最终音频放到 `dataset/`，下载包和中间材料放到 `work/`。已有完整数据可跳过。
数据准备脚本的安装目标应为空或仅含 `.gitkeep`。官方数据下载工具需要 Python 3.9+ 和 `curl`，支持断点续传。

### Libri2Mix test min

从 Hugging Face 下载的 16 kHz min test 音频位于：

```text
dataset/Libri2Mix/{mix_single,mix_clean,mix_both,s1,s2,noise}/
```

各子目录包含 3000 条音频。上游生成方法见 [LibriMix 官方仓库](https://github.com/JorisCos/LibriMix)。
TSE enrollment 有两种等价方案，固定片段及 mixture 对应关系见
[manifest](dataset/metadata/enrollment/README.md)。

**方案 1：使用下载的固定 enroll（默认）。** 66 条固定参考下载后位于
`dataset/Libri2Mix/enroll/`，均为 5 秒、16 kHz、单声道 PCM16 WAV。
准备命令或 UniFE 专用示例省略 `--librispeech-root` 即可，也可显式加 `--enrollment-mode provided`。
脚本按 CSV 核验内容，不能自行替换成同说话人的其他片段。

**方案 2：从 test-clean 按 manifest 重建。** 自行取得
[LibriSpeech 官方页面](https://www.openslr.org/12/) 的 `test-clean.tar.gz` 并解压，
根目录应包含 `test-clean/`。可以直接在准备阶段重建：

```bash
python evaluation/evaluate.py prepare \
  --datasets libri2mix \
  --enrollment-mode rebuild \
  --librispeech-root /path/to/LibriSpeech \
  --work-dir work/libri2mix_rebuild
```

也可只重建整套共享 enroll，再按方案 1 使用：

```bash
python scripts/prepare_enrollment.py \
  --librispeech-root /path/to/LibriSpeech \
  --output-dir dataset/Libri2Mix/enroll
```

已存在的正确音频会核验并复用，不一致则报错。两种方式使用 CSV 固定的采样区间和 PCM16 采样值。
固定 enroll 依据 LibriSpeech 的 CC BY 4.0 分发，来源、裁剪与编码说明见
[enroll README](dataset/Libri2Mix/enroll/README.md) 和 [数据许可](DATA_LICENSES.md)。

### EARS-WHAM v2

从 Hugging Face 下载的 886 对 16 kHz 测试音频位于：

```text
dataset/EARS-WHAM/{noisy,clean}/
```

评测无需安装 EARS 生成环境。需要自行重建时，按
[EARS benchmark 官方说明](https://github.com/sp-uhh/ears_benchmark/tree/36dc8a88cb2ebf7cc746b51cf2b876bb570bc3e0)
获取 [EARS 原始语料](https://github.com/facebookresearch/ears_dataset) 与 WHAM 噪声，
并在独立环境安装上游 `requirements.txt`，其中要求 `numpy<2.0`。
在上游源码目录执行：

```bash
python generate_ears_wham.py --data_dir /path/to/materials --16k
```

官方默认在 48 kHz 生成；`--16k` 在保存前对输入与 clean 同步重采样，
核心处理为 `torchaudio.transforms.Resample(48000, 16000, dtype=torch.float64)`。
发布的音频使用 16 kHz、单声道、FLOAT WAV，保留完整测试语句。
重建时使用不同重采样器或先量化再转换可能改变采样值。

### EARS-Reverb v2

从 Hugging Face 下载的 886 对 16 kHz 测试音频位于：

```text
dataset/EARS-Reverb/{reverberant,clean}/
```

评测无需下载 EARS 原始语料、RIR 或安装生成环境。需要自行重建时，使用与
EARS-WHAM 相同的官方配方版本、独立环境和 48 kHz → 16 kHz 处理方式。
测试分区所需 RIR 从 [ACE 官方 Zenodo 记录](https://zenodo.org/records/6257551) 获取，
在上游源码目录执行：

```bash
python generate_ears_reverb.py --data_dir /path/to/materials --16k
```

EARS 语音采用 CC BY-NC 4.0，该 ACE 记录标注 CC BY 4.0。
来源、署名及处理声明见 [DATA_LICENSES.md](DATA_LICENSES.md) 和
[ACE 署名](LICENSES/ACE-ATTRIBUTION.md)。Hugging Face 发布的是测试分区。

### PLC 2022 blind＋reference

从 [PLC Challenge 官方仓库](https://github.com/microsoft/PLC-Challenge) 获取 blind 输入与配对参考，
使用下方脚本下载并整理。音频许可说明见 [DATA_LICENSES.md](DATA_LICENSES.md)。

| 数据 | 官方下载 |
| --- | --- |
| blind 输入 | [blind.tar.gz](https://crowdsourcedatapub.blob.core.windows.net/crowdsource-data/plc_challenge_data_downloads/plc2022/blind.tar.gz) |
| 配对参考 | [blind_set_reference.tar.gz](https://crowdsourcedatapub.blob.core.windows.net/crowdsource-data/plc_challenge_data_downloads/plc2022/blind_set_reference.tar.gz) |

```bash
# 预览，不联网、不创建文件
python scripts/prepare_plc.py plc22 --dry-run
# 下载、解压并整理
python scripts/prepare_plc.py plc22
```

最终目录为 `dataset/PLC2022/{lossy_signals,CleanReference}/`。
官方 `X_CleanReference` 会整理为 `CleanReference`；保留原始 16 kHz 音频字节。

### PLC 2024 val v2

该数据同样由用户自行获取。官方入口：
[PLC Challenge 仓库](https://github.com/microsoft/PLC-Challenge)、
[Microsoft Research 2024 Challenge 页面](https://www.microsoft.com/en-us/research/academic-program/audio-deep-packet-loss-concealment-challenge-icassp-2024/)。
直接下载：[plcchallenge24_val_v2.zip](https://crowdsourcedatapub.blob.core.windows.net/crowdsource-data/plc_challenge_data_downloads/plc2024/plcchallenge24_val_v2.zip)。

```bash
python scripts/prepare_plc.py plc24 --dry-run
python scripts/prepare_plc.py plc24
```

最终目录为 `dataset/PLC2024/{val_lossy,val_clean}/`，保留原始 48 kHz 音频；
评测准备阶段统一转换为 16 kHz。官方包有 1447 条输入、800 条参考，
`val_metal.csv`覆盖 800 条配对样本，主评测只使用这些配对样本。
默认保留完整包；若只需配对主集，使用新目录：

```bash
python scripts/prepare_plc.py plc24 --work-dir work/plc --dataset-dir dataset_paired --paired-only
```

PLC 工具默认下载到 `work/plc`，整理到 `dataset/`，可用 `--work-dir`、`--dataset-dir` 修改。
已有解压包时添加 `--from-unpacked /path/to/work/plc/unpacked` 跳过下载。

### WHAM（可选）

WHAM 为可选扩展，需要 WSJ0 授权。
官方入口：[WHAM 官网](https://wham.whisper.ai/)。

| 资源 | 官方下载 |
| --- | --- |
| WHAM 生成脚本 | [wham_scripts.tar.gz](https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_scripts.tar.gz) |
| WHAM / WHAMR 共用噪声 | [wham_noise.zip](https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip) |

WSJ0 请从 [LDC CSR-I (WSJ0) Complete，LDC93S6A](https://catalog.ldc.upenn.edu/LDC93S6A) 按授权流程获取，
再使用官方配方和噪声生成测试音频。

```bash
python scripts/download_official.py wham --output work/wsj_mix --extract
python scripts/download_official.py wham-noise --output work/wsj_mix --extract
python scripts/build_wham_test.py wham \
  --recipe-root work/wsj_mix/unpacked/wham-scripts/wham_scripts \
  --wsj0-root /path/to/licensed_wsj_parent \
  --noise-root work/wsj_mix/unpacked/wham-noise/wham_noise \
  --output dataset/WHAM
```

已有 `wham_noise` 时可跳过噪声下载。噪声包约 17 GB，解压约 35 GB。
配方依赖 `numpy scipy pandas soundfile`；`--wsj0-root` 应指向包含 `wsj0/` 的父目录，
语音格式与转换要求见官方配方。完成后目标目录为 `dataset/WHAM/`。

评测读取 **16 kHz、单声道、min、tt 测试集**。本仓库构建脚本会移除
`wav16k/min/tt/` 外层，当前评测及 enrollment 恢复所需的目录如下：

```text
dataset/WHAM/
├── mix_single/               # 单说话人加噪输入，3000 条
├── mix_clean/                # 两说话人混合输入，3000 条
├── mix_both/                 # 两说话人混合加噪输入，3000 条
├── s1/                       # 目标说话人参考，同时也是 enroll 源之一
└── s2/                       # 另一说话人的纯净源语音，用于恢复固定 enroll
```

| 评测条件 | 输入目录 | 评分参考目录 | enrollment |
| --- | --- | --- | --- |
| `mix_single` | `mix_single/` | `s1/` | 不需要 |
| `mix_clean` | `mix_clean/` | `s1/` | 根据固定 CSV 从 `s1/` 或 `s2/` 恢复 |
| `mix_both` | `mix_both/` | `s1/` | 根据固定 CSV 从 `s1/` 或 `s2/` 恢复 |

各目录保留完整 3000 条 `<mixture_id>.wav` 及原始增益后缀。
同一 mixture 的输入与参考按固定清单配对；enroll 来自另一条语句，具体文件和区间由
`dataset/metadata/enrollment/wham_mix_clean.csv`、`wham_mix_both.csv` 指定，
准备脚本自动恢复到本次工作目录。无需预先建立 `dataset/WHAM/enroll/`，
也不需要 LibriSpeech；WHAM 使用自己的固定参考语音。

### WHAMR（可选）

同样需要已授权 WSJ0，且复用上一小节的 WHAM 噪声。
官方入口：[WHAMR 说明](https://wham.whisper.ai/WHAMR_README.html)。
生成脚本直接下载：[whamr_scripts.tar.gz](https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/whamr_scripts.tar.gz)。

```bash
python scripts/download_official.py whamr --output work/wsj_mix --extract
python scripts/build_wham_test.py whamr \
  --recipe-root work/wsj_mix/unpacked/whamr-scripts/whamr_scripts \
  --wsj0-root /path/to/licensed_wsj_parent \
  --noise-root work/wsj_mix/unpacked/wham-noise/wham_noise \
  --output dataset/WHAMR
```

WHAMR 在 WHAM 的依赖之外还需 `pyroomacoustics`，官方配方对 RIR 实现版本敏感，
建议使用独立环境。完成后目标目录为 `dataset/WHAMR/`。
两套构建工具均限定单声道、16 kHz、min、tt，不改变混音公式，
每套目标参考应为 3000 条；可添加 `--dry-run` 预览。

WHAMR 同样读取 **16 kHz、单声道、min、tt**，整理后的必需目录为：

```text
dataset/WHAMR/
├── mix_single_reverb/        # 单说话人混响加噪输入，3000 条
├── mix_clean_reverb/         # 两说话人混响混合输入，3000 条
├── mix_both_reverb/          # 两说话人混响混合加噪输入，3000 条
├── s1_reverb/                # 目标说话人的混响语音，作为去混响输入
├── s1_anechoic/              # 无混响目标参考，同时也是 enroll 源之一
└── s2_anechoic/              # 另一说话人的无混响源语音，用于恢复固定 enroll
```

| 评测条件 | 输入目录 | 评分参考目录 | enrollment |
| --- | --- | --- | --- |
| `denoise_dereverb` | `mix_single_reverb/` | `s1_anechoic/` | 不需要 |
| `dereverb` | `s1_reverb/` | `s1_anechoic/` | 不需要 |
| `mix_clean_reverb` | `mix_clean_reverb/` | `s1_anechoic/` | 根据固定 CSV 从 `s1_anechoic/` 或 `s2_anechoic/` 恢复 |
| `mix_both_reverb` | `mix_both_reverb/` | `s1_anechoic/` | 根据固定 CSV 从 `s1_anechoic/` 或 `s2_anechoic/` 恢复 |

`denoise_dereverb`、`dereverb` 是评测条件名，其实际音频目录分别为
`mix_single_reverb/`、`s1_reverb/`。保留上述各子目录的官方完整音频（各 3000 条）及原文件名。
TSE 的 enroll 由 `dataset/metadata/enrollment/whamr_mix_clean_reverb.csv`、
`whamr_mix_both_reverb.csv` 固定，准备脚本从纯净源语音截取并转换为规定的 PCM16 表示。
无需预先建立 `dataset/WHAMR/enroll/`。WHAMR 的固定参考语音直接从上述源语音恢复。
其他官方生成子目录可以保留。

**已有官方目录时的路径配置。** 如果保留了 `wav16k/min/tt/` 原始层级，
在本地数据根配置中将 `wham`、`whamr` 指向各自的 `wav16k/min/`，例如：

```json
{
  "wham": "/path/to/WHAM/wav16k/min",
  "whamr": "/path/to/WHAMR/wav16k/min"
}
```

把这些映射加入实际使用的 `work/data_roots.local.json`，并在运行时添加
`--roots work/data_roots.local.json`；已有其他数据集映射可继续保留。
加载脚本支持原始 `tt/` 前缀与上图的精简布局。
两套数据都应保留原配方的完整语句及采样值，目录整理只移动文件，不重新混音、裁剪或编码。

### MultiDistortion（MD）数据集

[MultiDistortion 数据集构建说明](dataset/MultiDistortion_evalset/README.md) 包含素材清单与完整合成流程。
从 Hugging Face 下载的素材与本地下载、处理的 NoiseX92 和 DEMAND 噪声一起用于生成 875 对输入与参考音频，
保存到 `dataset/MultiDistortion_evalset/data/`。

环境与构建命令见 [补齐评测数据和评分模型](#1-补齐评测数据和评分模型)；已有原始噪声时可按 MD 数据集指引离线构建。

准备评测时，`main`、`all` 自动读取该目录；单独评测使用 `--datasets md`。
各素材及本地生成结果的许可说明见
[MultiDistortion_evalset/DATA_LICENSES.md](dataset/MultiDistortion_evalset/DATA_LICENSES.md)。

## 许可

自有代码、文档、原创清单、合成配置及数据集编排（包括 MD 数据集的自有部分）适用
[非商业科研许可](LICENSE)，允许许可范围内的非商业科研使用、修改及免费再分发；商业用途需另行授权。
本许可含用途限制，不属于 OSI 定义的开源许可。

第三方音频、RIR、权重和源码仍适用来源许可；主许可不替代这些条款，也不单独授予 MD 数据集全部合成音频的再分发权。
详细来源与条款见 [数据许可](DATA_LICENSES.md)、[评分模型许可](evaluation/README.md)
及 [MD 数据集许可](dataset/MultiDistortion_evalset/DATA_LICENSES.md)。
