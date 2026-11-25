<h1 align="center">XingChen-UniFE</h1>
<h3 align="center">面向复杂声学环境的统一生成式语音前端</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2610.29164"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="论文"></a>
  <a href="https://huggingface.co/XingChen-AGI/Xing-Audio-UniFE/tree/main"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-goldenrod" alt="模型权重"></a>
  <a href="https://www.modelscope.cn/models/XingChen-AGI/Xing-Audio-UniFE"><img src="https://img.shields.io/badge/ModelScope-Weights-624AFF" alt="魔搭模型权重"></a>
  <a href="THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/Third--party-Notices-007EC6.svg" alt="第三方声明"></a>
</p>

<p align="center">简体中文 · <a href="README.md">English</a></p>

---

## 📖 简介

UniFE 在统一的生成式建模框架下，以共享参数支持以下两类语音处理任务。

| 任务 | 输入 | 能力 |
| --- | --- | --- |
| 语音增强与修复（SR） | 待处理语音 | 降噪、去混响、抑制干扰说话人、带宽扩展、削波修复和丢包补偿，支持多种失真叠加 |
| 目标说话人提取（TSE） | 混合语音和目标说话人的参考录音 | 根据参考录音从混合语音中提取目标说话人 |

## 评测基准

评测基准提供固定测试集和统一评分脚本，用于评估语音增强与修复及目标说话人提取。[评测说明](benchmark/README_ZH.md)

## 🏗 架构概览

UniFE 通过双向交叉注意力融合 WavLM 的语义表征和从复数频谱提取的声学特征。Transformer 根据融合特征和任务条件自回归生成语义与声学 token，TSE 还会使用参考录音的特征作为条件。最后使用 HCodec 从生成的 Token 中解码网络重建波形。

<div align="center">
  <a href="./figs/UniFE-overview.pdf"><img src="./figs/UniFE-overview.png" width="100%" alt="UniFE 模型架构总览"></a>
  <p><em>图 1　UniFE 模型架构。</em></p>
</div>

<a name="下载模型权重和示例音频"></a>

## 下载模型权重

GitHub 仓库提供推理代码和模型配置。SR 和 TSE 共用以下四份权重，下载后与仓库中同一发布版本的 `weights/config.json` 放在一起。

| 资源 | 本地路径 | 用途 |
| :--- | :--- | :--- |
| 主模型 | `weights/model.safetensors` | Transformer 推理 |
| 特征网络 | `weights/extractor.safetensors` | 自有声学特征提取与特征融合 |
| WavLM | `weights/wavlm.safetensors` | 提取语音语义特征 |
| HCodec | `weights/codec.safetensors` | 语义、声学码本及波形解码 |

### a. 使用脚本下载（推荐）

激活 Python 环境后，在包含 `inference.py` 的 `UniFE/` 目录运行任一平台的命令。四份权重将保存到 `UniFE/weights/`。

#### Hugging Face

```bash
python -m pip install -U huggingface_hub

hf download XingChen-AGI/Xing-Audio-UniFE \
    weights/model.safetensors weights/extractor.safetensors \
    weights/wavlm.safetensors weights/codec.safetensors --local-dir .
```

#### 魔搭 ModelScope

```bash
python -m pip install -U modelscope

modelscope download --model XingChen-AGI/Xing-Audio-UniFE --revision master \
    weights/model.safetensors weights/extractor.safetensors \
    weights/wavlm.safetensors weights/codec.safetensors --local_dir .
```

### b. 手动下载

从下表任选一个平台下载四份权重，保存到本地 `UniFE/weights/`。

| 平台 | 链接 |
| --- | --- |
| Hugging Face | [权重目录](https://huggingface.co/XingChen-AGI/Xing-Audio-UniFE/tree/main/weights) |
| ModelScope（魔搭） | [模型页](https://www.modelscope.cn/models/XingChen-AGI/Xing-Audio-UniFE) |

权重大小和 SHA-256 校验值见 [weights/manifest.json](weights/manifest.json)。文件准备完成后可离线推理。

## 🚀 快速开始

### 环境与安装

- 建议使用 Python 3.12。安装命令使用项目固定的 CUDA 12.6 版 PyTorch 和 torchaudio，完整依赖见 [pyproject.toml](pyproject.toml)。
- 推理默认使用 CPU。GPU 推理需要可用的 NVIDIA CUDA 环境，示例中的 `--device cuda:0` 可改为 `--device cpu`。

### 1. 安装

获取源码后，在包含 `inference.py` 的 `UniFE/` 目录执行。

```bash
conda create -n unife python=3.12 -y
conda activate unife

python -m pip install --upgrade pip
python -m pip install torch==2.12.1+cu126 torchaudio==2.11.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

### 2. 准备模型与音频

按[下载说明](#下载模型权重)准备四份权重。模型默认从 `weights/` 加载，也可通过 `--weights` 指定其他目录。

仓库在 `test_audio/` 下提供 SR 示例、TSE 混合音频和 TSE 参考录音，可直接运行下方示例。

输入使用 **16 kHz WAV**。TSE 额外需要目标说话人的另一段录音，采样率同为 **16 kHz**，时长**至少 3 秒**，建议选用单人、低噪声、少混响的片段。

### 3. 命令行推理

```bash
# SR，自动处理混合失真
python inference.py test_audio/SR/noisy.wav outputs/sr_enhanced.wav \
    --device cuda:0

# TSE，从 noisy.wav 中提取 enroll.wav 对应的说话人
python inference.py test_audio/TSE/noisy.wav outputs/tse_extracted.wav \
    --enrollment test_audio/TSE/enroll.wav --device cuda:0
```

输入也可以是目录。程序递归查找 WAV 并保留子目录结构。一次 TSE 批处理中的所有文件共用同一段参考语音。

```bash
python inference.py input_wavs output_wavs --device cuda:0

python inference.py mixture_wavs target_wavs \
    --enrollment target_reference.wav --device cuda:0
```

程序自动创建输出目录，保存 **16 kHz 单声道 PCM16 WAV**。输出路径须与输入文件不同，目录模式的输出目录须位于输入目录之外。使用 `--overwrite` 覆盖已有输出。

### 4. Python 推理

同一个 `UniFE` 实例可以处理多条音频。`enhance()` 接收一维 **16 kHz** 单声道浮点波形，支持 `numpy.ndarray` 和 `torch.Tensor`，返回 CPU 上的一维 `torch.float32` Tensor。

```python
from pathlib import Path

import soundfile as sf
import torch
from unife import SAMPLE_RATE, UniFE

torch.set_num_threads(4)
model = UniFE(weights_dir="weights", device="cpu", precision="fp32")
output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

# SR
noisy, sr = sf.read("test_audio/SR/noisy.wav", dtype="float32")
assert sr == SAMPLE_RATE and noisy.ndim == 1
enhanced = model.enhance(noisy)
sf.write(output_dir / "sr_enhanced.wav", enhanced.numpy(), SAMPLE_RATE, subtype="PCM_16")

# TSE
mixture, mix_sr = sf.read("test_audio/TSE/noisy.wav", dtype="float32")
reference, ref_sr = sf.read("test_audio/TSE/enroll.wav", dtype="float32")
assert mix_sr == ref_sr == SAMPLE_RATE and mixture.ndim == reference.ndim == 1
target = model.enhance(mixture, enrollment=reference)
sf.write(output_dir / "tse_extracted.wav", target.numpy(), SAMPLE_RATE, subtype="PCM_16")
```

`weights_dir` 可传入字符串或 `Path`，相对路径以当前工作目录为基准。`device` 可传入字符串或 `torch.device`。`precision`、`max_steps` 和 `chunk_batch_size` 的取值及默认行为见下表。

## ⚙️ 推理选项

运行 `python inference.py --help` 可查看完整命令行帮助。

| 命令行参数 | Python 参数 | 默认值与说明 |
| --- | --- | --- |
| `--weights` | `weights_dir` | CLI 默认使用脚本同目录下的 `weights/`，Python 需显式传入 |
| `--enrollment` | `enrollment` | 省略时执行 SR，提供参考语音时执行 TSE |
| `--device` | `device` | 默认 `cpu`，可选 `cuda`、`cuda:0` 等 |
| `--precision` | `precision` | 默认 `fp32`，CUDA 支持 `bf16` 混合精度 |
| `--max-steps` | `max_steps` | 默认按补零后的分块长度计算交错 token 帧数，再加 4 步作为上限，同批取最大值。手动设置时至少为 5 |
| `--chunk-batch-size` / `--batch-size` | `chunk_batch_size` | 默认 `1`，控制同一条长音频每批并行生成的分块数 |
| `--threads` | `torch.set_num_threads()` | CLI 默认使用 4 个 PyTorch CPU 线程，须为正整数 |
| `--overwrite` | — | 默认关闭，开启后允许覆盖已有输出 |

自回归生成在预测到停止标记时结束。若达到生成步数上限，程序会提示结果可能不完整。

### 音频格式与长音频

- **采样率** 输入和输出均为 16 kHz。请预先重采样。CLI 对多声道取通道均值，Python 接口要求一维单声道浮点波形。整型 PCM 需先缩放到浮点幅度，通常为 `[-1, 1]`。空波形与含 NaN 或 Inf 的波形会报错。
- **输入时长** 非空输入短于 3 秒时补零推理，输出裁剪或补零到原长。3～15 秒（含两端）单段推理，输出时长由模型生成决定。
- **长音频** 超过 15 秒时以 10 秒窗口和 5 秒步长分块，剩余不超过 15 秒时整体作为尾窗。例如 26 秒音频分为 0–10、5–15、10–20 和 15–26 秒四段。各块输出按对应输入长度裁剪或补零，再交叉淡化拼接，最终输出与输入等长。
- **TSE 参考语音** 至少 3 秒。短于 5 秒时补零至 5 秒，超过 5 秒时取前 5 秒，所有分块共用同一段处理后的参考语音。

对长音频可设置 `--chunk-batch-size 4` 或 `chunk_batch_size=4`。并行分块需要为各分块的上下文和 KV cache 分配额外显存，目录内的文件仍逐条处理。并行与逐块模式采用相同的贪婪解码策略，浮点结果可能略有差异。

```bash
python inference.py long_input.wav outputs/long_sr.wav \
    --device cuda:0 --chunk-batch-size 4
```

## 📂 核心目录结构

```text
UniFE/
├── README.md                   # 英文说明
├── README_ZH.md                # 中文说明
├── inference.py                # 命令行推理入口
├── pyproject.toml              # 安装配置与依赖
├── figs/                       # 模型架构图
├── test_audio/                 # 仓库自带的示例音频
│   ├── SR/noisy.wav
│   └── TSE/                    # noisy.wav 与 enroll.wav
├── unife/
│   ├── runtime.py              # 模型加载及 SR/TSE 接口
│   ├── model.py                # Transformer 和任务条件
│   ├── features.py             # WavLM、声学特征与双路融合
│   ├── generation.py           # 自回归 token 生成
│   ├── chunking.py             # 长音频分块与交叉淡化
│   └── codec.py                # HCodec 码本与解码接口
├── weights/                    # 模型配置、清单及下载后的权重
└── THIRD_PARTY_NOTICES.md      # 第三方来源与许可
```

## ✒️ 引用

使用 UniFE 发表研究成果时，请引用以下论文。

```bibtex
@article{kuang2026xingchen,
  title={XingChen-UniFE: A Unified Generative Speech Front-End via Complementary Acoustic-Semantic Modeling},
  author={Kuang, Kelan and Hu, Qihan and Kang, Jian and Li, Jie and Li, Yongxiang and Liu, Yi},
  journal={arXiv preprint arXiv:2610.29164},
  year={2026}
}
```

## 🙏 致谢

<p align="center">
  <a href="https://huggingface.co/microsoft/wavlm-base-plus"><img src="https://img.shields.io/badge/Microsoft-WavLM-2563EB?style=for-the-badge" alt="Microsoft WavLM"></a>
  &nbsp;
  <a href="https://huggingface.co/QuarkAudio/QuarkAudio-HCodec"><img src="https://img.shields.io/badge/QuarkAudio-HCodec-7C3AED?style=for-the-badge" alt="QuarkAudio HCodec"></a>
</p>

## ⚖️ 许可

WavLM 参数、HCodec 参数及第三方实现分别保留上游许可。示例音频与外部数据适用各自的权利条款。组件来源、适用文件、署名及修改说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
