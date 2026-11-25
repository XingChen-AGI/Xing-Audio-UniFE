<h1 align="center">XingChen-UniFE</h1>
<h3 align="center">A unified generative speech front end for complex acoustic environments</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2610.29164"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="Paper"></a>
  <a href="https://huggingface.co/XingChen-AGI/Xing-Audio-UniFE/tree/main"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-goldenrod" alt="Model weights"></a>
  <a href="https://www.modelscope.cn/models/XingChen-AGI/Xing-Audio-UniFE"><img src="https://img.shields.io/badge/ModelScope-Weights-624AFF" alt="Model weights on ModelScope"></a>
  <a href="THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/Third--party-Notices-007EC6.svg" alt="Third-party notices"></a>
</p>

<p align="center">English · <a href="README_ZH.md">简体中文</a></p>

---

## 📖 Introduction

UniFE uses a unified generative modeling framework with shared parameters for the two speech processing tasks below.

| Task | Input | Capabilities |
| --- | --- | --- |
| Speech enhancement and restoration (SR) | Speech to restore | Denoising, dereverberation, interfering-speaker suppression, bandwidth extension, declipping, and packet loss compensation, including combined distortions |
| Target speaker extraction (TSE) | A speech mixture and a reference recording of the target speaker | Extracts the target speaker's speech from the mixture using the reference recording |

## Benchmark

The benchmark uses fixed test sets and a shared scoring pipeline to evaluate speech enhancement and restoration (SR) and target speaker extraction (TSE). [Benchmark guide](benchmark/README.md)

## 🏗 Architecture Overview

UniFE fuses WavLM semantic representations with acoustic features extracted from complex spectra through bidirectional cross-attention. The Transformer autoregressively generates semantic and acoustic tokens conditioned on the fused features and the task. TSE also conditions on features from the reference recording. The HCodec decoder then reconstructs the waveform from the generated tokens.

<div align="center">
  <a href="./figs/UniFE-overview.pdf"><img src="./figs/UniFE-overview.png" width="100%" alt="UniFE model architecture overview"></a>
  <p><em>Figure 1. UniFE model architecture.</em></p>
</div>

<a name="download-model-weights-and-example-audio"></a>

## Download Model Weights

The GitHub repository provides inference code and model configuration. SR and TSE share the four weight files below. Place them alongside the repository's `weights/config.json` from the same release.

| Component | Local path | Purpose |
| :--- | :--- | :--- |
| Main model | `weights/model.safetensors` | Transformer inference |
| Feature network | `weights/extractor.safetensors` | UniFE's acoustic feature extraction and feature fusion |
| WavLM | `weights/wavlm.safetensors` | Speech semantic feature extraction |
| HCodec | `weights/codec.safetensors` | Semantic and acoustic codebooks and waveform decoding |

### a. Download via CLI (Recommended)

Activate your Python environment and run the commands for either platform from the `UniFE/` directory containing `inference.py`. The four weight files will be saved under `UniFE/weights/`.

#### Hugging Face

```bash
python -m pip install -U huggingface_hub

hf download XingChen-AGI/Xing-Audio-UniFE \
    weights/model.safetensors weights/extractor.safetensors \
    weights/wavlm.safetensors weights/codec.safetensors --local-dir .
```

#### ModelScope

```bash
python -m pip install -U modelscope

modelscope download --model XingChen-AGI/Xing-Audio-UniFE --revision master \
    weights/model.safetensors weights/extractor.safetensors \
    weights/wavlm.safetensors weights/codec.safetensors --local_dir .
```

### b. Download Manually

Download the four weight files from either platform below and save them to your local `UniFE/weights/` directory.

| Platform | Link |
| --- | --- |
| Hugging Face | [Weights directory](https://huggingface.co/XingChen-AGI/Xing-Audio-UniFE/tree/main/weights) |
| ModelScope | [Model page](https://www.modelscope.cn/models/XingChen-AGI/Xing-Audio-UniFE) |

See [weights/manifest.json](weights/manifest.json) for file sizes and SHA-256 checksums. Once the files are in place, inference can run offline.

## 🚀 Quick Start

### Environment and Installation

- Python 3.12 is recommended. The installation commands use the project's pinned CUDA 12.6 builds of PyTorch and torchaudio. See [pyproject.toml](pyproject.toml) for the full dependency list.
- Inference runs on CPU by default. GPU inference requires a working NVIDIA CUDA environment. For CPU inference, use `--device cpu` in the examples.

### 1. Install

After obtaining the source code, run the following commands from the `UniFE/` directory containing `inference.py`.

```bash
conda create -n unife python=3.12 -y
conda activate unife

python -m pip install --upgrade pip
python -m pip install torch==2.12.1+cu126 torchaudio==2.11.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

### 2. Prepare the Model and Audio

Follow the [download instructions](#download-model-weights) to get the four weight files. The model loads weights from `weights/` by default. Use `--weights` to specify a different directory.

The repository includes an SR example, a TSE mixture, and a TSE reference recording under `test_audio/`. The examples below use these files directly.

Use **16 kHz WAV** inputs. TSE also requires a separate **16 kHz** recording of the target speaker that is **at least 3 seconds long**. Choose a segment with one speaker, little noise, and little reverberation.

### 3. Command-Line Inference

```bash
# SR processes combined distortions automatically.
python inference.py test_audio/SR/noisy.wav outputs/sr_enhanced.wav \
    --device cuda:0

# TSE extracts the speaker in enroll.wav from noisy.wav.
python inference.py test_audio/TSE/noisy.wav outputs/tse_extracted.wav \
    --enrollment test_audio/TSE/enroll.wav --device cuda:0
```

You can also pass an input directory. The program finds WAV files recursively and preserves the subdirectory structure. All files in a TSE directory run share the same reference recording.

```bash
python inference.py input_wavs output_wavs --device cuda:0

python inference.py mixture_wavs target_wavs \
    --enrollment target_reference.wav --device cuda:0
```

The program creates the output directory and writes **16 kHz mono PCM16 WAV** files. Use a different output path from the input file. For directory inputs, place the output directory outside the input directory. Use `--overwrite` to replace existing outputs.

### 4. Python Inference

Reuse a `UniFE` instance to process multiple recordings. `enhance()` accepts a one-dimensional **16 kHz** mono floating-point waveform as a `numpy.ndarray` or `torch.Tensor` and returns a one-dimensional CPU `torch.float32` tensor.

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

`weights_dir` accepts a string or a `Path`. Relative paths resolve from the current working directory. `device` accepts a string or a `torch.device`. The table below lists the values and defaults for `precision`, `max_steps`, and `chunk_batch_size`.

## ⚙️ Inference Options

Run `python inference.py --help` for the full command-line help.

| CLI option | Python argument | Default and behavior |
| --- | --- | --- |
| `--weights` | `weights_dir` | The CLI defaults to the `weights/` directory next to the script. The Python API requires an explicit path. |
| `--enrollment` | `enrollment` | Runs SR by default. Provide a reference recording to run TSE. |
| `--device` | `device` | Defaults to `cpu`. CUDA devices include `cuda` and `cuda:0`. |
| `--precision` | `precision` | Defaults to `fp32`. CUDA supports `bf16` mixed precision. |
| `--max-steps` | `max_steps` | By default, the limit is the interleaved token frame count for the padded chunk plus four steps. A batch uses the largest limit among its chunks. An explicit value must be at least 5. |
| `--chunk-batch-size` / `--batch-size` | `chunk_batch_size` | Defaults to `1`. Controls how many chunks from a single long recording are generated in parallel. |
| `--threads` | `torch.set_num_threads()` | The CLI defaults to 4 PyTorch CPU threads. Use a positive integer. |
| `--overwrite` | — | Off by default. Allows replacement of existing outputs. |

Autoregressive generation ends when the model predicts a stop token. If generation reaches the step limit, the program warns that the result may be incomplete.

### Audio Format and Long Recordings

- **Sample rate** Input and output both use 16 kHz. Resample before inference. The CLI averages the channels of multichannel audio. The Python API expects a one-dimensional mono floating-point waveform. Scale integer PCM to floating-point values, typically in `[-1, 1]`. Empty waveforms and waveforms containing NaN or Inf cause an error.
- **Input duration** Nonempty inputs shorter than 3 seconds are zero-padded for inference. The output is trimmed or padded back to the original length. Inputs from 3 to 15 seconds, inclusive, run in a single pass. Their output length depends on the model's generation.
- **Long recordings** Inputs longer than 15 seconds use 10-second windows with a 5-second hop. The final chunk contains the full remaining segment once it is at most 15 seconds long. For example, a 26-second input yields chunks spanning 0–10, 5–15, 10–20, and 15–26 seconds. Each output chunk is trimmed or padded to match its input span and then crossfaded with its neighbors. The final output matches the input length.
- **TSE reference recording** Use at least 3 seconds of audio. References shorter than 5 seconds are zero-padded to 5 seconds. For longer references, the model uses the first 5 seconds. Every chunk uses the same processed reference.

For long recordings, set `--chunk-batch-size 4` or `chunk_batch_size=4` to process chunks in parallel. This requires more GPU memory for the chunk contexts and KV caches. Files within a directory are still processed one at a time. Both modes use the same greedy decoding strategy, with possible minor floating-point differences.

```bash
python inference.py long_input.wav outputs/long_sr.wav \
    --device cuda:0 --chunk-batch-size 4
```

## 📂 Core Directory Structure

```text
UniFE/
├── README.md                   # English documentation
├── README_ZH.md                # Chinese documentation
├── inference.py                # Command-line inference entry point
├── pyproject.toml              # Installation configuration and dependencies
├── figs/                       # Model architecture diagram
├── test_audio/                 # Example audio included in the repository
│   ├── SR/noisy.wav
│   └── TSE/                    # noisy.wav and enroll.wav
├── unife/
│   ├── runtime.py              # Model loading and SR/TSE API
│   ├── model.py                # Transformer and task conditioning
│   ├── features.py             # WavLM, acoustic features, and dual-stream fusion
│   ├── generation.py           # Autoregressive token generation
│   ├── chunking.py             # Long-audio chunking and crossfading
│   └── codec.py                # HCodec codebooks and decoding interface
├── weights/                    # Model configuration, manifest, and downloaded weights
└── THIRD_PARTY_NOTICES.md      # Third-party sources and licenses
```

## ✒️ Citation

Please cite the following paper if you use UniFE in your research.

```bibtex
@article{kuang2026xingchen,
  title={XingChen-UniFE: A Unified Generative Speech Front-End via Complementary Acoustic-Semantic Modeling},
  author={Kuang, Kelan and Hu, Qihan and Kang, Jian and Li, Jie and Li, Yongxiang and Liu, Yi},
  journal={arXiv preprint arXiv:2610.29164},
  year={2026}
}
```

## 🙏 Acknowledgements

<p align="center">
  <a href="https://huggingface.co/microsoft/wavlm-base-plus"><img src="https://img.shields.io/badge/Microsoft-WavLM-2563EB?style=for-the-badge" alt="Microsoft WavLM"></a>
  &nbsp;
  <a href="https://huggingface.co/QuarkAudio/QuarkAudio-HCodec"><img src="https://img.shields.io/badge/QuarkAudio-HCodec-7C3AED?style=for-the-badge" alt="QuarkAudio HCodec"></a>
</p>

## ⚖️ License

WavLM weights, HCodec weights, and third-party implementations retain their respective upstream licenses. Example audio and external data are subject to their respective terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for component sources, covered files, attribution, and modification notices.
