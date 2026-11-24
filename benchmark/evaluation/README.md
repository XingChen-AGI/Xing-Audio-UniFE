# 评测模型

本目录包含评测入口和指标实现。评分模型子目录不随代码发布，由下载脚本从固定版本的上游获取六份权重、
所需的配置和分词器，以及 UTMOS 源码，默认保存在 `models/`。PESQ-WB、STOI、LLR 无需下载模型权重。
下载的文件适用各自的上游许可，许可副本位于 `licenses/`。

## 使用

首次评分前，按[以下命令](#使用下载脚本)准备本地评分模型，再从 `UniFE/benchmark/` 运行评分。评分器默认读取 `evaluation/models/models.json`。
可通过以下命令查看评分参数：

```bash
python evaluation/evaluate.py score --help
```

环境准备、推理输出及完整评分命令见 [METRICS.md](../METRICS.md) 和
[EVALUATION.md](../EVALUATION.md)。模型目录中的配置、词表和分词器也是评测依赖，
请与对应权重一起保留。评分阶段只读取本地文件。

## 目录与官方下载入口

| 指标 | 本地目录或文件 | 官方模型及下载入口 | 许可 |
| --- | --- | --- | --- |
| WER/CER | `models/whisper/` | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) | Apache-2.0，按此 HF 模型卡标注 |
| SpeechBERT-F1 | `models/speechbert/` | [microsoft/wavlm-large](https://huggingface.co/microsoft/wavlm-large/tree/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c) | CC BY-SA 3.0，模型卡链接至 UniSpeech 许可 |
| LPS | `models/lps/` | [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft/tree/ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4) | Apache-2.0 |
| Speaker-sim | `models/speaker/` | [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv/tree/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e) | CC BY-SA 3.0，模型卡链接至 UniSpeech 许可 |
| DNSMOS OVRL | `models/dnsmos/sig_bak_ovr.onnx` | [官方 ONNX 下载](https://raw.githubusercontent.com/microsoft/DNS-Challenge/591184a9fcb2cbdec02520fed81a32bbbf9d73ff/DNSMOS/DNSMOS/sig_bak_ovr.onnx) | 按官方仓库其他内容的 CC BY 4.0 授权处理 |
| UTMOS | `models/utmos/utmos22_strong_step7459_v1.pt` | [SpeechMOS 官方 release 下载](https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt) | MIT |
| UTMOS 实现 | `models/utmos/source/` | [SpeechMOS v1.2.0 对应源码下载](https://codeload.github.com/tarepan/SpeechMOS/zip/ed25eacbfa42b99156c36ebec67a733b5dbb9b79) | MIT |

### 使用下载脚本

完成[环境准备](../README_ZH.md#环境准备)后，在 `UniFE/benchmark/` 运行：

```bash
python evaluation/download_models.py
```

如需仅查看下载来源和目标目录，可加 `--dry-run`。

脚本默认下载到 `evaluation/models/`，生成相对路径配置 `evaluation/models/models.json`。
也可以通过 `--output` 指定其他目录，再将该目录的 `models.json` 传给评分命令的
`--model-config`。下载脚本固定上游版本，仅获取评测所需的权重、配置及源码。
比较各系统时应使用相同版本的评分模型。

## 署名与许可

- Whisper large-v3：OpenAI；LPS 音素识别模型：Meta/Facebook。保留各自模型卡及
  [Apache-2.0](licenses/Apache-2.0.txt)，并保留上游适用的版权、署名和 NOTICE；修改文件时注明修改。
- WavLM Large 与 WavLM Base Plus SV：Microsoft WavLM 团队。原始权重可从上表列出的 Hugging Face 模型仓库获取，
  模型卡的许可链接指向 [UniSpeech CC BY-SA 3.0](https://github.com/microsoft/UniSpeech/blob/main/LICENSE)。
  许可副本见 [WavLM-CC-BY-SA-3.0.txt](licenses/WavLM-CC-BY-SA-3.0.txt)。
  再分发须保留署名与许可，发布权重的改编版本须遵守相同方式共享条件。
- DNSMOS P.835：Microsoft；Chandan K. A. Reddy、Vishak Gopal、Ross Cutler。
  ONNX 保持原始文件。依据官方仓库 [Legal Notices](https://github.com/microsoft/DNS-Challenge#legal-notices)
  对文档及其他内容的授权，按 [CC BY 4.0](licenses/DNSMOS-CC-BY-4.0.txt) 处理；
  此为仓库整体授权的适用判断，上游未为该 ONNX 单独标注许可。推理代码的 MIT 许可与此区分。
- UTMOS22：Copyright (c) 2022 Saruwatari&Koyama laboratory, The University of Tokyo。
  SpeechMOS：Copyright (c) 2023 tarepan。
  [SpeechMOS 的 checkpoint 来源说明](https://github.com/tarepan/SpeechMOS/blob/v1.2.0/hubconf.py)
  明确说明其 UTMOS strong 权重的 MIT 来源。保留
  [UTMOS22-MIT.txt](licenses/UTMOS22-MIT.txt) 及 [SpeechMOS-MIT.txt](licenses/SpeechMOS-MIT.txt)。

本 benchmark 对这些上游模型的收录不代表上游作者对本项目或评测结果的认可。
