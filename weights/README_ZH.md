# UniFE 默认模型

本目录是 UniFE 默认推理权重的本地存放位置，供 SR 和 TSE 共用。GitHub 仓库提供模型配置和文件清单。

| 文件 | 用途 |
| --- | --- |
| `config.json` | Transformer 与 WavLM-STFT 融合特征网络的配置 |
| `model.safetensors` | 主模型参数 |
| `extractor.safetensors` | 自有特征网络参数，不含 WavLM |
| `wavlm.safetensors` | Microsoft WavLM-Base-Plus 参数；保留上游许可，见第三方声明 |
| `codec.safetensors` | HCodec 解码器与声学、语义码本参数；Apache-2.0 |
| `manifest.json` | 文件大小、校验值及许可信息 |

命令行 `inference.py` 默认读取本目录。Python 接口使用
`UniFE(weights_dir="weights", ...)`，相对路径以当前工作目录为基准。
完整示例和参数说明见[项目说明](../README_ZH.md)。

组件来源、上游许可和修改说明见
[第三方声明](../THIRD_PARTY_NOTICES.md)。
