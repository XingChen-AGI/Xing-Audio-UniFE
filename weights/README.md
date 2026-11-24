---
pipeline_tag: audio-to-audio
tags:
  - speech-enhancement
  - speech-restoration
  - target-speaker-extraction
---

# UniFE Default Model

[简体中文](README_ZH.md)

This directory holds the default UniFE inference weights for speech restoration (SR) and target-speaker extraction (TSE). The GitHub repository provides the model configuration and file manifest. Follow the [download instructions](../README.md#download-model-weights) to get the four `.safetensors` files from Hugging Face, then place them alongside `config.json`.

| File | Description |
| --- | --- |
| `config.json` | Configuration for the Transformer and the WavLM-STFT feature fusion network |
| `model.safetensors` | Main model parameters |
| `extractor.safetensors` | UniFE feature extractor parameters, excluding WavLM |
| `wavlm.safetensors` | Microsoft WavLM-Base-Plus parameters under the original upstream license. See the third-party notices. |
| `codec.safetensors` | HCodec decoder and acoustic and semantic codebook parameters, licensed under Apache-2.0 |
| `manifest.json` | File sizes, checksums, and license information |

The `inference.py` command-line script loads weights from this directory by default. For the Python API, use `UniFE(weights_dir="weights", ...)`. Relative paths are resolved from the current working directory. See the [project README](../README.md) for complete examples and parameter descriptions.

See the [third-party notices](../THIRD_PARTY_NOTICES.md) for component sources, upstream licenses, and modification details.
