# Data Sources, Attribution, and Licenses

English · [简体中文](#数据来源署名与许可)

This document records the applicable terms for third-party data. Third-party audio remains subject to its source licenses. The Hugging Face dataset repository distributes Libri2Mix 16 kHz min test, the 16 kHz test splits of EARS-WHAM v2 and EARS-Reverb v2, fixed Libri2Mix enrollment audio, and MultiDistortion (MD) build materials. The MD build scripts are available on GitHub, and users synthesize the evaluation audio locally. [Download instructions](README.md#download-evaluation-audio-and-scoring-weights)

The [Noncommercial Research License](LICENSE) covers project-owned code and documentation, original manifests, and dataset organization, including the project-owned parts of the MD build package. The third-party materials below retain their source terms. Users obtain or build the PLC, WHAM, and WHAMR audio separately. GitHub provides the relevant scripts and fixed evaluation manifests.

## Libri2Mix

- The data recipe follows Joris Cosentino, Manuel Pariente, Samuele Cornell, Antoine Deleforge, and Emmanuel Vincent, *LibriMix: An Open-Source Dataset for Generalizable Speech Separation*, 2020. [Project](https://github.com/JorisCos/LibriMix) · [Paper](https://arxiv.org/abs/2005.11262)
- The speech comes from LibriSpeech, released by Vassil Panayotov and colleagues. LibriSpeech (c) 2014 by Vassil Panayotov. The corpus is licensed under CC BY 4.0. [Source](https://www.openslr.org/12/) · [Original notice](LICENSES/LibriSpeech-LICENSE.txt) · [Full license](LICENSES/CC-BY-4.0.txt)
- The noise comes from Gordon Wichern, Joe Antognini, Michael Flynn, Licheng Richard Zhu, Emmett McQuinn, Dwight Crow, Ethan Manilow, and Jonathan Le Roux, *WHAM!: Extending Speech Separation to Noisy Environments*, Interspeech 2019. WHAM is a joint project of MERL and Whisper. The noise is licensed under CC BY-NC 4.0. [Project](https://wham.whisper.ai/) · [Paper](https://arxiv.org/abs/1907.01160)

`s1`, `s2`, and `mix_clean` contain processed speech from LibriSpeech. `noise`, `mix_single`, and `mix_both` also use WHAM noise and are subject to its terms, including the noncommercial restriction. [WHAM noise license](LICENSES/CC-BY-NC-4.0.txt)

The six audio subdirectories of Libri2Mix `wav16k/min/test` are stored in `dataset/Libri2Mix/` with their original sample values and durations. The benchmark provides fixed pairing and enrollment manifests. Cite the source datasets and LibriMix when using them.

### Fixed Libri2Mix Enrollment

`dataset/Libri2Mix/enroll/` contains 66 reference recordings shared across 6,000 pairs in the two TSE conditions. They come from LibriSpeech test-clean and carry the LibriSpeech attribution and copyright above. Cite Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, *LibriSpeech: an ASR corpus based on public domain audio books*, ICASSP 2015.

The fixed CSV identifies FLAC recordings. The first five seconds of each selected recording are saved as 16 kHz mono PCM16 WAV. Cropping and format conversion preserve the original sampling rate, level, and selected samples. Both loading methods use the same PCM16 representation specified in the CSV. The audio can be redistributed and modified under CC BY 4.0, with the original attribution, license, and processing notice retained. The noncommercial research terms for the project-owned code apply separately. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## EARS-WHAM v2

- Julius Richter, Yi-Chiao Wu, Steven Krenn, Simon Welker, Bunlong Lay, Shinji Watanabe, Alexander Richard, and Timo Gerkmann, *EARS: An Anechoic Fullband Speech Dataset Benchmarked for Speech Enhancement and Dereverberation*, Interspeech 2024. [EARS](https://github.com/facebookresearch/ears_dataset) · [Benchmark](https://github.com/sp-uhh/ears_benchmark) · [Paper](https://arxiv.org/abs/2406.06185)
- The official EARS license and the EARS benchmark licensing notes identify CC BY-NC 4.0. Retain the WHAM noise attribution from the Libri2Mix section as well. [EARS LICENSE](https://github.com/facebookresearch/ears_dataset/blob/main/LICENSE) · [Full CC BY-NC 4.0 text](LICENSES/CC-BY-NC-4.0.txt)

The official recipe filters and mixes the audio at 48 kHz. The `--16k` option resamples both the input and clean reference to 16 kHz. The release preserves complete test utterances, speaker directories, and filenames. [Reconstruction commands](README.md#ears-wham-v2)

## EARS-Reverb v2 Test Split

- The speech and dataset recipe follow EARS under CC BY-NC 4.0. Retain the EARS attribution and paper citation.
- The test room impulse responses (RIRs) come from James Eaton, Nikolay D. Gaubitch, Alastair H. Moore, and Patrick A. Naylor, *Data Corpus for the IEEE-AASP Challenge on the Acoustic Characterization of Environments (ACE)*, DOI `10.5281/zenodo.6257551`. The official record lists `metadata.license.id` as `cc-by-4.0`. The upstream download script uses the ACE RIR archive from that record, and the test recipe draws its RIRs exclusively from ACE-Challenge. [Record](https://zenodo.org/records/6257551) · [License metadata](https://zenodo.org/api/records/6257551) · [Upstream download script](https://github.com/sp-uhh/ears_benchmark/blob/36dc8a88cb2ebf7cc746b51cf2b876bb570bc3e0/download_ears_reverb.sh) · [Full attribution](LICENSES/ACE-ATTRIBUTION.md) · [CC BY 4.0 text](LICENSES/CC-BY-4.0.txt)

The release contains the test audio in `dataset/EARS-Reverb/{reverberant,clean}`. The complete raw ACE package and the EARS training and validation splits are separate upstream resources. The source notes for MD document its processed RIRs. The EARS-Reverb recipe processes the RIRs and applies convolution, gain, and edge handling before writing 16 kHz mono FLOAT WAV. Retain the source, attribution, license, and modification notices for both EARS and ACE. Files containing EARS speech are subject to its noncommercial terms, and the ACE RIRs retain CC BY 4.0.

## PLC Challenge Data from Official Sources

The benchmark covers the PLC 2022 blind inputs and paired references and the PLC 2024 val v2 split. The official repository links to audio packages hosted separately. Its MIT license covers software and related documentation and omits an explicit grant for those external audio packages. The 2022 blind and reference archives contain no audio redistribution license. The 2024 val v2 README describes the data and formats and also omits an explicit grant of audio redistribution rights. [Official repository](https://github.com/microsoft/PLC-Challenge) · [Official LICENSE](https://github.com/microsoft/PLC-Challenge/blob/main/LICENSE)

GitHub provides official links, download and organization scripts, directory placeholders, and fixed evaluation manifests. Obtain the audio from the official source and follow the applicable terms. Mirroring requires explicit authorization that covers the audio in question. [Download and setup guide](README.md)

## Optional Datasets Built Locally

Users obtain a WSJ0 license and build WHAM and WHAMR locally. The Hugging Face release excludes WSJ0 and both mixture sets. For WHAMR, cite Matthew Maciejewski, Gordon Wichern, Emmett McQuinn, and Jonathan Le Roux, *WHAMR!: Noisy and Reverberant Single-Channel Speech Separation*, ICASSP 2020. [Paper](https://arxiv.org/abs/1910.10279)

Follow the source terms for corpus use and retain the upstream attribution, licenses, and disclaimers.

## MultiDistortion (MD) Dataset

Put the clean speech, RIRs, speech history, and WHAM noise excerpts from Hugging Face in `dataset/MultiDistortion_evalset/materials/`. GitHub provides the fixed synthesis manifests. Users obtain NoiseX92 and DEMAND material from the source sites. The scripts reconstruct the specified segments and generate the benchmark locally under `data/`. DEMAND permits redistribution under CC BY-SA 3.0. Generated audio remains subject to the licenses and compatibility conditions of the materials used.

`data/` and `work/` hold files for local construction and evaluation. [MD sources, attribution, processing, and redistribution scope](dataset/MultiDistortion_evalset/DATA_LICENSES.md)

---

# 数据来源、署名与许可

本文件分别记录第三方数据的适用条件，不以本项目主许可重新许可第三方音频。
Libri2Mix 16 kHz min test、EARS-WHAM v2 与 EARS-Reverb v2 的 16 kHz test、固定 Libri2Mix enrollment 以及 MD 构建素材，均通过 Hugging Face 数据集仓库分发。见[资源下载说明](README_ZH.md#下载评测音频与评分权重)。
MD 数据集的构建脚本位于 GitHub，合成音频由用户本地生成。

自有代码、文档及数据集原创清单和编排采用[非商业科研许可](LICENSE)，
其中明确包括 MD 数据集构建包的自有部分，不改变下面第三方材料的许可。
PLC、WHAM 和 WHAMR 的音频由用户自行获取或构建，GitHub 提供相应脚本及固定评测清单。

## Libri2Mix

- 数据配方：Joris Cosentino、Manuel Pariente、Samuele Cornell、Antoine Deleforge、
  Emmanuel Vincent，*LibriMix: An Open-Source Dataset for Generalizable Speech Separation*，2020。
  [项目](https://github.com/JorisCos/LibriMix)，[论文](https://arxiv.org/abs/2005.11262)。
- 语音源：Vassil Panayotov 等发布的 LibriSpeech；LibriSpeech (c) 2014 by Vassil Panayotov。
  [官方资源页](https://www.openslr.org/12/)，许可为 CC BY 4.0。
  原始声明见 [LibriSpeech-LICENSE.txt](LICENSES/LibriSpeech-LICENSE.txt)，
  完整许可见 [CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt)。
- 噪声源：Gordon Wichern、Joe Antognini、Michael Flynn、Licheng Richard Zhu、
  Emmett McQuinn、Dwight Crow、Ethan Manilow、Jonathan Le Roux，
  *WHAM!: Extending Speech Separation to Noisy Environments*，Interspeech 2019。
  WHAM 为 MERL 与 Whisper 联合项目，[官网](https://wham.whisper.ai/)，
  [论文](https://arxiv.org/abs/1907.01160)，噪声采用 CC BY-NC 4.0。

`s1`、`s2` 和 `mix_clean` 为 LibriSpeech 来源的处理语音；`noise`、`mix_single`、
`mix_both` 涉及 WHAM 噪声，需同时遵守来源条件，包括非商业限制。
WHAM 噪声许可见 [CC-BY-NC-4.0.txt](LICENSES/CC-BY-NC-4.0.txt)。

Libri2Mix `wav16k/min/test` 的六个音频子目录保存于 `dataset/Libri2Mix/`，保持原有采样值与时长。
本 benchmark 提供固定配对和 enrollment 清单；使用时请引用源数据及 LibriMix。

### 固定 Libri2Mix enrollment

`dataset/Libri2Mix/enroll/` 提供 66 条共享参考语音，覆盖两个 TSE 条件的 6000 条配对。
来源为 LibriSpeech test-clean，版权与署名沿用上文 LibriSpeech 声明；引用
Vassil Panayotov、Guoguo Chen、Daniel Povey、Sanjeev Khudanpur，
*LibriSpeech: an ASR corpus based on public domain audio books*，ICASSP 2015。

处理为按固定 CSV 从 FLAC 裁出前 5 秒并转为 PCM16 WAV，保持 16 kHz 单声道；
没有重采样、增益处理、补零或拼接。两种加载方式均使用 CSV 指定的同一 PCM16 表示。
该目录音频沿用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，
允许按其条件再分发与修改；保留原始署名、许可和上述处理说明，
不将本项目自有代码的非商业科研限制附加到这些第三方音频上。

## EARS-WHAM v2

- Julius Richter、Yi-Chiao Wu、Steven Krenn、Simon Welker、Bunlong Lay、
  Shinji Watanabe、Alexander Richard、Timo Gerkmann，
  *EARS: An Anechoic Fullband Speech Dataset Benchmarked for Speech Enhancement and Dereverberation*，
  Interspeech 2024。
  [EARS](https://github.com/facebookresearch/ears_dataset)，
  [benchmark](https://github.com/sp-uhh/ears_benchmark)，
  [论文](https://arxiv.org/abs/2406.06185)。
- EARS 官方 [LICENSE](https://github.com/facebookresearch/ears_dataset/blob/main/LICENSE)
  以及 EARS benchmark 的许可说明指向 CC BY-NC 4.0；噪声同时保留上节 WHAM 署名。
  完整许可见 [CC-BY-NC-4.0.txt](LICENSES/CC-BY-NC-4.0.txt)。

音频按官方配方在 48 kHz 完成滤波和混合，再通过 `--16k` 对输入与 clean 同步重采样到 16 kHz。
发布的音频保留完整测试语句、说话人目录和文件名。重建命令见 [README](README_ZH.md#ears-wham-v2)。

## EARS-Reverb v2 测试分区

- 语音及数据集配方：与上节 EARS 相同，遵守 CC BY-NC 4.0，保留 EARS 作者署名和论文引用。
- 测试所用 RIR：James Eaton、Nikolay D. Gaubitch、Alastair H. Moore、Patrick A. Naylor，
  *Data Corpus for the IEEE-AASP Challenge on the Acoustic Characterization of Environments (ACE)*。
  [官方记录](https://zenodo.org/records/6257551)，DOI：10.5281/zenodo.6257551。
  该记录的[官方许可元数据](https://zenodo.org/api/records/6257551)中
  `metadata.license.id` 为 `cc-by-4.0`。上游
  [下载脚本](https://github.com/sp-uhh/ears_benchmark/blob/36dc8a88cb2ebf7cc746b51cf2b876bb570bc3e0/download_ears_reverb.sh)
  使用该记录的 ACE RIR 压缩包；测试配方的 RIR 池仅来自 ACE-Challenge。
  完整署名和引用见 [ACE-ATTRIBUTION.md](LICENSES/ACE-ATTRIBUTION.md)，
  许可全文见 [CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt)。

EARS-Reverb 子目录提供 `dataset/EARS-Reverb/{reverberant,clean}` 测试音频，
不提供 ACE 完整原始数据包或 EARS 训练、验证分区。MD 数据集中的处理后 RIR 另见其来源说明。
混响音频按配方完成 RIR 处理、卷积、增益及边缘处理，保存为 16 kHz 单声道 FLOAT WAV。
使用者应同时保留 EARS 与 ACE 的来源、署名、许可及修改声明；
涉及 EARS 语音的文件遵守其非商业条件，ACE RIR 保留 CC BY 4.0。

## PLC Challenge：从官方来源获取

适用范围为 PLC 2022 blind 输入与配对 reference、PLC 2024 val v2。
[官方仓库](https://github.com/microsoft/PLC-Challenge)提供外部音频包下载入口，
其 [LICENSE](https://github.com/microsoft/PLC-Challenge/blob/main/LICENSE) 为 MIT，
文本适用于软件及相关文档，没有明确声明覆盖这些仓库外的音频包。
2022 blind、reference 包内没有音频再分发许可文件；2024 val v2 的 README
介绍数据内容和格式，也未明确授予音频再分发权。

GitHub 提供官方链接、下载与整理脚本、目录占位及固定评测清单。
直接下载链接、安装后的目录布局和使用命令见 [README_ZH.md](README_ZH.md)。
用户从官方来源获取数据并按适用条件使用；如需镜像分发，应先取得明确覆盖对应音频的授权。

## 仅提供构建流程的可选数据

- WHAM、WHAMR：用户自行取得 WSJ0 授权并本地构建。Hugging Face 发布范围不包括 WSJ0 或这两套混合音频。
  WHAMR 引用 Matthew Maciejewski、Gordon Wichern、Emmett McQuinn、Jonathan Le Roux，
  *WHAMR!: Noisy and Reverberant Single-Channel Speech Separation*，ICASSP 2020，
  [论文](https://arxiv.org/abs/1910.10279)。

语料使用须遵守来源授权，并保留上游署名、许可及免责声明。

## MultiDistortion（MD）数据集

从 Hugging Face 下载的干声、RIR、语音历史和 WHAM 噪声片段放在 `dataset/MultiDistortion_evalset/materials/`。
固定合成清单位于 GitHub。NoiseX92、DEMAND 的音频及片段由用户从来源网站获取，脚本按清单恢复并在 `data/` 本地生成。
DEMAND 允许在 CC BY-SA 3.0 条件下再分发，构建结果仍须遵守各素材的许可及兼容条件。
详细来源、署名、处理及再分发范围见
[MD 数据集来源与许可](dataset/MultiDistortion_evalset/DATA_LICENSES.md)。
`data/`、`work/` 用于存放本地构建和评测所需的文件。
