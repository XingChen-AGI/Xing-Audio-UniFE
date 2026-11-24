# MultiDistortion（MD）数据集来源、署名与许可

自有构建代码、文档、原创清单、合成配置及数据集选择与编排采用 benchmark 的
[非商业科研许可](LICENSE)，本目录的 LICENSE 与主许可内容相同。
第三方材料及合成音频中的第三方内容继续适用来源许可，不由主许可替代。
下列构建素材通过 Hugging Face 数据集仓库发布，获取方式见[评测资源下载说明](../../README_ZH.md#下载评测音频与评分权重)。

## 语音及处理

发布的干声共 125 条，各来源 25 条；另提供混响所需的目标及干扰语音历史。
处理包括截取、同说话人短句拼接及 0.5 秒静音、高通、重采样与 PCM16 表示，
干声的来源类别和素材路径见 `metadata/clean_manifest.jsonl`。使用时保留下面来源、原许可、引用及修改说明。

| 来源 | 作者／提供方 | 许可及入口 |
| --- | --- | --- |
| AISHELL-3 | Yao Shi、Hui Bu、Xin Xu、Shaoji Zhang、Ming Li；北京希尔贝壳科技 | [OpenSLR SLR93，Apache-2.0](https://www.openslr.org/93/)；副本见 `LICENSES/Apache-2.0.txt` |
| ABCS AC | Mou Wang、Junqi Chen、Xiao-Lei Zhang、Susanto Rahardja | [作者项目](https://github.com/wangmou21/abcs)；按本项目提供方已确认的授权提供；第三方后续使用及再分发范围仍以相应授权为准，不由本项目代码许可替代 |
| EARS | Julius Richter、Yi-Chiao Wu、Steven Krenn、Simon Welker、Bunlong Lay、Shinji Watanabe、Alexander Richard、Timo Gerkmann | [EARS，CC BY-NC 4.0](https://github.com/facebookresearch/ears_dataset/blob/main/LICENSE)；副本见 `LICENSES/CC-BY-NC-4.0.txt` |
| VCTK | Junichi Yamagishi、Christophe Veaux、Kirsten MacDonald；爱丁堡大学 CSTR | [VCTK 0.92](https://datashare.ed.ac.uk/handle/10283/3443)，CC BY 4.0；副本见 `LICENSES/CC-BY-4.0.txt` |
| Libri2Mix S1 | Joris Cosentino、Manuel Pariente、Samuele Cornell、Antoine Deleforge、Emmanuel Vincent；语音源为 Vassil Panayotov 等的 LibriSpeech | [LibriMix 配方](https://github.com/JorisCos/LibriMix)、[LibriSpeech，CC BY 4.0](https://www.openslr.org/12/)；这里只使用 S1 干声，不含 WSJ0 |

引用相应数据集论文。ABCS：*End-to-end Multi-modal Speech Recognition On An Air and Bone Conducted Speech Corpus*，
DOI 10.1109/TASLP.2022.3224305；EARS：*EARS: An Anechoic Fullband Speech Dataset Benchmarked for Speech Enhancement and Dereverberation*，Interspeech 2024；
LibriSpeech：*LibriSpeech: an ASR corpus based on public domain audio books*，ICASSP 2015；LibriMix：*LibriMix: An Open-Source Dataset for Generalizable Speech Separation*，2020。

## WHAM 噪声片段

提供 84 个实际使用的 WHAM `tt` 噪声片段，已经截取并保存为 16 kHz 单声道 PCM16。
来源为 MERL 与 Whisper 的 WHAM!，采用 [CC BY-NC 4.0](https://wham.whisper.ai/)。
署名：Gordon Wichern、Joe Antognini、Michael Flynn、Licheng Richard Zhu、Emmett McQuinn、Dwight Crow、Ethan Manilow、Jonathan Le Roux。
引用 *WHAM!: Extending Speech Separation to Noisy Environments*，Interspeech 2019。
不包含 WSJ0 语音；素材原始文件、通道及起止点保留在清单中。

## RIR

- 模拟 RIR 70 个来自 [OpenSLR SLR26](https://www.openslr.org/26/)，55 个来自 [SLR28](https://www.openslr.org/28/)，
  官方标注 Apache-2.0。引用 Tom Ko、Vijayaditya Peddinti、Daniel Povey、Michael L. Seltzer、Sanjeev Khudanpur，
  *A Study on Data Augmentation of Reverberant Speech for Robust Speech Recognition*，ICASSP 2017。
- 实测 RIR 125 个来自 [ACE 官方记录](https://zenodo.org/records/6257551)，CC BY 4.0。
  作者 James Eaton、Nikolay D. Gaubitch、Alastair H. Moore、Patrick A. Naylor；引用
  *Estimation of room acoustic parameters: The ACE Challenge*，IEEE/ACM TASLP，2016。
  只从 EARS-Reverb v2 的测试来源池选取文件／通道，不包含其他分区的 RIR。

RIR 已完成通道选择、必要的 16 kHz 重采样、Schroeder 能量截取、峰值处理、PCM16 量化和峰前删除。
处理参数及来源记录见 `metadata/manifest.jsonl`。

## 用户自行下载的噪声

- **DEMAND**：Joachim Thiemann、Nobutaka Ito、Emmanuel Vincent，
  [官方记录](https://zenodo.org/records/1227121)，DOI 10.5281/zenodo.1227121，**CC BY-SA 3.0**。
  本包提供官方下载及本地重建流程；共享相关材料时须遵守 CC BY-SA 3.0。
  使用或共享涉及其素材的改编作品仍须处理相同方式共享、署名及许可兼容要求。
  许可副本见 `LICENSES/CC-BY-SA-3.0.txt`。
- **NoiseX92／SPIB NOISE-ROM-0**：[来源与版权声明](https://spib.linse.ufsc.br/noise.html)，
  由 TNO Institute for Perception 与 RSRE Speech Research Unit 提供，页面注明 TNO 版权。
  本包未确认覆盖音频再分发的独立授权，因此不附带其原始 MAT、WAV 或裁剪片段。
  用户按来源的适用条件获取和使用，公开下载入口本身不代表本项目取得再许可权。

用户本地合成并不会取消上游条款。尤其 EARS 的非商业条件与 DEMAND 的相同方式共享条件，
在混音构成改编作品时存在需要解决的兼容问题；本工具不授予额外权利。
**构建得到的 `data/` 供用户按适用条件本地评测，不属于本构建包承诺可整包再分发的内容。**
如需公开镜像全部合成音频，应先取得兼容授权或更换相关素材。
