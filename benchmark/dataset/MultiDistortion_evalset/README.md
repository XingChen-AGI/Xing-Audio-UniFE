# MultiDistortion（MD）数据集构建与使用

MultiDistortion（MD）数据集是基于公开数据集中录音质量较高的干净语音构建的多失真测试集，
用于评估语音恢复模型在不同失真条件下的表现。
干声来自 **AIShell3、ABCS AC、EARS、VCTK 和 Libri2Mix S1**，每套语料各 25 条，
共 125 条；每条干声对应七类失真，共 **875 对输入与参考音频**。
音频为 16 kHz、单声道、PCM16，时长为 8～12 秒。

七类失真包括 **加噪、混响、说话人干扰、限带、削波、丢包和联合失真**。
联合失真同时包含前六种处理。噪声来自 DEMAND、WHAM 和 NoiseX92，
房间脉冲响应（RIR）来自 OpenSLR SLR26、SLR28 和 ACE；具体参数及恢复目标见后文
[固定处理协议](#固定处理协议)。

本目录提供以下构建内容：

- **从 Hugging Face 下载的素材**：125 条已处理干声、250 个 RIR、500 条卷积历史和 84 个 WHAM 噪声片段。
- **固定清单与脚本**：音频来源、配对、素材选取、处理参数，以及下载、预处理、合成和验证工具。
- **需要下载的素材**：DEMAND 和 NoiseX92 噪声，由脚本从来源网站下载并在本地处理，
  获取方式见后文[一键构建](#一键构建)；已有原始噪声时可按
  [离线构建](#已有原始噪声时离线构建)复用。无需另行下载五套完整语音库或 RIR 数据库。

运行脚本后，完整的输入与参考音频统一生成到本目录的 **`data/`**。
构建只需要 CPU，无需 PyTorch、CUDA 或评分模型。

## 环境准备

以下命令从 `UniFE/benchmark/` 执行。建议单独创建合成环境，避免改变已有评分环境：

```bash
conda create -n unife-md python=3.12 pip -y
conda activate unife-md
python -m pip install -r dataset/MultiDistortion_evalset/requirements.txt
```

适用于 Linux，脚本检查依赖版本以保持重采样及合成结果一致。SoundFile 的 Linux wheel 通常已包含
libsndfile；若平台缺少该库，可用 `conda install -c conda-forge libsndfile` 安装。

构建前请按[评测资源下载说明](../../README_ZH.md#下载评测音频与评分权重)将 WAV 素材下载到 `dataset/MultiDistortion_evalset/materials/`。单独构建 MD 时，下载命令可以只保留 MD 素材的匹配项。

## 一键构建

```bash
python dataset/MultiDistortion_evalset/build.py --workers 8
```

按顺序完成：

1. 从来源网站下载 17 个 DEMAND 16 kHz ZIP 和 15 个 NoiseX92 MAT 文件。
2. 解压实际使用的 DEMAND 通道，将 NoiseX92 MAT 恢复为原采样率 WAV，按清单截取并重采样，得到 166 个固定噪声片段。
3. 安装从 Hugging Face 下载的素材，合成 875 对输入与目标，核对格式、长度、配方、素材及波形内容。

下载入口为 [DEMAND 官方 Zenodo](https://zenodo.org/records/1227121) 和
[SPIB NoiseX92 来源页](https://spib.linse.ufsc.br/noise.html)。具体文件链接固定在
[metadata/downloads.json](metadata/downloads.json)。下载器支持部分下载续传；
网络暂时失败可再次执行原命令。合成会检查并复用已完成且正确的文件。
文件与清单不符时会报错，请核对来源或使用新输出目录。

DEMAND 下载约 1.8 GB，NoiseX92 另需下载对应 MAT；解压缓存和生成数据还会占用磁盘。
默认最多并行下载 4 个文件，来源网站速度较慢时终端会持续显示已下载大小。
可使用 `--download-workers 2` 调整下载并发，`--workers` 控制合成进程数。

若只想查看将下载的文件和来源，不访问网络：

```bash
python dataset/MultiDistortion_evalset/scripts/download_noise.py --list
```

## 已有原始噪声时离线构建

DEMAND 根目录应包含 `OHALLWAY_16k/OHALLWAY/ch05.wav` 等归档解压后的路径。
NoiseX92 根目录应直接包含 `babble.wav`、`factory1.wav` 等 **19,980 Hz 原始 WAV**：

```bash
python dataset/MultiDistortion_evalset/build.py \
  --skip-download \
  --demand-root /path/to/DEMAND/16k \
  --noisex-root /path/to/NoiseX-92 \
  --workers 8
```

不要提前对 NoiseX92 进行整条重采样、峰值归一化或重新编码。脚本会对截取后的原始采样值核验，
版本不一致时明确失败。也可仅指定一套已有的噪声库，另一套仍自动下载；此时省略 `--skip-download`。

## 分步运行

以下三条命令与一键入口对应，默认路径完全一致：

```bash
# 1. 下载原始噪声，默认保存到本目录 work/downloads/
python dataset/MultiDistortion_evalset/scripts/download_noise.py

# 2. 解压、恢复原采样率，并重建固定的 16 kHz 噪声片段
python dataset/MultiDistortion_evalset/scripts/prepare_noise.py

# 3. 安装下载的构建素材，合成并验证全部样本
python dataset/MultiDistortion_evalset/scripts/synthesize.py --workers 8
```

`--data-dir` 可更改最终输出目录；`--download-dir`、`--source-dir` 可更改下载及解压缓存。
一键入口会把这些路径传给各阶段。单独运行时，要给涉及该路径的每条命令传入一致的参数。

## 目录和音频配对

```text
MultiDistortion_evalset/
├── README.md / LICENSE / DATA_LICENSES.md / LICENSES/
├── build.py / requirements.txt
├── metadata/                   # 固定素材、下载及合成清单
├── materials/                  # 干声、RIR、WHAM 噪声和卷积历史
├── scripts/                    # 下载、处理、合成与验证
├── work/                       # 下载及计算缓存
└── data/                       # 本地构建结果
    ├── clean/                  # 125 条干声
    ├── <失真条件>/{clean,noisy}/ # 七类条件，各 125 对
    ├── assets/{noise,rir}/
    ├── history/                # 含仅目标说话人历史的 target/
    └── metadata.jsonl
```

各清单的字段说明见 [metadata/README.md](metadata/README.md)。

例如，`data/denoising/clean/AIShell3_01_SSB0717_clean.wav` 与
`data/denoising/noisy/AIShell3_01_SSB0717_noisy.wav` 是一对。
以 `data/metadata.jsonl` 的 `clean_file`、`noisy_file` 定位配对，路径均相对于 `data/`。
每个条件另外提供 `manifest.jsonl`；其中路径仍相对于 `data/`，不是该条件子目录。

所有生成音频为 **16 kHz、单声道、PCM16**，一对输入和目标的采样点数相同，时长为 8～12 秒。
干声来源为 AIShell3、ABCS AC、EARS、VCTK、Libri2Mix S1，各 25 条；同一干声用于七类失真。
干扰条件以恢复主说话人为目标，无需 enrollment。

## 固定处理协议

| 条件 | 输入处理 | 恢复目标 |
| --- | --- | --- |
| `denoising` | DEMAND、WHAM、NoiseX92 加噪，活动段 SNR −5～15 dB | 干声 |
| `dereverberation` | 完整 RIR 卷积 | 仅目标语音的峰后 5 ms 早期响应 |
| `interference` | 同语料不同说话人，活动段 SIR 15～25 dB | 干声 |
| `bandwidth_limitation` | 降至 4 或 8 kHz 后恢复 16 kHz，`soxr_hq` | 干声 |
| `clipping` | 按固定上下分位数削波 | 干声 |
| `packet_loss` | 每包 20 ms、丢包率 5%～25%、最多连续 10 包 | 干声 |
| `combined` | 干扰→混响→加噪，再按固定顺序执行限带、削波、丢包 | 仅目标语音的峰后 5 ms 早期响应 |

已提供的干声完成了裁剪或同说话人拼接、70 Hz 二阶 Butterworth 单向高通和 PCM16 保存，
构建时不会再次高通。噪声按三套库平衡分配：DEMAND 83、WHAM 84、NoiseX92 83。

NoiseX92 的处理顺序是：读取原始采样率 → 按原始采样点截取 → 以
`scipy.signal.resample_poly`、`window=('kaiser', 5.0)`、`padtype='constant'` 重采样到 16 kHz
→ 截到清单长度 → PCM16 量化。先重采样整条噪声再截取会改变边界，不能用来替代此流程。
DEMAND 下载的是 16 kHz 版本，保持原采样率。

250 个 RIR 中，125 个为 OpenSLR SLR26/SLR28 模拟响应，125 个为 ACE 实测响应。
下载的 RIR 已按 Schroeder 能量规则截尾、缩放、量化，再删除首个最大绝对峰之前的部分。
卷积核从该峰开始，目标只保留峰后 5 ms，输入和目标共用同一幅度比例及时间原点。
下载的语音历史覆盖核长减一的样本；目标历史不含干扰说话人。无需用户再处理 RIR 或生成语音历史。

所有素材、随机参数、混合增益、丢包位置和处理顺序均已冻结，构建不重新抽样。
保存时仅将绝对峰值超过 1 的波形缩放到 0.8；随后按最近偶数舍入量化为 PCM16，不添加抖动。

## 验证与续建

中断后再次运行原命令即可。只验证已生成数据：

```bash
python dataset/MultiDistortion_evalset/build.py --verify-only

# 对全部 875 条输入逐条重新计算，并核对全部早期响应目标
python dataset/MultiDistortion_evalset/build.py --verify-only --full-replay
```

验证检查每条件数量、来源配额、采样率、声道、PCM16、长度、音频内容、RIR 配额及配方。

## 素材筛选与评分范围

干声通过 DNSMOS、UTMOS 和试听筛选。

构建后的数据用于 benchmark 主评测：
`--datasets main`、`--datasets all` 均包含 MD 数据集，也可用 `--datasets md` 单独评测。
默认从 `data/` 加载 875 对输入和目标，输出到 `output/wav/<模型名>/MultiDistortion_evalset/<条件>/`。
AIShell3、ABCS 使用中文解码和字符级 CER，不做中文分词；其他来源使用英文解码和词级 WER。
报告合为一列 WER/CER，英文按词、中文按字累计 N、S、D、I，按 `Σ(S+D+I) / ΣN` 汇总；
完整步骤见 [主 README](../../README_ZH.md)，指标定义见 [METRICS.md](../../METRICS.md)。

## 来源与许可

自有构建代码、文档、原创清单、合成配置及数据集选择与编排采用 benchmark 的
[非商业科研许可](LICENSE)，本目录保留同文副本，独立分发时仍可查阅。
第三方音频及 RIR 适用各自许可；来源、署名、处理说明及再分发条件见
[DATA_LICENSES.md](DATA_LICENSES.md)。
