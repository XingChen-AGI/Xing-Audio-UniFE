# 固定的 TSE enrollment manifest

这些 CSV 固定每个混合样本的 enrollment 源文件与裁剪区间，使用相对路径定位音频。
每个 mixture 的目标固定为 s1（WHAMR 为 s1_anechoic）。

## 文件与覆盖范围

| 范围 | 数据集与条件 | CSV | 行数 |
| --- | --- | --- | --- |
| 主评测 | Libri2Mix test min / mix_clean | [libri2mix_mix_clean.csv](libri2mix_mix_clean.csv) | 3000 |
| 主评测 | Libri2Mix test min / mix_both | [libri2mix_mix_both.csv](libri2mix_mix_both.csv) | 3000 |
| 可选扩展 | WHAM min tt / mix_clean | [wham_mix_clean.csv](wham_mix_clean.csv) | 3000 |
| 可选扩展 | WHAM min tt / mix_both | [wham_mix_both.csv](wham_mix_both.csv) | 3000 |
| 可选扩展 | WHAMR min tt / mix_clean_reverb | [whamr_mix_clean_reverb.csv](whamr_mix_clean_reverb.csv) | 3000 |
| 可选扩展 | WHAMR min tt / mix_both_reverb | [whamr_mix_both_reverb.csv](whamr_mix_both_reverb.csv) | 3000 |

Libri2Mix、WHAM、WHAMR 分别使用 66、31、31 个不同的 enrollment 源文件。
同一数据集的两种条件对相同 mixture 使用同一原始片段。
`mix_single` 是单说话人语音恢复任务，不使用 enrollment。
EARS、PLC 和 MD 数据集的评测任务也不使用 enrollment。

## 两种使用方式

从 Hugging Face [下载评测音频](../../../README_ZH.md#下载评测音频与评分权重)后，Libri2Mix 的固定参考语音位于 `dataset/Libri2Mix/enroll/<enroll_utterance_id>.wav`。
准备脚本及 UniFE 专用串联示例默认 `--enrollment-mode provided`，按本 CSV 查找音频并核验 PCM16
采样值，无需 LibriSpeech。可用 `--enroll-dir` 指向另一份相同音频。

独立复现时选择 `--enrollment-mode rebuild --librispeech-root /path/to/LibriSpeech`，
由同一 CSV 从 test-clean 重建；也可使用 `scripts/prepare_enrollment.py` 独立恢复整套 66 条。
两种方式均将固定的 5 秒 PCM16 文件放入工作目录，产生相同的模型输入采样值。
音频说明与许可见 [固定 enroll 目录](../../Libri2Mix/enroll/README.md)。
WHAM/WHAMR 的 enrollment 由用户已获授权并生成的数据恢复。

## 选取规则

enrollment 与目标属于同一说话人，来自另一条至少 5 秒的语句，截取其开头 5 秒。
排除混合物中的目标与干扰语句。同一原始语句的不同混合或增益版本不算不同语句。
复现时直接使用 CSV 指定的文件和区间，无需重新扫描语料选择候选。

## CSV 字段

| 字段 | 含义 |
| --- | --- |
| `dataset, split, condition, mixture_id` | 唯一识别每个条件下的混合样本 |
| `mixture_relpath, target_relpath` | 官方配方中相对 `wav16k/min` 的路径，含 `test/` 或 `tt/`；加载脚本映射到精简目录 |
| `target_utterance_id, interferer_utterance_id, target_speaker_id` | 原始语句及目标说话人 ID，用于检查误配和片段泄漏 |
| `enroll_source_corpus, enroll_source_relpath, enroll_utterance_id` | enrollment 来自哪套语料、哪个文件和哪条原始语句 |
| `source_sample_rate` | 起止采样点所对应的原始文件采样率 |
| `start_sample, end_sample` | 精确切片区间 `[start_sample, end_sample)`，结束点不包含在内 |
| `start_sec, end_sec, duration_sec` | 上述采样点换算为秒，便于人工阅读；重建以采样点为准 |
| `enroll_sample_rate, enroll_num_samples, saved_enroll_subtype` | PCM16 enrollment 的采样率、采样点数及编码格式 |
| `source_file_sha256` | enrollment 源文件字节指纹；重封装 FLAC 可能使此值变化 |
| `source_segment_float32_sha256` | 原始文件按 float32 解码后、重采样前片段的 little-endian float32 指纹 |
| `saved_enroll_pcm16_sha256` | PCM16 enrollment 的 little-endian int16 采样值指纹，不含 WAV 文件头 |
| `verification` | `saved_audio_sample_exact` 表示原始片段转换为 PCM16 后与该指纹一致 |

六份 CSV 中起止点均为 `0, 80000`，源和输出采样率均为 16000 Hz，
即 `[0, 5)` 秒，共 80000 个采样点，没有补零或重复拼接。

## 从原始文件恢复片段

路径根目录由使用者自行提供，CSV 保留原官方配方的路径写法：

- Libri2Mix 的 `enroll_source_relpath` 相对 **LibriSpeech 根目录**，例如
  `test-clean/4077/13751/4077-13751-0000.flac`。所有源文件都在 test-clean。
- WHAM 的该字段保留原配方的 `tt/s1` 或 `tt/s2`；使用精简目录 `dataset/WHAM/` 时，由加载脚本移除 `tt/` 前缀。
- WHAMR 的该字段保留 `tt/s1_anechoic` 或 `tt/s2_anechoic`；使用精简目录 `dataset/WHAMR/` 时，同样由加载脚本移除 `tt/` 前缀。
  源文件须为按官方配方缩放、裁剪后的纯净语音。

恢复时使用准备脚本或 [prepare_enrollment.py](../../../scripts/prepare_enrollment.py)，
无需自行选择语句或转换音频。WHAM/WHAMR 源文件可能为浮点 WAV，脚本统一转换为 CSV
约定的 PCM16 表示，并核验采样值。

## 来源与许可

LibriSpeech 采用 [CC BY 4.0](https://www.openslr.org/12/)。WHAM/WHAMR 的使用者
仍需自行取得适用的 WSJ0 授权；定位清单不授予原始语料使用权。
数据来源、署名及许可见 [DATA_LICENSES.md](../../../DATA_LICENSES.md)。
