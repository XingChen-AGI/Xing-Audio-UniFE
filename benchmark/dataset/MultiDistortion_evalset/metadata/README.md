# 固定清单说明

清单记录固定的素材和合成配方，所有运行时音频路径以构建后的 `data/` 为根。

| 文件 | 内容 |
| --- | --- |
| `manifest.jsonl` | 875 对输入和目标、失真步骤、素材、SNR/SIR、增益、丢包位置、卷积历史和波形约定 |
| `clean_manifest.jsonl` | 125 条干声的样本 ID、来源类别、说话人、路径、采样率及采样点数 |
| `noise_manifest.jsonl` | 166 个待从 DEMAND/NoiseX92 恢复的片段，含原采样率、通道、起点、长度及各处理阶段的内容约定 |
| `materials.jsonl` | 959 个通过 Hugging Face 分发的素材，相对路径同时定位 `materials/` 中的源和 `data/` 中的目标 |
| `downloads.json` | 17 个 DEMAND ZIP、15 个 NoiseX92 MAT 的来源 URL；DEMAND 保留官方文件大小和 MD5 |
| `degradation_config.json` | 来源配额、处理规则与参数范围 |

`clean_manifest.jsonl` 每条记录仅包含：

| 字段 | 内容 |
| --- | --- |
| `utt_id` | 样本 ID |
| `dataset` | 语音来源类别 |
| `spk_id` | 说话人 ID |
| `clean_file` | 固定干声的相对路径 |
| `sample_rate` | 采样率，固定为 16000 Hz |
| `frames` | 采样点数 |

`manifest.jsonl` 的主要字段：

- `utt_id`、`dataset`、`spk_id`：干声及说话人标识。
- `task`：七类失真条件之一。
- `clean_file`、`noisy_file`：构建后用于评测的相对路径。
- `frames`、`sample_rate`：配对长度与采样率。
- `recipe.steps`：完整且有序的输入合成步骤。
- `target_recipe`：混响两类的早期响应目标规则；其余条件无此字段。
- `source_clean_file`：混响条件所用的干声源。

构建脚本按清单核对素材、截取、重采样、PCM16 量化及合成波形。
