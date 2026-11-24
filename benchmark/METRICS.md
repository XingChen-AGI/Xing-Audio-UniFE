# Evaluation Metrics and Computation Protocol

English · [简体中文](#评测指标与计算口径)

The evaluation uses nine metric categories: WER/CER, PESQ-WB, STOI, LLR, DNSMOS OVRL, UTMOS, SpeechBERT-F1, LPS, and Speaker-sim.

## Environment and Scoring Models

Set up the Conda environment with the pinned dependencies. [Environment setup](README.md#environment-setup) · [requirements-eval.txt](requirements-eval.txt)

Scoring models are stored in `evaluation/models/`. Use the following commands to preview and download the required files.

```bash
python evaluation/download_models.py --dry-run
python evaluation/download_models.py
```

The downloader uses pinned upstream revisions. Scoring loads the models locally. [Model sources and licenses](evaluation/README.md)

To use other local paths, pass a JSON file with `--model-config`.

```json
{
  "dnsmos": "/path/to/sig_bak_ovr.onnx",
  "utmos_source": "/path/to/SpeechMOS-source",
  "utmos_checkpoint": "/path/to/utmos22_strong_step7459_v1.pt",
  "speechbert": "/path/to/wavlm-large",
  "lps": "/path/to/wav2vec2-lv-60-espeak-cv-ft",
  "speaker": "/path/to/wavlm-base-plus-sv",
  "whisper": "/path/to/whisper-large-v3"
}
```

Resolve relative paths from the directory containing the configuration file. Use the same scoring models, weight versions, and dependency environment across systems you compare. The evaluation reports record this information.

## Nine Metrics

| Metric | Direction | Computation |
| --- | --- | --- |
| WER/CER | Lower is better | Whisper large-v3 transcribes the reference audio and system output separately. Compute word error rate for English and character error rate for Chinese. |
| PESQ-WB (`pesq_wb`) | Higher is better | `pesq==0.0.4` in 16 kHz wideband mode using `pesq(16000, reference, enhanced, 'wb')`. |
| STOI (`stoi`) | Higher is better | `pystoi==0.4.1` with `extended=False`. |
| LLR (`llr`) | Lower is better | LPC-based log-likelihood ratio with a 30 ms Hann window, 7.5 ms hop, and 16th-order LPC. |
| DNSMOS OVRL (`dnsmos_ovrl`) | Higher is better | DNSMOS P.835 non-personalized `sig_bak_ovr.onnx` model, using the calibrated overall quality score. |
| UTMOS (`utmos`) | Higher is better | UTMOS22 strong from SpeechMOS v1.2.0, using `utmos22_strong_step7459_v1.pt`. |
| SpeechBERT-F1 (`speechbert_f1`) | Higher is better | Match WavLM-large layer 14 features by maximum cosine similarity, then take the harmonic mean of precision and recall. |
| LPS (`lps`) | Higher is better | Extract phonemes with wav2vec2-lv-60-espeak-cv-ft, remove spaces, and compute `1 - distance / len(reference)` using Unicode edit distance. |
| Speaker-sim (`speaker_sim`) | Higher is better | Extract 512-dimensional X-Vectors for the reference and system output with wavlm-base-plus-sv, normalize them, and compute cosine similarity. |

### WER/CER

The reference text is Whisper large-v3's transcription of the clean reference audio. The manifest specifies the language of each sample. In the MD dataset, AIShell3 and ABCS use `language=zh` and character-level CER. English uses `en` and word-level WER. Reports show both as **WER/CER**, aggregating counts within each condition or dataset as follows.

`WER/CER = Σ(S + D + I) / ΣN`

N is the number of reference words or characters. S, D, and I are substitutions, deletions, and insertions. Mixed Chinese and English conditions use the same aggregation. Structured results store error rates as decimal fractions, which can exceed 1. See `per_file.csv` for per-file counts and `metric_details.jsonl` for raw and normalized transcripts.

MD transcripts use NFKC normalization and casefolding, and curved apostrophes are converted to straight apostrophes. Chinese normalization retains characters satisfying `isalnum()` and ignores spaces and punctuation. English tokenization uses `[^\W_]+(?:'[^\W_]+)*`. Other English datasets use Whisper's `EnglishTextNormalizer`. ASR processes the complete audio. MD inputs up to 30 seconds are padded with silence to 30 seconds, and longer inputs use native long-form transcription.

Whisper runs in FP32 with seed 0, greedy decoding, and deterministic algorithms. Sampling, TF32, and cuDNN autotuning are disabled. The `asr_settings` field in `summary.json` records these settings. Use the same audio, model, dependency versions, and GPU model when repeating an experiment. Hardware, driver, or software changes can affect results. To independently recompute reference transcripts, use a new report directory with `--no-reference-cache`.

### Other Metric Details

- **DNSMOS OVRL** uses a 9.01-second window and a one-second hop. Short audio is repeated until it reaches at least 9.01 seconds. The OVRL calibration coefficients are `[-0.06766283, 1.11546468, 0.04602535]`.
- **SpeechBERT-F1** matches all audio frames. Maximum similarities are computed in blocks.
- **LPS** computes edit distance on phoneme strings after spaces are removed. Scores can be negative.
- **LLR** takes the reference waveform first. LPC autocorrelation uses float64 and diagonal regularization of `1e-8 * R[0]`, with a floor of `1e-20`. Skip zero-energy reference frames and average the remaining complete frames. Clamp negative values due to numerical error to zero.

### Error Handling

If PESQ fails on valid audio, record a score of 1, including for the identity baseline. If the LPS reference phoneme sequence is empty, record a score of 0. The `metric_fallbacks` field in `per_file.csv` and `per_file.jsonl` records affected entries and reasons. Invalid format, sample rate, length, or sample values, empty ASR reference transcripts, and LLR with no valid reference frames retain a failure flag.

## Running Evaluation and Reading Results

The evaluation guide covers scoring commands, output files, resuming, and the shared reference cache. [Independent scoring](EVALUATION.md#3-independent-scoring)

- `--metrics all` computes all nine metrics by default.
- `--metrics wer` computes English WER and Chinese CER.
- `--metrics core` computes PESQ-WB, STOI, and LLR for checking the pipeline.

Reports open with the evaluation scope, completion status, elapsed time, and failure count. Failed entries retain specific reasons.

## Upstream References

- [Microsoft DNSMOS implementation and weights](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS)
- [SpeechMOS and UTMOS22 strong](https://github.com/tarepan/SpeechMOS/tree/v1.2.0)
- [Original SpeechBERTScore implementation](https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics)
- [LPS phoneme recognition weights](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)
- [WavLM speaker verification weights](https://huggingface.co/microsoft/wavlm-base-plus-sv)
- [Whisper large-v3 weights and usage](https://huggingface.co/openai/whisper-large-v3)

---

# 评测指标与计算口径

评测包含九类指标：WER/CER、PESQ-WB、STOI、LLR、DNSMOS OVRL、UTMOS、
SpeechBERT-F1、LPS 和 Speaker-sim。

## 环境与模型获取

按 [README 环境准备](README_ZH.md#环境准备) 创建 Conda 环境，依赖版本见
[requirements-eval.txt](requirements-eval.txt)。

评分模型存放在 `evaluation/models/`。缺少权重时执行：

```bash
python evaluation/download_models.py --dry-run
python evaluation/download_models.py
```

下载脚本使用固定的上游版本，评分时从本地加载模型。
各模型的下载入口及许可见 [evaluation/README.md](evaluation/README.md)。

使用其他本地路径时，可通过 `--model-config` 指定 JSON 配置：

```json
{
  "dnsmos": "/path/to/sig_bak_ovr.onnx",
  "utmos_source": "/path/to/SpeechMOS-source",
  "utmos_checkpoint": "/path/to/utmos22_strong_step7459_v1.pt",
  "speechbert": "/path/to/wavlm-large",
  "lps": "/path/to/wav2vec2-lv-60-espeak-cv-ft",
  "speaker": "/path/to/wavlm-base-plus-sv",
  "whisper": "/path/to/whisper-large-v3"
}
```

相对路径以配置文件所在目录为基准。比较不同系统时，应使用相同的评分模型、
权重版本和依赖环境；相关信息记录在评测报告中。

## 九项指标

| 指标 | 方向 | 计算方法 |
| --- | --- | --- |
| WER/CER | 越低越好 | Whisper large-v3 分别转写参考音频和模型输出；英文按词计算 WER，中文按字计算 CER |
| PESQ-WB（`pesq_wb`） | 越高越好 | `pesq==0.0.4`，16 kHz 宽带模式：`pesq(16000, reference, enhanced, 'wb')` |
| STOI（`stoi`） | 越高越好 | `pystoi==0.4.1`，`extended=False` |
| LLR（`llr`） | 越低越好 | 基于 LPC 的对数似然比；30 ms Hann 窗、7.5 ms 步长、16 阶 LPC |
| DNSMOS OVRL（`dnsmos_ovrl`） | 越高越好 | DNSMOS P.835 非个性化模型 `sig_bak_ovr.onnx`，使用校准后的整体质量分数 |
| UTMOS（`utmos`） | 越高越好 | SpeechMOS v1.2.0 的 UTMOS22 strong：`utmos22_strong_step7459_v1.pt` |
| SpeechBERT-F1（`speechbert_f1`） | 越高越好 | WavLM-large 第 14 层特征的余弦相似度最大匹配，取 Precision 与 Recall 的调和平均 |
| LPS（`lps`） | 越高越好 | wav2vec2-lv-60-espeak-cv-ft 提取音素，去除空格后计算 Unicode 编辑距离：`1 - distance / len(reference)` |
| Speaker-sim（`speaker_sim`） | 越高越好 | wavlm-base-plus-sv 提取参考音频与模型输出的 512 维 X-Vector，归一化后计算余弦相似度 |

### WER/CER

以参考音频（clean）的 Whisper large-v3 转写为参考文本，语言按样本固定。
MD 数据集中 AIShell3、ABCS 使用 `language=zh`，按字符计算 CER；英文使用 `en`，按词计算 WER。
报告统一展示为 **WER/CER**，同一条件或数据集按累计计数计算：

`WER/CER = Σ(S + D + I) / ΣN`

其中 N 为参考词数或字数，S、D、I 分别为替换、删除和插入次数。
中英文混合条件也使用上述汇总方式。结构化结果中的错误率以小数表示，可大于 1；
逐条计数见 `per_file.csv`，原始与标准化转写见 `metric_details.jsonl`。

MD 数据集的转写使用 NFKC、casefold，并将弯撇号统一为直撇号。
中文保留 `isalnum()` 字符，忽略空格和标点；英文按 `[^\W_]+(?:'[^\W_]+)*` 提取单词。
其他英文数据集使用 Whisper 的 `EnglishTextNormalizer`。
ASR 处理完整音频；MD 数据集中不超过 30 秒的输入先补静音至 30 秒，超过 30 秒使用原生长音频转写。

Whisper 使用 FP32、seed=0、贪婪解码和确定性算法，关闭采样、TF32 及 cuDNN 自动调优；
设置记录在 `summary.json` 的 `asr_settings`。重复实验应保持音频、模型、依赖版本和 GPU 型号一致；
跨硬件、驱动或软件版本可能产生差异。使用新报告目录并添加 `--no-reference-cache` 可独立重算参考转写。

### 其他指标

- **DNSMOS OVRL**：9.01 秒窗口、1 秒步长；短音频重复拼接至至少 9.01 秒。
  OVRL 校准系数为 `[-0.06766283, 1.11546468, 0.04602535]`。
- **SpeechBERT-F1**：全部音频帧参与匹配，相似度矩阵分块计算最大值。
- **LPS**：对去空格后的音素串计算编辑距离，得分可为负值。
- **LLR**：参考音频在前，LPC 自相关使用 float64 和 `1e-8 * R[0]` 对角正则（最低 `1e-20`）。
  跳过零能量参考帧，对其余完整帧求算术均值；小于零的数值误差记零。

### 异常处理

有效音频的 PESQ 计算失败时按 1 分计入，包括输入旁路结果；LPS 参考音素为空时按 0 分计入。
条目及原因记录在 `per_file.csv` / `per_file.jsonl` 的 `metric_fallbacks` 字段。
音频格式、采样率、长度或数值异常，以及 ASR 参考转写为空、LLR 无有效参考帧等情况，均保留失败标记。

## 运行与结果

评分命令、输出文件、续跑及共享参考缓存见 [EVALUATION.md](EVALUATION.md#3-独立评分)。

- `--metrics all`：全部九类指标，默认选项。
- `--metrics wer`：英文 WER 和中文 CER。
- `--metrics core`：PESQ-WB、STOI 和 LLR，适合快速检查流程。

报告开头显示评测范围、完成状态、耗时和失败数量，失败条目保留具体原因。

## 上游依据

- [Microsoft DNSMOS 实现及权重](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS)。
- [SpeechMOS / UTMOS22 strong](https://github.com/tarepan/SpeechMOS/tree/v1.2.0)。
- [SpeechBERTScore 原实现](https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics)。
- [LPS 音素识别权重](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)。
- [WavLM 说话人验证权重](https://huggingface.co/microsoft/wavlm-base-plus-sv)。
- [Whisper large-v3 权重与用法](https://huggingface.co/openai/whisper-large-v3)。
