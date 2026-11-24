# Libri2Mix 固定 enrollment

按[评测资源下载说明](../../../README_ZH.md#下载评测音频与评分权重)从 Hugging Face 下载的 66 条固定参考语音保存在本目录，覆盖 `mix_clean`、`mix_both` 各 3000 条混合样本。
多个混合样本共享同一参考语句。

每条为 **5 秒、16 kHz、单声道、PCM16 WAV**，文件名为原始 `enroll_utterance_id`。
mixture 与 enroll 的对应关系由固定的 [manifest CSV](../../metadata/enrollment/README.md) 固定：

```text
dataset/Libri2Mix/enroll/<enroll_utterance_id>.wav
```

默认评测直接读取本目录，不需要下载 LibriSpeech。准备脚本按 CSV 核验采样值，
再复制到本次工作目录；模型依然只读取 `inputs.jsonl` 给出的 `enrollment_path`。

如需从源数据独立重建，从 `UniFE/benchmark/` 运行：

```bash
python scripts/prepare_enrollment.py \
  --librispeech-root /path/to/LibriSpeech \
  --output-dir dataset/Libri2Mix/enroll
```

已有且采样值一致的文件会核验并复用；内容不一致时报错。也可将 `--output-dir` 指向新目录，
再通过 `--enroll-dir` 交给准备脚本或统一评测入口。

## 来源、处理与许可

来源：LibriSpeech test-clean，LibriSpeech (c) 2014 by Vassil Panayotov；
Vassil Panayotov、Guoguo Chen、Daniel Povey、Sanjeev Khudanpur，
*LibriSpeech: an ASR corpus based on public domain audio books*，ICASSP 2015。
[官方数据页面](https://www.openslr.org/12/)。

处理：依据固定 CSV 从指定 FLAC 语句截取 `[0, 80000)` 采样点（前 5 秒），
转换为 PCM16 WAV；未重采样、未调整增益、未补零或重复拼接。
裁剪结果按 manifest 中的 PCM16 采样值校验。

这些第三方音频继续采用 **CC BY 4.0**，不受本项目自有代码的非商业科研许可限制。
保留 [原始版权声明](../../../LICENSES/LibriSpeech-LICENSE.txt)、
[CC BY 4.0 完整许可](../../../LICENSES/CC-BY-4.0.txt)，
以及 [数据来源与处理说明](../../../DATA_LICENSES.md)。
