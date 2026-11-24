"""不超过 15 秒单段推理；长音频以 10 秒窗、5 秒步长推进，尾窗为 10～15 秒。"""

import torch
import torch.nn.functional as F

CHUNK_SAMPLES = 160_000
HOP_SAMPLES = 80_000
SINGLE_PASS_LIMIT_SAMPLES = 240_000
CHUNKING_POLICY = 'single-3-15s-tail-10-15s-v1'


def chunk_spans(num_samples: int) -> list[tuple[int, int]]:
    """剩余不超过 15 秒时整段作为尾窗，避免生成短尾窗。"""
    if num_samples <= 0:
        raise ValueError("音频不能为空")
    spans = []
    start = 0
    while num_samples - start > SINGLE_PASS_LIMIT_SAMPLES:
        spans.append((start, start + CHUNK_SAMPLES))
        start += HOP_SAMPLES
    spans.append((start, num_samples))
    return spans


def add_chunk(output, weight_sum, waveform, spans, index):
    """将一段 CPU 波形按其输入长度对齐，并加权累积至输出。"""
    start, end = spans[index]
    length = end - start
    waveform = waveform.detach().reshape(-1).float().cpu()
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise RuntimeError(f"第 {index + 1} 个分块输出为空或包含 NaN/Inf")
    waveform = F.pad(waveform[:length], (0, max(0, length - waveform.numel())))
    weights = torch.ones(length, dtype=torch.float32)
    if index:
        overlap = min(end, spans[index - 1][1]) - start
        if overlap > 0:
            weights[:overlap] *= torch.linspace(0, 1, overlap + 2)[1:-1]
    if index + 1 < len(spans):
        overlap = end - spans[index + 1][0]
        if overlap > 0:
            weights[-overlap:] *= torch.linspace(1, 0, overlap + 2)[1:-1]
    output[start:end] += waveform * weights
    weight_sum[start:end] += weights
