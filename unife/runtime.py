"""独立加载发布权重，并提供 SR/TSE 共用接口。"""

import json
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .codec import AudioDecoder
from .chunking import SINGLE_PASS_LIMIT_SAMPLES, add_chunk, chunk_spans
from .features import WavLMSTFTFusedExtractor, get_HCodec_feature_len
from .generation import generate, generate_batch, max_steps_for_frames
from .model import UniFEModel

SAMPLE_RATE = 16_000
MIN_INPUT_SAMPLES = 3 * SAMPLE_RATE
ENROLLMENT_SAMPLES = 5 * SAMPLE_RATE


def prepare_enrollment(waveform):
    """校验参考语音，并将至少 3 秒的有效输入统一为前 5 秒或右侧补零。"""
    waveform = torch.as_tensor(waveform, dtype=torch.float32, device="cpu")
    if waveform.ndim != 1:
        raise ValueError("enroll 输入错误：要求一维单声道 16 kHz 波形")
    if waveform.numel() < MIN_INPUT_SAMPLES:
        raise ValueError("enroll 输入错误：参考语音必须至少 3 秒（48000 个采样点，16 kHz）")
    if not torch.isfinite(waveform).all():
        raise ValueError("enroll 输入错误：参考语音包含 NaN 或 Inf")
    if waveform.numel() > ENROLLMENT_SAMPLES:
        warnings.warn("enroll 超过 5 秒，取前5秒作为参考语音。", stacklevel=2)
        waveform = waveform[:ENROLLMENT_SAMPLES]
    elif waveform.numel() < ENROLLMENT_SAMPLES:
        warnings.warn("enroll 不足 5 秒，已在末尾补0到5秒。", stacklevel=2)
        waveform = F.pad(waveform, (0, ENROLLMENT_SAMPLES - waveform.numel()))
    return waveform


class UniFE:
    def __init__(self, weights_dir, device="cpu", precision="fp32"):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("无法使用 CUDA；可指定 device='cpu'")
        if precision not in {"fp32", "bf16"}:
            raise ValueError("precision 必须为 fp32 或 bf16")
        if precision == "bf16" and self.device.type != "cuda":
            raise ValueError("bf16 仅用于 CUDA 推理，CPU 请使用 fp32")
        self.precision = precision
        weights_dir = Path(weights_dir)
        config = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
        format_version = config.get("format_version")
        if format_version not in {1, 2}:
            raise ValueError("不支持的发布权重格式")
        # meta 构造避免随机初始化大型网络，全部参数必须被权重覆盖。
        with torch.device("meta"):
            self.model = UniFEModel(config["transformer"], config["audio_feat_dim"])
            self.extractor = WavLMSTFTFusedExtractor(config["wavlm"])
        self.codec = AudioDecoder()
        for module, name in (
            (self.model, "model.safetensors"),
            (self.extractor, "extractor.safetensors"),
            (self.codec, "codec.safetensors"),
        ):
            state = load_file(str(weights_dir / name))
            if module is self.extractor and format_version == 2:
                # WavLM 独立保存并保留上游许可，外围网络使用项目许可。
                prefix = "wavlm_extractor.wavlm."
                if any(key.startswith(prefix) for key in state):
                    raise ValueError("拆分格式的 extractor.safetensors 不应包含 WavLM 参数")
                wavlm_state = load_file(str(weights_dir / "wavlm.safetensors"))
                state.update({prefix + key: value for key, value in wavlm_state.items()})
            module.load_state_dict(state, strict=True, assign=True)
            # RoPE inv_freq 是非持久化 buffer；meta 构造后需要单独重建。
            if module is self.model:
                module.LLM.rotary_emb = type(module.LLM.rotary_emb)(module.LLM.config)
            module.eval().requires_grad_(False).to(self.device)

    def _waveform(self, waveform, device=None):
        waveform = torch.as_tensor(
            waveform, dtype=torch.float32, device=self.device if device is None else device
        )
        if waveform.ndim != 1 or waveform.numel() == 0:
            raise ValueError("输入必须为非空的一维单声道 16 kHz 波形")
        if not torch.isfinite(waveform).all():
            raise ValueError("输入波形包含 NaN 或 Inf")
        return waveform.unsqueeze(0)

    @torch.inference_mode()
    def enhance(self, waveform, enrollment=None, *, max_steps=None, chunk_batch_size=1):
        """输入 16 kHz 一维波形；提供 enrollment 时执行 TSE，否则执行 SR。

        noisy 不足 3 秒补零到 3 秒，生成后截回原长；3～15 秒单段推理；
        更长音频以 10 秒窗口、5 秒步长推进，剩余 10～15 秒整段作为尾窗，生成后交叉淡化，
        返回与长音频输入等长的 CPU float32 波形。chunk_batch_size>1 可并行生成
        多个分块，需要额外显存。enroll 至少 3 秒，不足 5 秒补零，超过 5 秒
        取前 5 秒；TSE 的所有分块共享同一份处理后的参考语音。
        max_steps=None 时按补零后的片段长度计算交错 token 帧数并加 4 步余量，
        同批多个分块取各自上限的最大值；整数 max_steps 可显式覆盖。
        """
        if not isinstance(chunk_batch_size, int) or isinstance(chunk_batch_size, bool) or chunk_batch_size < 1:
            raise ValueError("chunk_batch_size 必须为正整数")
        if max_steps is not None and (
            not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 5
        ):
            raise ValueError("max_steps 必须为 None（自动计算）或至少 5 的整数")
        # 长录音保留在 CPU，逐批移动分块，避免整段录音常驻显存。
        waveform = self._waveform(waveform, device="cpu")
        enrollment = self._waveform(prepare_enrollment(enrollment)) if enrollment is not None else None
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.precision == "bf16" else nullcontext()
        )
        with context:
            def extract(wav):
                if wav.shape[-1] < MIN_INPUT_SAMPLES:
                    warnings.warn("noisy 片段过短，已在末尾补0到3秒。", stacklevel=2)
                    wav = F.pad(wav, (0, MIN_INPUT_SAMPLES - wav.shape[-1]))
                lengths = torch.tensor([wav.shape[-1]], device=self.device)
                # 按片段长度提取特征并生成尾帧 mask。
                return self.extractor.extract(wav, lengths)[0]

            reference = extract(enrollment) if enrollment is not None else None
            if waveform.shape[-1] <= SINGLE_PASS_LIMIT_SAMPLES:
                features = extract(waveform.to(self.device))
                steps = max_steps if max_steps is not None else max_steps_for_frames(
                    get_HCodec_feature_len(max(waveform.shape[-1], MIN_INPUT_SAMPLES))
                )
                result = generate(self.model, self.codec, features, reference, steps)
                if waveform.shape[-1] < MIN_INPUT_SAMPLES:
                    # 短输入仅用补零满足模型输入要求，返回原始时长。
                    length = waveform.shape[-1]
                    result = F.pad(result[:length], (0, max(0, length - result.numel())))
            else:
                if chunk_batch_size > 1:
                    warnings.warn(
                        f"长音频批量加速已启用：每批最多 {chunk_batch_size} 个分块，"
                        "将使用额外显存；显存不足时请减小 chunk_batch_size。",
                        stacklevel=2,
                    )
                spans = chunk_spans(waveform.shape[-1])
                result = torch.zeros(waveform.shape[-1], dtype=torch.float32)
                weight_sum = torch.zeros_like(result)
                for offset in range(0, len(spans), chunk_batch_size):
                    current = spans[offset:offset + chunk_batch_size]
                    # 每段独立提取特征，最后一窗保留剩余的 10～15 秒。
                    # spans 保留原始区间，add_chunk 按各窗输入长度处理生成末尾。
                    features = [
                        extract(waveform[:, start:end].to(self.device))
                        for start, end in current
                    ]
                    steps = max_steps if max_steps is not None else max(
                        max_steps_for_frames(get_HCodec_feature_len(end - start))
                        for start, end in current
                    )
                    generated = generate_batch(
                        self.model, self.codec, features, reference, steps
                    )
                    for local_index, chunk in enumerate(generated):
                        add_chunk(result, weight_sum, chunk, spans, offset + local_index)
                if not bool((weight_sum > 0).all()):
                    raise RuntimeError("长音频分块未完整覆盖输入")
                result /= weight_sum
        result = result.float().cpu()
        if result.numel() == 0 or not torch.isfinite(result).all():
            raise RuntimeError("生成结果为空或含有 NaN/Inf")
        return result
