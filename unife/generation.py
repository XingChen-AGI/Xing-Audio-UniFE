"""带 KV cache 的贪婪生成，使用交错 token 延迟与停止标记。"""

import warnings

import torch
import torch.nn.functional as F


def max_steps_for_frames(feature_frames: int) -> int:
    """50 Hz 特征帧 → 两路交错 token 帧，额外预留 3 步 delay 和 1 步 Stop。

    HCodec 每路 token 长度为 ceil(feature_frames / 2)，交错后需取偶数。
    """
    if feature_frames < 1:
        raise ValueError("目标特征帧数必须大于 0")
    return 2 * ((feature_frames + 1) // 2) + 4


def recover_codes(tokens: torch.Tensor, num_codebooks: int = 4):
    """[B, T_delayed, K] → 两组 [B, K, T] token。"""
    batch_size, steps, _ = tokens.shape
    frames = (steps - (num_codebooks - 1)) // 2
    if frames <= 0:
        raise RuntimeError("生成序列过短，无法还原有效音频")
    time = torch.arange(steps, device=tokens.device)[:, None]
    layer = torch.arange(num_codebooks, device=tokens.device)[None, :]
    logical_time = (time - layer) // 2
    valid = (time >= layer) & (logical_time < frames)
    acoustic = (time + layer) % 2 == 0
    outputs = []
    for branch in (acoustic, ~acoustic):
        recovered = tokens.new_zeros(batch_size, num_codebooks, frames)
        t, k = (valid & branch).nonzero(as_tuple=True)
        recovered[:, k, logical_time[t, k]] = tokens[:, t, k]
        outputs.append(recovered)
    return tuple(outputs)


@torch.inference_mode()
def generate(model, codec, features, enrollment=None, max_steps=None):
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError("生成仅支持单条音频特征 [1, T, D]")
    if max_steps is None:
        max_steps = max_steps_for_frames(features.shape[1])
    if max_steps < 5:
        raise ValueError("max_steps 至少为 5")
    inputs = model.context(features, enrollment)
    past = None
    token_steps = []
    stopped = False
    # 支持 CUDA autocast，同时避免每步重复转换完整码本。
    dtype = inputs.dtype
    if torch.is_autocast_enabled(features.device.type):
        dtype = torch.get_autocast_dtype(features.device.type)
    inputs = inputs.to(dtype)
    acoustic_books = codec.acoustic_codebooks.to(dtype=dtype)
    semantic_books = codec.semantic_codebooks.to(dtype=dtype)
    for step in range(max_steps):
        output = model.LLM(inputs_embeds=inputs, past_key_values=past, use_cache=True)
        past = output.past_key_values
        hidden = output.last_hidden_state[:, -1]
        ids, finished = [], []
        for head in model.output_heads:
            logits = head(hidden)
            prediction = logits.argmax(dim=-1)
            is_stop = prediction == model.stop_token_id
            ids.append(torch.where(is_stop, prediction, logits[:, :1024].argmax(dim=-1)))
            finished.append(is_stop)
        tokens = torch.stack(ids, dim=1)
        token_steps.append(tokens)
        stopped = bool(torch.stack(finished).all())
        if stopped:
            break
        frame = torch.zeros((1, 512), device=features.device, dtype=dtype)
        for k in range(model.num_codebooks):
            if not bool(finished[k].all()):
                book = acoustic_books[k] if (step + k) % 2 == 0 else semantic_books[k]
                frame += F.embedding(tokens[:, k], book)
        inputs = model.clean_emb_adapter(frame).unsqueeze(1)
    if not stopped:
        warnings.warn("生成达到 max_steps，输出可能不完整；可提高生成步数。", stacklevel=2)
    acoustic, semantic = recover_codes(torch.stack(token_steps, dim=1))
    acoustic = torch.where(acoustic < 1024, acoustic, 0)
    semantic = torch.where(semantic < 1024, semantic, 0)
    return codec(acoustic, semantic).reshape(-1)


@torch.inference_mode()
def generate_batch(model, codec, features, enrollment=None, max_steps=None):
    """并行生成多个分块，分别维护停止位置；features 为 [1,T,D] 列表。

    每段先独立构造上下文，再左侧补零。有效位置的 position_ids 从 0 开始，
    attention_mask 屏蔽补齐位置，支持不同长度的末尾分块及共享 TSE 参考语音。
    默认上限取本批各分块自动计算的 max_steps 的最大值。
    """
    if not features:
        return []
    if len(features) == 1:
        return [generate(model, codec, features[0], enrollment, max_steps)]
    if any(feature.ndim != 3 or feature.shape[0] != 1 for feature in features):
        raise ValueError("每段特征必须为 [1, T, D]")
    if max_steps is None:
        max_steps = max(max_steps_for_frames(feature.shape[1]) for feature in features)
    if max_steps < 5:
        raise ValueError("max_steps 至少为 5")
    contexts = [model.context(feature, enrollment) for feature in features]
    max_length = max(context.shape[1] for context in contexts)
    device = contexts[0].device
    dtype = contexts[0].dtype
    if torch.is_autocast_enabled(device.type):
        dtype = torch.get_autocast_dtype(device.type)
    inputs = torch.cat([
        F.pad(context.to(dtype), (0, 0, max_length - context.shape[1], 0))
        for context in contexts
    ])
    attention_mask = torch.stack([
        torch.arange(max_length, device=device) >= max_length - context.shape[1]
        for context in contexts
    ])
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
    batch_size = len(features)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    end_steps = torch.full((batch_size,), max_steps, dtype=torch.long, device=device)
    acoustic_books = codec.acoustic_codebooks.to(dtype=dtype)
    semantic_books = codec.semantic_codebooks.to(dtype=dtype)
    token_steps = []
    past = None
    for step in range(max_steps):
        output = model.LLM(
            inputs_embeds=inputs, attention_mask=attention_mask.long(),
            position_ids=position_ids, past_key_values=past, use_cache=True,
        )
        past = output.past_key_values
        hidden = output.last_hidden_state[:, -1]
        ids = []
        for head in model.output_heads:
            logits = head(hidden)
            prediction = logits.argmax(dim=-1)
            ids.append(torch.where(
                prediction == model.stop_token_id,
                prediction, logits[:, :model.codebook_size].argmax(dim=-1),
            ))
        tokens = torch.stack(ids, dim=1)
        tokens = torch.where(finished[:, None], model.stop_token_id, tokens)
        token_steps.append(tokens)
        just_finished = ~finished & (tokens == model.stop_token_id).all(dim=1)
        end_steps[just_finished] = step + 1
        finished |= just_finished
        if bool(finished.all()):
            break
        frame = torch.zeros((batch_size, 512), device=device, dtype=dtype)
        for k in range(model.num_codebooks):
            valid = tokens[:, k] < model.codebook_size
            book = acoustic_books[k] if (step + k) % 2 == 0 else semantic_books[k]
            embedded = F.embedding(tokens[:, k].clamp_max(model.codebook_size - 1), book)
            frame += embedded * valid[:, None]
        inputs = model.clean_emb_adapter(frame).unsqueeze(1)
        attention_mask = F.pad(attention_mask, (0, 1), value=True)
        position_ids = attention_mask.long().sum(dim=1, keepdim=True) - 1
    if not bool(finished.all()):
        indices = (~finished).nonzero(as_tuple=True)[0].tolist()
        warnings.warn(f"批次中的分块 {indices} 达到 max_steps，输出可能不完整。", stacklevel=2)
    all_tokens = torch.stack(token_steps, dim=1)
    # 同时停止的样本批量解码，不同长度分别解码，避免影响非因果音频解码器。
    groups = {}
    for index, end in enumerate(end_steps.tolist()):
        groups.setdefault(end, []).append(index)
    results = [None] * batch_size
    for end, indices in groups.items():
        acoustic, semantic = recover_codes(all_tokens[indices, :end])
        acoustic = torch.where(acoustic < model.codebook_size, acoustic, 0)
        semantic = torch.where(semantic < model.codebook_size, semantic, 0)
        waveforms = codec(acoustic, semantic)
        for local_index, sample_index in enumerate(indices):
            results[sample_index] = waveforms[local_index].reshape(-1).float().cpu()
    return results
