"""WavLM + STFT/Conformer + 双向交叉注意力融合。

只由配置构造网络；全部参数由发布权重严格恢复，不访问模型缓存或网络。
"""

from typing import Optional
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio
from transformers import WavLMConfig, WavLMModel

def get_HCodec_feature_len(wav_len):
    return (wav_len - 80) // 320 + 1

class _SpeechFeatureExtractor(nn.Module):
    """语音特征处理：补零、Transformer、隐藏层聚合与幅度压缩。"""

    def _compute_mask(self, wav_lengths, max_T):
        feat_lens = get_HCodec_feature_len(wav_lengths).long()
        feat_lens = torch.clamp(feat_lens, max=max_T)
        return torch.arange(max_T, device=wav_lengths.device)[None, :] < feat_lens[:, None]

    @staticmethod
    def _extract_features(wavs, model, layers=None):
        """padding → hidden states → 层聚合 → 幅度压缩（FP32 防 bf16 NaN）"""
        wavs = F.pad(wavs, (160, 160))
        feats = model(wavs, output_hidden_states=True)
        if layers is not None:
            feats_mix = torch.stack([feats.hidden_states[i] for i in layers], dim=1).mean(1)
        else:
            feats_mix = torch.stack(feats.hidden_states, dim=1).mean(1)
        symbol = (feats_mix > 0).float() * 2 - 1
        magnitude = feats_mix.abs() ** 0.3
        return symbol * magnitude
    is_4d = False

    @staticmethod
    def get_max_T(features):
        return features.shape[1]

class WavLMExtractor(_SpeechFeatureExtractor):
    """独立加载 WavLM，平均所有层 → [B,T,768]。"""

    def __init__(self, wavlm_config: dict):
        super().__init__()
        self.wavlm = WavLMModel(WavLMConfig.from_dict(wavlm_config))
        self._layers = None

    def train(self, mode=True):
        super().train(mode)
        self.wavlm.eval()
        return self

    @torch.no_grad()
    def extract(self, wavs, wav_lengths):
        feats = self._extract_features(wavs, self.wavlm, self._layers)
        mask = self._compute_mask(wav_lengths, feats.shape[1])
        return (feats * mask.unsqueeze(-1).float(), mask)

class STFTConvConformerExtractor(nn.Module):
    """STFT(复) → 幅度压缩(保相位) → 实/虚通道拼接 → 子带投影 → 2D 卷积下采样 → Conformer"""

    def __init__(self, n_fft=640, hop_length=320, subband_dim=160, conv_channels=(8, 16, 32), conformer_num_layers=3, conformer_num_heads=8, conformer_kernel_size=31, compress_power=0.5, dropout=0.0):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = n_fft
        self.compress_power = compress_power
        n_bins = n_fft // 2 + 1
        self.register_buffer('window', torch.hann_window(self.win_length))
        self.proj = nn.Linear(n_bins, subband_dim)
        kernel, stride, padding = ((3, 4), (1, 2), (1, 1))
        convs = []
        in_ch, cur_d = (2, subband_dim)
        for out_ch in conv_channels:
            convs.append(nn.Conv2d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding))
            convs.append(nn.GELU())
            in_ch = out_ch
            cur_d = (cur_d + 2 * padding[1] - kernel[1]) // stride[1] + 1
        self.conv = nn.Sequential(*convs)
        self.out_dim = conv_channels[-1] * cur_d
        assert self.out_dim % conformer_num_heads == 0, f'out_dim={self.out_dim} 必须被 num_heads={conformer_num_heads} 整除'
        self.conformer = torchaudio.models.Conformer(input_dim=self.out_dim, num_heads=conformer_num_heads, ffn_dim=self.out_dim * 2, num_layers=conformer_num_layers, depthwise_conv_kernel_size=conformer_kernel_size, dropout=dropout, use_group_norm=True)

    def _frame_lengths(self, wav_lengths):
        """与 HCodec/WavLM 对齐：有效帧数 = (L - 80) // hop + 1。
        torch.stft(center=True) 实际会多输出 1 个尾帧，通过 mask / 截断丢弃。"""
        return torch.clamp((wav_lengths - 80) // self.hop_length + 1, min=1)

    def _compute_mask(self, wav_lengths, max_T):
        feat_lens = torch.clamp(self._frame_lengths(wav_lengths), max=max_T)
        return torch.arange(max_T, device=wav_lengths.device)[None, :] < feat_lens[:, None]

    def extract(self, wavs, wav_lengths):
        """STFT → 幅度压缩 → 实虚拼接 → 子带投影 → 2D 卷积 → Conformer → [B,T,out_dim] + mask

        STFT 与幅度压缩固定使用 FP32；其余模块与训练时的计算顺序保持一致。
        """
        with torch.no_grad():
            with torch.autocast(device_type=wavs.device.type, enabled=False):
                stft = torch.stft(wavs.float(), n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length, window=self.window, return_complex=True)
                mag = stft.abs() ** self.compress_power
                phase = torch.angle(stft)
                real = (mag * torch.cos(phase)).transpose(1, 2)
                imag = (mag * torch.sin(phase)).transpose(1, 2)
                x = torch.stack([real, imag], dim=1)
        x = self.proj(x)
        x = self.conv(x)
        B, C, T, D = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * D)
        frame_lengths = self._frame_lengths(wav_lengths)
        max_valid_T = int(frame_lengths.max().item())
        x = x[:, :max_valid_T, :]
        frame_lengths = torch.clamp(frame_lengths, max=max_valid_T)
        feats, _ = self.conformer(x, frame_lengths)
        mask = self._compute_mask(wav_lengths, feats.shape[1])
        return (feats * mask.unsqueeze(-1).float(), mask)

class ScaledDotProductAttention(nn.Module):
    """基于 PyTorch SDPA 的多头注意力（可替代 nn.MultiheadAttention）。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float=0.0):
        super().__init__()
        assert hidden_dim % num_heads == 0, f'hidden_dim={hidden_dim} 必须被 num_heads={num_heads} 整除'
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        B, T_q, _ = query.shape
        T_kv = key.shape[1]
        Q = self.q_proj(query).view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool:
                raise TypeError(f'key_padding_mask 必须是 bool tensor，实际为 {key_padding_mask.dtype}')
            if key_padding_mask.shape != (B, T_kv):
                raise ValueError(f'key_padding_mask 形状必须为 ({B}, {T_kv})，实际为 {tuple(key_padding_mask.shape)}')
            attn_mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)
        out = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, T_q, self.hidden_dim)
        out = self.out_proj(out)
        return out

class CrossAttentionFusion(nn.Module):
    """通过双向 Cross-Attention 融合两个同帧率特征序列。"""

    def __init__(self, dim_a: int, dim_b: int, hidden_dim: int=1024, out_dim: int=1024, num_heads: int=8, num_layers: int=2, dropout: float=0.0, fusion_type: str='bidirectional'):
        super().__init__()
        assert fusion_type in ('a2b', 'b2a', 'bidirectional')
        self.fusion_type = fusion_type
        self.num_layers = num_layers
        self.proj_a = nn.Linear(dim_a, hidden_dim)
        self.proj_b = nn.Linear(dim_b, hidden_dim)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.ModuleDict()
            if fusion_type in ('a2b', 'bidirectional'):
                layer['a2b_attn'] = ScaledDotProductAttention(hidden_dim, num_heads, dropout=dropout)
                layer['a2b_norm'] = nn.LayerNorm(hidden_dim)
            if fusion_type in ('b2a', 'bidirectional'):
                layer['b2a_attn'] = ScaledDotProductAttention(hidden_dim, num_heads, dropout=dropout)
                layer['b2a_norm'] = nn.LayerNorm(hidden_dim)
            layer['ffn'] = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 4, hidden_dim), nn.Dropout(dropout))
            layer['ffn_norm'] = nn.LayerNorm(hidden_dim)
            self.layers.append(layer)
        if fusion_type == 'bidirectional':
            self.output_proj = nn.Linear(hidden_dim * 2, out_dim)
        else:
            self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor, mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)
        key_padding_mask = None
        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError(f'mask 必须是 bool tensor，实际为 {mask.dtype}')
            key_padding_mask = ~mask
        for layer in self.layers:
            if self.fusion_type in ('a2b', 'bidirectional'):
                attn_out = layer['a2b_attn'](a, b, b, key_padding_mask=key_padding_mask)
                a = layer['a2b_norm'](a + attn_out)
            if self.fusion_type in ('b2a', 'bidirectional'):
                attn_out = layer['b2a_attn'](b, a, a, key_padding_mask=key_padding_mask)
                b = layer['b2a_norm'](b + attn_out)
            if self.fusion_type in ('a2b', 'bidirectional'):
                a = layer['ffn_norm'](a + layer['ffn'](a))
            if self.fusion_type in ('b2a', 'bidirectional'):
                b = layer['ffn_norm'](b + layer['ffn'](b))
        if self.fusion_type == 'bidirectional':
            fused = torch.cat([a, b], dim=-1)
        elif self.fusion_type == 'a2b':
            fused = a
        else:
            fused = b
        return self.output_proj(fused)

class WavLMSTFTFusedExtractor(nn.Module):
    """WavLM + STFTConvConformer → CrossAttentionFusion → 融合特征。"""

    def __init__(self, wavlm_config: dict):
        super().__init__()
        self.wavlm_extractor = WavLMExtractor(wavlm_config)
        self.stft_extractor = STFTConvConformerExtractor()
        self.fusion = CrossAttentionFusion(
            dim_a=self.wavlm_extractor.wavlm.config.hidden_size,
            dim_b=self.stft_extractor.out_dim,
        )

    def extract(self, wavs, wav_lengths):
        """分别提取 WavLM 与 STFTConvConformer 特征，再 cross-attention 融合。

        返回:
            fused: [B, T, out_dim]
            mask:  [B, T] bool, True 表示有效帧
        """
        wavlm_feats, mask = self.wavlm_extractor.extract(wavs, wav_lengths)
        stft_feats, _ = self.stft_extractor.extract(wavs, wav_lengths)
        if wavlm_feats.shape[:2] != stft_feats.shape[:2]:
            raise RuntimeError(f'WavLM 与 STFTConvConformer 的时间维不一致：{tuple(wavlm_feats.shape[:2])} vs {tuple(stft_feats.shape[:2])}')
        fused = self.fusion(wavlm_feats, stft_feats, mask=mask)
        return (fused * mask.unsqueeze(-1).float(), mask)
