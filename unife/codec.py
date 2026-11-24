"""解码专用 HCodec：保留码本和波形解码器，移除编码器及量化训练状态。"""

import torch
from torch import nn
import torch.nn.functional as F

from ._codec.decoder import CodecDecoder


class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("acoustic_codebooks", torch.empty(4, 1024, 512))
        self.register_buffer("semantic_codebooks", torch.empty(4, 1024, 512))
        self.decoder = CodecDecoder(input_channels=1024, dim=768, intermediate_dim=2304)

    def forward(self, acoustic_codes: torch.Tensor, semantic_codes: torch.Tensor):
        """[B, 4, T] 的离散 token → [B, samples] 的 16 kHz 波形。"""
        acoustic = torch.stack([
            F.embedding(acoustic_codes[:, k], self.acoustic_codebooks[k])
            for k in range(4)
        ]).sum(dim=0)
        semantic = torch.stack([
            F.embedding(semantic_codes[:, k], self.semantic_codebooks[k])
            for k in range(4)
        ]).sum(dim=0)
        return self.decoder(torch.cat([acoustic, semantic], dim=-1).transpose(1, 2))
