"""统一语音恢复模型：从配置构建 Transformer，不加载语言模型预训练权重。"""

import torch
from torch import nn
from transformers import Qwen3Config, Qwen3Model


class UniFEModel(nn.Module):
    """保持训练权重的层名，便于严格校验导出前后的参数。"""

    def __init__(self, config: dict, audio_feat_dim: int = 1024):
        super().__init__()
        backbone_config = Qwen3Config.from_dict(config)
        backbone_config._attn_implementation = "sdpa"
        self.LLM = Qwen3Model(backbone_config)
        hidden_size = backbone_config.hidden_size
        self.num_codebooks = 4
        self.codebook_size = 1024
        self.stop_token_id = 1024
        self.audio_adapter = nn.Linear(audio_feat_dim, hidden_size)
        self.clean_emb_adapter = nn.Linear(512, hidden_size)
        self.task_embedding = nn.Embedding(2, hidden_size)
        self.special_tokens = nn.Embedding(3, hidden_size)
        self.output_heads = nn.ModuleList(
            nn.Linear(hidden_size, 1026) for _ in range(self.num_codebooks)
        )

    def context(self, features: torch.Tensor, enrollment: torch.Tensor | None):
        """单条音频上下文，features/enrollment: [1, T, D]。"""
        task_id = torch.tensor(
            [[int(enrollment is not None)]], device=features.device, dtype=torch.long
        )
        special = self.special_tokens(torch.arange(3, device=features.device)[None])
        parts = [self.task_embedding(task_id)]
        if enrollment is not None:
            parts.extend([special[:, :1], self.audio_adapter(enrollment)])
        parts.extend([special[:, 1:2], self.audio_adapter(features), special[:, 2:3]])
        return torch.cat(parts, dim=1)
