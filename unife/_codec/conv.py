"""HCodec 解码器使用的卷积、上采样和残差模块，整理自 vq/conv.py。"""

# HCodec: alibaba/unified-audio, Apache-2.0；本文件已整理修改。
# ConvNeXt 部分：Copyright (c) Meta Platforms, Inc. and affiliates. (MIT)
# 许可与修改范围见 THIRD_PARTY_NOTICES.md。

import torch
from torch import nn

def init_weights(m):
    if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        nn.init.constant_(m.bias, 0)

class Linear(nn.Module):
    """Linear."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.linear = nn.Linear(*args, **kwargs)

    def forward(self, x):
        return self.linear(x)

class Conv1d(nn.Module):
    """Conv1d."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int=1, dilation: int=1, groups: int=1, bias: bool=True, causal: bool=False):
        super().__init__()
        assert kernel_size % 2 == 1, 'kernel_size must be odd'
        dummy_kernel_size = (kernel_size - 1) * dilation + 1
        if causal:
            self.pad = nn.ConstantPad1d((dummy_kernel_size - stride, 0), 0.0)
        else:
            self.pad = nn.ConstantPad1d((dummy_kernel_size // 2, dummy_kernel_size // 2), 0.0)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x):
        x = self.pad(x)
        return self.conv(x)

class ConvTranspose1d(nn.Module):
    """
    使用 SubPixelUpSampling 实现上采样。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int=1, dilation: int=1, bias: bool=True, causal: bool=False):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.up = nn.Conv1d(in_channels, out_channels * stride, kernel_size=1)
        assert kernel_size % 2 == 1, 'kernel_size must be odd'
        dummy_kernel_size = (kernel_size - 1) * dilation + 1
        if causal:
            self.pad = nn.ConstantPad1d((dummy_kernel_size - 1, 0), 0.0)
        else:
            self.pad = nn.ConstantPad1d((dummy_kernel_size // 2, dummy_kernel_size // 2), 0.0)
        self.dw = nn.Conv1d(out_channels, out_channels, kernel_size, 1, groups=out_channels, bias=bias)

    def forward(self, x):
        x = self.up(x)
        x = x.unflatten(1, (self.stride, self.out_channels)).permute(0, 2, 3, 1)
        x = x.flatten(start_dim=-2, end_dim=-1)
        x = self.pad(x)
        x = self.dw(x)
        return x

class ConvNeXtBlock(nn.Module):
    """ConvNeXt Block adapted from https://github.com/facebookresearch/ConvNeXt to 1D audio signal.

    Args:
        dim (int): Number of input channels.
        intermediate_dim (int): Dimensionality of the intermediate layer.
        layer_scale_init_value (float, optional): Initial value for the layer scale. None means no scaling.
            Defaults to None.
    """

    def __init__(self, dim: int, intermediate_dim: int, causal: bool=False, dilation: int=1, layer_scale_init_value: float=0.0):
        super().__init__()
        self.dwconv = Conv1d(dim, dim, kernel_size=7, stride=1, dilation=dilation, groups=dim, causal=causal)
        self.norm = nn.LayerNorm(dim, eps=1e-06)
        self.pwconv1 = Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True) if layer_scale_init_value > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.transpose(1, 2)
        x = residual + x
        return x

def Normalize(in_channels, num_groups=32):
    return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-06, affine=True)

class ResnetBlock(nn.Module):

    def __init__(self, in_channels, out_channels=None, conv_shortcut=False, dropout=0.1, causal=False):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut
        self.norm1 = Normalize(in_channels)
        self.conv1 = Conv1d(in_channels, out_channels, kernel_size=3, causal=causal)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = Conv1d(out_channels, out_channels, kernel_size=3, causal=causal)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = Conv1d(in_channels, out_channels, kernel_size=3, causal=causal)
            else:
                self.nin_shortcut = Conv1d(in_channels, out_channels, kernel_size=1, causal=causal)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = self.nonlinearity(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = self.nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)
        return x + h

    def nonlinearity(self, x):
        return x * torch.sigmoid(x)

class Transpose(nn.Module):
    """Transpose layer."""

    def __init__(self, dim1: int, dim2: int):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)
