"""AMP decoders for UNetFormer-style and UNet-style skip connections."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmcv.cnn.bricks.transformer import FFN
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.registry import MODELS

from .attention_map_pyramid import PyramidWindowAttention


class Mlp(nn.Module):
    """Pointwise feed-forward network for the convolutional decoder."""

    def __init__(self, channels):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, 4 * channels, 1)
        self.act = nn.ReLU6()
        self.fc2 = nn.Conv2d(4 * channels, channels, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class GlobalLocalAttention(nn.Module):
    """Combine AMP with the local convolution branch from UNetFormer."""

    def __init__(self, channels, heads, window_size):
        super().__init__()
        self.attn = PyramidWindowAttention(
            channels, heads, window_size, qkv_bias=False)
        bn = dict(type='BN')
        self.local1 = ConvModule(
            channels, channels, 3, padding=1, norm_cfg=bn, act_cfg=None)
        self.local2 = ConvModule(
            channels, channels, 1, norm_cfg=bn, act_cfg=None)
        self.proj = DepthwiseSeparableConvModule(
            channels,
            channels,
            window_size,
            padding=(window_size - 1) // 2,
            dw_norm_cfg=bn,
            dw_act_cfg=None,
            pw_act_cfg=None)
        self.attn_x = nn.AvgPool2d((window_size, 1),
                                   stride=1,
                                   padding=(window_size // 2 - 1, 0))
        self.attn_y = nn.AvgPool2d((1, window_size),
                                   stride=1,
                                   padding=(0, window_size // 2 - 1))

    def forward(self, x, state):
        local = self.local2(x) + self.local1(x)
        tokens = x.flatten(2).transpose(1, 2)
        tokens, state = self.attn(tokens, x.shape[-2:], state)
        attention = tokens.transpose(1, 2).reshape_as(x)
        vertical = self.attn_x(F.pad(attention, (0, 0, 0, 1), mode='reflect'))
        horizontal = self.attn_y(
            F.pad(attention, (0, 1, 0, 0), mode='reflect'))
        output = vertical + horizontal + local
        return self.proj(F.pad(output, (0, 1, 0, 1), mode='reflect')), state


class UNetFormerPyramidBlock(nn.Module):
    """UNetFormer-style decoder block with AMP in its attention branch."""

    def __init__(self, channels, heads, window_size):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(channels)
        self.attn = GlobalLocalAttention(channels, heads, window_size)
        self.mlp = Mlp(channels)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x, state):
        x, state = self.attn(self.norm1(x), state)
        # The original block adds the attention result to itself.
        x = x + x
        return x + self.mlp(self.norm2(x)), state


class UNetPyramidBlock(nn.Module):
    """Use AMP in a token block following the AMMUNet decoder layout."""

    def __init__(self, channels, heads, window_size):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = PyramidWindowAttention(channels, heads, window_size)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = FFN(
            embed_dims=channels,
            feedforward_channels=4 * channels,
            act_cfg=dict(type='GELU'))

    def forward(self, x, state):
        tokens = x.flatten(2).transpose(1, 2)
        attended, state = self.attn(self.norm1(tokens), x.shape[-2:], state)
        tokens = tokens + attended
        tokens = self.ffn(self.norm2(tokens), identity=tokens)
        return tokens.transpose(1, 2).reshape_as(x), state


class WeightedFusion(nn.Module):
    """Fuse upsampled decoder features with an encoder skip connection."""

    def __init__(self, in_channels, channels):
        super().__init__()
        self.pre_conv = ConvModule(in_channels, channels, 1, act_cfg=None)
        self.weights = nn.Parameter(torch.ones(2))
        self.post_conv = ConvModule(
            channels, channels, 3, padding=1, norm_cfg=dict(type='BN'))

    def forward(self, x, skip):
        x = F.interpolate(
            x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        weights = self.weights.relu()
        weights = weights / (weights.sum() + 1e-8)
        return self.post_conv(weights[0] * self.pre_conv(skip) +
                              weights[1] * x)


class FeatureRefinementHead(nn.Module):
    """Refine the final UNetFormer features with spatial and channel gates."""

    def __init__(self, channels):
        super().__init__()
        self.pa = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Sigmoid())
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvModule(channels, channels // 16, 1, act_cfg=None), nn.ReLU6(),
            ConvModule(channels // 16, channels, 1, act_cfg=None),
            nn.Sigmoid())
        bn = dict(type='BN')
        self.shortcut = ConvModule(channels, channels, 1, norm_cfg=bn)
        self.proj = DepthwiseSeparableConvModule(
            channels,
            channels,
            3,
            padding=1,
            dw_norm_cfg=bn,
            dw_act_cfg=None,
            pw_act_cfg=None)
        self.act = nn.ReLU6()

    def forward(self, x):
        shortcut = self.shortcut(x)
        gated = self.pa(x) * x + self.ca(x) * x
        return self.act(self.proj(gated) + shortcut)


class RelativePositionBias(nn.Module):
    """Learn relative offsets for the dense window or a local 2 x 2 block."""

    def __init__(self, side, heads):
        super().__init__()
        self.side = side
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * side - 1)**2, heads))
        row = torch.arange(side) * (2 * side - 1)
        offsets = (row[:, None] + torch.arange(side)[None, :]).flatten()
        index = (offsets[:, None] + offsets[None, :]).flip(1).contiguous()
        self.index_name = ('relative_position_index_2'
                           if side == 2 else 'relative_position_index_1')
        self.register_buffer(self.index_name, index)

    def forward(self):
        index = getattr(self, self.index_name)
        bias = self.relative_position_bias_table[index]
        return bias.permute(2, 0, 1).contiguous()


@MODELS.register_module()
class AMPUNetHead(BaseDecodeHead):
    """Default decoder using the UNetFormer block and AMP attention."""

    block_type = UNetFormerPyramidBlock
    refinement_type = FeatureRefinementHead

    def __init__(self, window_size=(64, 32, 16), num_heads=8, **kwargs):
        super().__init__(**kwargs)
        shallow, middle, deep = window_size
        if deep < 2 or (shallow, middle) != (4 * deep, 2 * deep):
            raise ValueError('AMP window sizes must follow a 4:2:1 ratio.')
        channels = self.channels
        if channels % num_heads:
            raise ValueError(
                'Decoder channels must be divisible by num_heads.')
        c1, c2, c3, c4 = self.in_channels
        self.pb4 = RelativePositionBias(deep, num_heads)
        self.pb3 = RelativePositionBias(2, num_heads)
        self.pb2 = RelativePositionBias(2, num_heads)
        self.pre_conv = ConvModule(c4, channels, 1, norm_cfg=dict(type='BN'))
        self.b4 = self.block_type(channels, num_heads, deep)
        self.b3 = self.block_type(channels, num_heads, middle)
        self.p3 = WeightedFusion(c3, channels)
        self.b2 = self.block_type(channels, num_heads, shallow)
        self.p2 = WeightedFusion(c2, channels)
        self.p1 = WeightedFusion(c1, channels)
        self.fr = self.refinement_type(channels)

    def forward(self, inputs):
        skip1, skip2, skip3, deepest = self._transform_inputs(inputs)
        x, state = self.b4(self.pre_conv(deepest), [self.pb4()])
        state[0] = self.pb3()
        x, state = self.b3(self.p3(x, skip3), state)
        state[0] = self.pb2()
        x, _ = self.b2(self.p2(x, skip2), state)
        return self.cls_seg(self.fr(self.p1(x, skip1)))


@MODELS.register_module()
class AMPUNetUNetHead(AMPUNetHead):
    """UNet variant with the token blocks used by the AMMUNet layout."""

    block_type = UNetPyramidBlock
    refinement_type = nn.Identity
