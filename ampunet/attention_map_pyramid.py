# Copyright (c) OpenMMLab. All rights reserved.
# Modified for AMPUNet's hierarchical attention map pyramid.
"""Hierarchical attention map pyramid and its sparse attention operators."""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.transformer import build_dropout
from mmengine.model import BaseModule
from mmengine.utils import to_2tuple
from torch import Tensor

# The legacy decoder replaces the position bias at index zero at each stage.
AttentionState = List[Tensor]


def top_n_index_generator(attention: Tensor, count: int) -> Tensor:
    """Select the key columns most often ranked first by individual queries."""
    winners = attention.argmax(dim=-1)
    counts = torch.zeros_like(attention[..., 0, :], dtype=torch.long)
    counts.scatter_add_(-1, winners, torch.ones_like(winners))
    return counts.topk(count, dim=-1).indices


def dimension_correspond(x: Tensor, side: int) -> Tensor:
    """Group each spatial 2 x 2 neighborhood on a separate token axis."""
    batch, heads = x.shape[:2]
    half = side // 2
    tail = x.shape[3:]
    x = x.reshape(batch, heads, half, 2, half, 2, *tail)
    axes = (0, 1, 2, 4, 3, 5, *range(6, x.ndim))
    return x.permute(axes).reshape(batch, heads, half * half, 4,
                                   *tail).contiguous()


def restore_spatial_order(x: Tensor, side: int, levels: int) -> Tensor:
    """Undo the one- or two-step DCM grouping and combine attention heads."""
    batch, heads, channels = x.shape[0], x.shape[1], x.shape[-1]
    if levels == 1:
        half = side // 2
        x = x.reshape(batch, heads, half, half, 2, 2, channels)
        x = x.permute(0, 2, 4, 3, 5, 1, 6)
    else:
        quarter = side // 4
        x = x.reshape(batch, heads, quarter, quarter, 2, 2, 2, 2, channels)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1, 8)
    return x.reshape(batch, side * side, heads * channels).contiguous()


def block_attention(query: Tensor, key: Tensor, bias: Tensor) -> Tensor:
    """BAM computes a local attention map inside each aligned block."""
    return (query @ key.transpose(-2, -1) + bias).softmax(dim=-1)


def column_attention(query: Tensor,
                     key: Tensor,
                     bias: Optional[Tensor] = None) -> Tensor:
    """CAM refines the selected key columns at the current granularity."""
    logits = query.unsqueeze(3) @ key.unsqueeze(2).transpose(-2, -1)
    if bias is not None:
        logits = logits + bias
    return logits.softmax(dim=-1)


def cross_layer_attention_weighting(attention: Tensor,
                                    parent_weights: Tensor) -> Tensor:
    """CAW scales each local distribution by its inherited attention mass."""
    return attention * parent_weights


def attention_map_merging(block_output: Tensor, inherited_output: Tensor,
                          column_output: Tensor) -> Tensor:
    """AMMM combines disjoint attention regions after multiplication by V.

    Linearity allows the sparse contributions to be added in feature space
    while avoiding the construction of an expanded dense attention map.
    """
    return block_output + inherited_output + column_output


def _column_mask(attention: Tensor, indices: Tensor) -> Tensor:
    """Exclude refined columns where they overlap diagonal blocks."""
    mask = torch.ones(
        attention.shape[:4], dtype=torch.bool, device=attention.device)
    return mask.scatter_(2, indices.unsqueeze(2), False)


def _gather_columns(tokens: Tensor, indices: Tensor) -> Tensor:
    """Gather all fine tokens that belong to each selected coarse column."""
    tail = tokens.shape[3:]
    index = indices.reshape(*indices.shape, *([1] * len(tail)))
    return tokens.gather(2, index.expand(*indices.shape, *tail))


class AttentionMapPyramid(BaseModule):
    """Build dense attention once and refine its blocks and columns twice."""

    def __init__(self,
                 embed_dims: int,
                 num_heads: int,
                 window_size,
                 qkv_bias: bool = True,
                 qk_scale: Optional[float] = None,
                 attn_drop_rate: float = 0.,
                 proj_drop_rate: float = 0.,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.window_size = to_2tuple(window_size)
        self.num_heads = num_heads
        self.scale = qk_scale or (embed_dims // num_heads)**-0.5
        self.qkv = nn.Linear(embed_dims, 3 * embed_dims, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop_rate)
        self.temperature = nn.Parameter(torch.ones(1))
        self.N_select = 3

    def forward(self,
                x: Tensor,
                mask: Optional[Tensor] = None,
                global_tuple: Optional[AttentionState] = None):
        """Process one level and expose the compact maps needed downstream."""
        if global_tuple is None or len(global_tuple) not in (1, 5, 7):
            raise ValueError('Expected the AMP state for stage 1, 2, or 3.')
        if mask is not None:
            raise ValueError('AMP supports unshifted windows only.')

        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads,
                                  channels // self.num_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query = query * self.scale

        if len(global_tuple) == 1:
            x, state = self._dense_stage(query, key, value, global_tuple)
        elif len(global_tuple) == 5:
            x, state = self._middle_stage(query, key, value, global_tuple)
        else:
            x, state = self._fine_stage(query, key, value, global_tuple)
        return self.proj_drop(self.proj(x)), state

    def _dense_stage(self, query, key, value, state):
        bias = state[0]
        batch, heads, tokens, head_dim = query.shape
        attention = (query @ key.transpose(-2, -1) + bias[None]).softmax(-1)
        attention = self.attn_drop(attention / self.temperature.clamp(min=.01))
        output = (attention @ value).transpose(1, 2)
        output = output.reshape(batch, tokens, heads * head_dim)

        indices = top_n_index_generator(attention, self.N_select)
        columns = indices.unsqueeze(2).expand(-1, -1, tokens, -1)
        column_mass = attention.gather(3, columns)[..., None, None]
        block_mass = attention.diagonal(dim1=-2, dim2=-1)[..., None, None]

        # Preserve coarse off-diagonal entries outside the refined columns.
        column_mask = torch.ones_like(attention).scatter_(3, columns, 0)
        diagonal_mask = ~torch.eye(
            tokens, device=attention.device, dtype=torch.bool)
        inherited = attention * column_mask * diagonal_mask
        return output, [bias, inherited, column_mass, block_mass, indices]

    def _middle_stage(self, query, key, value, state):
        bias, inherited, column_mass, block_mass, indices = state
        side = self.window_size[0]
        query = dimension_correspond(query, side)
        key = dimension_correspond(key, side)
        value = dimension_correspond(value, side)

        key_columns = _gather_columns(key, indices)
        value_columns = _gather_columns(value, indices)
        columns = column_attention(query, key_columns)
        columns = columns * _column_mask(columns, indices)[..., None, None]
        columns = cross_layer_attention_weighting(columns, column_mass)
        column_output = (columns @ value_columns.unsqueeze(2)).sum(dim=3)

        blocks = block_attention(query, key, bias[None, :, None])
        blocks = cross_layer_attention_weighting(blocks, block_mass)
        block_output = blocks @ value
        inherited_output = (inherited @ (value.sum(dim=3) / 4)).unsqueeze(-2)

        output = attention_map_merging(block_output, inherited_output,
                                       column_output)
        output = restore_spatial_order(output, side, levels=1)
        return output, [*state, blocks, columns]

    def _fine_stage(self, query, key, value, state):
        bias, coarse, _, _, indices, middle_blocks, middle_columns = state
        side = self.window_size[0]
        batch, heads, coarse_tokens, _ = coarse.shape
        head_dim = value.shape[-1]
        count = indices.shape[-1]

        # Two DCM steps preserve the order of the inherited coarse and middle
        # blocks. The final axes index middle children and then fine children.
        query = dimension_correspond(
            dimension_correspond(query, side), side // 2)
        key = dimension_correspond(dimension_correspond(key, side), side // 2)
        value = dimension_correspond(
            dimension_correspond(value, side), side // 2)

        key_columns = _gather_columns(key, indices)
        value_columns = _gather_columns(value, indices)
        fine_columns = column_attention(query, key_columns, bias[None, :, None,
                                                                 None, None])
        column_mass = middle_columns.diagonal(dim1=-2, dim2=-1)
        fine_columns = cross_layer_attention_weighting(
            fine_columns, column_mass[..., None, None])
        fine_columns = fine_columns * _column_mask(
            fine_columns, indices)[..., None, None, None]

        fine_columns = fine_columns.permute(0, 1, 2, 4, 5, 3, 6)
        fine_columns = fine_columns.reshape(batch, heads, coarse_tokens, 4, 4,
                                            count * 4)
        fine_values = value_columns.permute(0, 1, 3, 2, 4, 5)
        fine_values = fine_values.reshape(batch, heads, 1, 4, count * 4,
                                          head_dim)
        fine_column_output = fine_columns @ fine_values

        off_diagonal = ~torch.eye(4, dtype=torch.bool, device=query.device)
        residual_columns = middle_columns * off_diagonal
        residual_columns = residual_columns.permute(0, 1, 2, 4, 3, 5)
        residual_columns = residual_columns.reshape(batch, heads,
                                                    coarse_tokens * 4,
                                                    count * 4)
        column_values = value_columns.mean(dim=-2).reshape(
            batch, heads, count * 4, head_dim)
        residual_column_output = residual_columns @ column_values

        query = query.flatten(2, 3)
        key = key.flatten(2, 3)
        blocks = block_attention(query, key, bias[None, :, None])
        block_mass = middle_blocks.diagonal(dim1=-2, dim2=-1)
        blocks = cross_layer_attention_weighting(
            blocks, block_mass.reshape(batch, heads, -1, 1, 1))
        block_output = blocks @ value.flatten(2, 3)

        coarse_output = coarse @ value.mean(dim=(3, 4))
        middle_output = (middle_blocks * off_diagonal) @ value.mean(dim=4)

        # Keep the legacy addition order to minimize floating-point drift.
        block_output = block_output.reshape(batch, heads, coarse_tokens, 4, 4,
                                            head_dim)
        inherited = coarse_output[..., None, None, :]
        output = attention_map_merging(block_output, inherited,
                                       fine_column_output)
        output = output + residual_column_output.reshape(
            batch, heads, coarse_tokens, 4, 1, head_dim)
        output = output + middle_output.unsqueeze(-2)
        # The legacy wrapper returns this size after the final stage.
        return restore_spatial_order(output, side, levels=2), coarse_tokens


class PyramidWindowAttention(BaseModule):
    """Partition spatial features into unshifted AMP windows and merge them."""

    def __init__(self,
                 embed_dims: int,
                 num_heads: int,
                 window_size: int,
                 shift_size: int = 0,
                 qkv_bias: bool = True,
                 qk_scale: Optional[float] = None,
                 attn_drop_rate: float = 0.,
                 proj_drop_rate: float = 0.,
                 dropout_layer=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if shift_size != 0:
            raise ValueError('AMP supports unshifted windows only.')
        self.window_size = window_size
        self.w_msa = AttentionMapPyramid(embed_dims, num_heads, window_size,
                                         qkv_bias, qk_scale, attn_drop_rate,
                                         proj_drop_rate)
        if dropout_layer is None:
            dropout_layer = dict(type='DropPath', drop_prob=0.)
        self.drop = build_dropout(dropout_layer)

    def forward(self,
                query: Tensor,
                hw_shape,
                global_tuple: Optional[AttentionState] = None):
        batch, tokens, channels = query.shape
        height, width = hw_shape
        if tokens != height * width:
            raise ValueError('Token count must match the spatial dimensions.')

        side = self.window_size
        pad_h, pad_w = (-height) % side, (-width) % side
        query = query.reshape(batch, height, width, channels)
        query = F.pad(query, (0, 0, 0, pad_w, 0, pad_h))
        padded_h, padded_w = query.shape[1:3]
        windows = self.window_partition(query).reshape(-1, side * side,
                                                       channels)
        windows, state = self.w_msa(windows, global_tuple=global_tuple)
        windows = windows.reshape(-1, side, side, channels)
        output = self.window_reverse(windows, padded_h, padded_w)
        output = output[:, :height, :width].reshape(batch, tokens, channels)
        return self.drop(output), state

    def window_partition(self, x: Tensor) -> Tensor:
        batch, height, width, channels = x.shape
        side = self.window_size
        x = x.reshape(batch, height // side, side, width // side, side,
                      channels)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, side, side, channels)

    def window_reverse(self, windows: Tensor, height: int,
                       width: int) -> Tensor:
        side = self.window_size
        channels = windows.shape[-1]
        x = windows.reshape(-1, height // side, width // side, side, side,
                            channels)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, height, width, channels)


# Keep the original local decoder imports and checkpoint module paths working.
WindowMSA = AttentionMapPyramid
ShiftWindowMSA = PyramidWindowAttention
