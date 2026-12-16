import typing as t
import torch
import torch.nn as nn


def truncate_pad(line: list, num_steps: int, padding_token):
    '''
    inputs: line, num_steps, padding_token
        text: 1D list
        num_steps: integer, setup sequence length
        padding_token: element to pad up to num_steps length

    returns: a 1D list, denoted as L

    explains:
        truncate what exceeds num_steps, or pad padding_token when it shorts
    '''
    if len(line) >= num_steps:
        return line[:num_steps]
    else:
        return line + [padding_token] * (num_steps - len(line))



def chunk_seq_to_batch(seq: torch.Tensor, tgt_L: int, overlap: int = 0, pad_value: int = 0):
    '''
    seq: tensor of [n, cat_L] 或 [cat_L,]  即 n或1 条 长度为 cat_L 的序列. cat_L 是指该序列可能是 concated sequence
    tgt_L: 目标 seq batch [B, n, tgt_L] 的长度. 从 cat_L 上以 tgt_L-overlap 为步距, tgt_L 为滑动窗口, 滑动得到 batch
    overlap: 在 cat_L 上滑动时的重叠长度, tgt_L - overlap = 滑动步距. 默认为 0 即默认前后滑动窗口没有重叠
    pad_value: padding值
    '''
    assert overlap < tgt_L, f'overlap must smaller than tgt_L'
    stride = tgt_L - overlap

    if len(seq.shape) == 2:
        cat_L  = seq.size(1)
        assert cat_L >= tgt_L
        # pad: (last dim 左，last dim 右，last 2nd dim 上，last 2nd dim 下...)
        seq = nn.functional.pad(seq, (0, stride - (cat_L-tgt_L)%stride), mode='constant', value=pad_value)
        # [n, L]/[L, 1] --unfold_on_1--> [n, L/w, w]/[L, stride, 1] --transpose_01--> [L/w, n, w]/[stride, L, 1]
        return seq.unfold(-1, tgt_L, stride).transpose(0,1) # [L/w=B, n, w]/[stride, L, 1]
    elif len(seq.shape) == 1:
        cat_L  = seq.size(0)
        assert cat_L >= tgt_L
        seq = nn.functional.pad(seq, (0, stride - (cat_L-tgt_L)%stride), mode='constant', value=pad_value)
        # [L,]/[1,] --unfold_on_0--> [L/w, w]/[stride, 1]
        return seq.unfold(-1, tgt_L, stride)
    else:
        raise ValueError(f'wrong shape for seq. must be 2D or 1D tensor')