"""Batched multi-head attention with per-head pairwise bias and safe masking."""
import math
import torch
from torch import nn

class MultiHeadAttention(nn.Module):
    def __init__(self, dModel: int, numHeads: int):
        super().__init__()
        if numHeads <= 0 or dModel <= 0 or dModel % numHeads != 0:
            raise ValueError("dModel must be a positive multiple of numHeads.")
        self.numHeads, self.dModel = numHeads, dModel
        self.dk = self.headDim = dModel // numHeads
        self.qMat = nn.Linear(dModel, dModel)
        self.kMat = nn.Linear(dModel, dModel)
        self.vMat = nn.Linear(dModel, dModel)
        self.oMat = nn.Linear(dModel, dModel)

    def forward(self, query, key, value, mask=None, attention_bias=None):
        unbatched = query.ndim == 2
        if unbatched:
            query, key, value = query[None], key[None], value[None]
        b, nq, _ = query.shape
        nk = key.shape[1]
        def project(layer, x):
            return layer(x).reshape(b, x.shape[1], self.numHeads, self.dk).transpose(1, 2)
        Q, K, V = project(self.qMat, query), project(self.kMat, key), project(self.vMat, value)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dk)
        if attention_bias is not None:
            scores = scores + attention_bias
        if mask is not None:
            if mask.ndim == 1:
                mask = mask[None, None, None, :]
            elif mask.ndim == 2:
                mask = mask[:, None, None, :]  # [batch, keys]
            elif mask.ndim == 3:
                mask = mask[:, None, :, :]
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask  # additive 0 / -inf attention mask
        all_masked = torch.isneginf(scores).all(-1, keepdim=True)
        safe_scores = scores.masked_fill(all_masked, 0.0)
        weights = safe_scores.softmax(-1).masked_fill(all_masked, 0.0)
        context = (weights @ V).transpose(1, 2).contiguous().reshape(b, nq, self.dModel)
        output = self.oMat(context)
        # Even the output projection's bias must not revive an all-masked query.
        output = output.masked_fill(all_masked.all(1), 0.0)
        return output[0] if unbatched else output
