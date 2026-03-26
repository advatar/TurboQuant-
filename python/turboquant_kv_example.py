
"""Minimal KV-cache style example using turboquant_reference.py."""
from __future__ import annotations

import torch
from turboquant_reference import TurboQuantMSE, TurboQuantProd

torch.manual_seed(0)

B, H, T, D = 2, 4, 16, 128

# Example tensors from an attention layer
q = torch.randn(B, H, D)          # current query
k_cache = torch.randn(B, H, T, D) # cached keys
v_cache = torch.randn(B, H, T, D) # cached values

# Instantiate quantizers once per head-dimension.
# In a production system you would typically share one instance for every
# layer/head that uses the same D.
key_quant = TurboQuantProd(D, bits=3)  # keys: inner-product optimized
val_quant = TurboQuantMSE(D, bits=3)   # values: MSE optimized

# Compress cached KV
k_code = key_quant.quantize(k_cache, pack=True)
v_code = val_quant.quantize(v_cache, pack=True)

# 1) Attention logits directly from compressed keys
logits = key_quant.score(q, k_code) / (D ** 0.5)   # [B, H, T]

# 2) Softmax as usual
attn = torch.softmax(logits, dim=-1)               # [B, H, T]

# 3) Attention output directly from compressed values
out = val_quant.weighted_sum(attn, v_code)         # [B, H, D]

print("logits:", logits.shape)
print("attn:", attn.shape)
print("out:", out.shape)
