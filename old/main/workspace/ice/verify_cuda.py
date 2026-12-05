#!/usr/bin/env python3
"""Small numerical checks for the pinned GPU kernels; never load an LLM."""
from __future__ import annotations


def verify_cuda_kernels():
    import torch
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from tiny_api_cuda import update_flatten_view

    torch.manual_seed(42)
    device, dtype = "cuda:0", torch.bfloat16
    q = torch.randn(1, 8, 4, 128, device=device, dtype=dtype)
    k = torch.randn(1, 8, 2, 128, device=device, dtype=dtype)
    v = torch.randn_like(k)
    actual = flash_attn_func(q, k, v, causal=True)
    scores = q.float().transpose(1, 2) @ k.float().repeat_interleave(2, dim=2).transpose(1, 2).transpose(-1, -2)
    scores /= 128 ** 0.5
    causal = torch.ones(8, 8, device=device, dtype=torch.bool).tril()
    scores.masked_fill_(~causal, float("-inf"))
    expected = (scores.softmax(dim=-1) @ v.float().repeat_interleave(2, dim=2).transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected, atol=0.03, rtol=0.03)

    q = torch.randn(2, 4, 128, device=device, dtype=dtype)
    k = torch.randn(8, 1, 128, device=device, dtype=dtype)
    v = torch.randn_like(k)
    cu_q = torch.tensor([0, 1, 2], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 3, 8], device=device, dtype=torch.int32)
    actual = flash_attn_varlen_func(q, k, v, cu_q, cu_k, 1, 5, causal=True)
    reference = []
    for head, (start, stop) in enumerate(((0, 3), (3, 8))):
        scores = q[head].float() @ k[start:stop, 0].float().T / (128 ** 0.5)
        reference.append(scores.softmax(dim=-1) @ v[start:stop, 0].float())
    torch.testing.assert_close(actual.float(), torch.stack(reference), atol=0.03, rtol=0.03)

    # Exact BF16 copies/one-token appends with unequal head lengths.
    lengths = torch.tensor([3, 5], device=device, dtype=torch.int32)
    old = torch.randn(8, 128, device=device, dtype=dtype)
    new = torch.randn(2, 128, device=device, dtype=dtype)
    actual = update_flatten_view(old, new, lengths, cu_k)
    expected = torch.cat((old[:3], new[:1], old[3:], new[1:]))
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    return {"status": "passed", "dtype": "bfloat16", "gpu": torch.cuda.get_device_name(0),
            "checks": ["FA2_causal_prefill_GQA_vs_float_reference", "FA2_variable_head_decode_vs_float_reference",
                       "tiny_api_cuda_unequal_head_copy_and_append_exact"],
            "note": "Kernel check only; model/input/capacity validation remains necessary."}
