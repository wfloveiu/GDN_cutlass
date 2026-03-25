"""
Standalone GDN (Gated Delta Net) prefill API for SM90.

Simplified extraction from FlashInfer's flashinfer/gdn_prefill.py.
No dependency on the flashinfer package.
"""

import functools
from typing import Optional, Tuple, Union

import torch

from build import build_and_load_module

# ---------------------------------------------------------------------------
# Lightweight utilities (inlined from flashinfer.utils)
# ---------------------------------------------------------------------------

_workspace_cache: dict = {}


def _get_cache_buf(name: str, size: int, device: torch.device) -> torch.Tensor:
    """Get or allocate a cached workspace buffer."""
    key = (name, device)
    buf = _workspace_cache.get(key)
    if buf is None or buf.numel() < size:
        buf = torch.empty(size, dtype=torch.uint8, device=device)
        _workspace_cache[key] = buf
    return buf


def _get_sm_count(device: torch.device) -> int:
    """Get the number of SMs on the device."""
    return torch.cuda.get_device_properties(device).multi_processor_count


# ---------------------------------------------------------------------------
# Module loading (cached)
# ---------------------------------------------------------------------------

@functools.cache
def _get_module():
    """Build and load the GDN prefill kernel module."""
    return build_and_load_module()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    output: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Chunked Gated Delta Rule (GDN) attention for prefill.

    This implements the gated delta rule linear attention mechanism for efficient
    training and inference. Supports both GQA (grouped query attention) and GVA
    (grouped value attention) configurations.

    Args:
        q: Queries ``[total_seq_len, num_q_heads, head_size]``.
        k: Keys ``[total_seq_len, num_k_heads, head_size]``.
        v: Values ``[total_seq_len, num_v_heads, head_size]``.
        g: Forget gate (alpha) ``[total_seq_len, num_sab_heads]``, float32. Optional.
        beta: Update gate ``[total_seq_len, num_sab_heads]``, float32. Optional.
        scale: Scale factor. Defaults to ``1/sqrt(head_size)``.
        initial_state: Initial KV state ``[num_seqs, num_sab_heads, head_size, head_size]``.
        output_final_state: Whether to return the final state.
        cu_seqlens: Cumulative sequence lengths ``[num_seqs + 1]``, int64. Required.
        use_qk_l2norm_in_kernel: Whether to use QK L2 normalization.
        output: Pre-allocated output tensor. Optional.
        output_state: Pre-allocated output state tensor. Optional.

    Returns:
        output or (output, final_state) depending on output_final_state.
    """
    assert cu_seqlens is not None, "cu_seqlens is required for varlen mode"

    num_seqs = cu_seqlens.size(0) - 1
    total_seq_len = q.size(0)
    num_q_heads = q.size(1)
    num_v_heads = v.size(1)
    head_size = q.size(2)
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = num_o_heads

    # Allocate output if not provided
    if output is None:
        output = torch.empty(
            (total_seq_len, num_o_heads, head_size),
            dtype=q.dtype,
            device=q.device,
        )

    # Allocate output_state (kernel always writes state)
    if output_state is None:
        output_state = torch.empty(
            (num_seqs, num_sab_heads, head_size, head_size),
            dtype=torch.float32,
            device=q.device,
        )



    # Prepare workspace buffer for TMA Store (128B tensormap per SM)
    workspace_size = _get_sm_count(q.device) * 128
    workspace_buffer = _get_cache_buf("gdn_prefill_workspace", workspace_size, q.device)

    _get_module().gdn_prefill(
        output,
        output_state,
        q,
        k,
        v,
        cu_seqlens.to(torch.int64),
        initial_state,
        g,
        beta,
        scale if scale is not None else 0.0,
        workspace_buffer,
    )

    if output_final_state:
        return output, output_state
    else:
        return output
