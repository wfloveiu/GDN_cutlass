"""
NCU profiling script for FlashInfer GDN (Gated Delta Net) prefill CUDA kernel.

This script profiles the FlashInfer GDN prefill kernel (SM90 TMA warp-specialized).
It uses the CUDA profiler API (cudaProfilerStart/Stop) so that NCU only
captures the final "clean" invocation — skipping JIT compilation + warmup entirely.

Kernels profiled (in one call to cuda_kernel_run):
  1. fused_gdn_gating_kernel          — gate computation (g, beta) [Triton]
  2. FlatKernelTmaWarpSpecializedDeltaRule — main GDN prefill kernel [CUDA]

Usage:
    # Profile all kernels (fast — only captures one clean invocation):
    ncu --set detailed --target-processes all --replay-mode kernel \
        --profile-from-start off \
        python ncu_profile.py

    # Profile only the main CUDA kernel:
    ncu --set detailed --target-processes all --replay-mode kernel \
        --profile-from-start off \
        --kernel-name "flash.*delta.*" \
        python ncu_profile.py

    # Save to file for GUI analysis:
    ncu --set detailed --target-processes all --replay-mode kernel \
        --profile-from-start off \
        -o gdn_prefill_profile \
        python ncu_profile.py

Standalone (just runs the kernel, useful for testing):
    python ncu_profile.py [num_seqs] [seq_len]
"""
import sys

import torch

from bench import cuda_kernel_run, make_inputs

# ===================== Default config =====================
NUM_Q_HEADS = 4
NUM_K_HEADS = 4
NUM_V_HEADS = 8
HEAD_SIZE = 128


def main():
    # Parse optional args: num_seqs seq_len
    num_seqs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    seq_len = int(sys.argv[2]) if len(sys.argv) > 2 else 8192

    torch.manual_seed(42)
    args = make_inputs(
        num_seqs, seq_len,
        num_q_heads=NUM_Q_HEADS,
        num_k_heads=NUM_K_HEADS,
        num_v_heads=NUM_V_HEADS,
        head_size=HEAD_SIZE,
    )
    total_T = num_seqs * seq_len

    print(f"[ncu_profile] Config: num_seqs={num_seqs}, seq_len={seq_len}, "
          f"total_T={total_T}")
    print(f"[ncu_profile] Heads: Q={NUM_Q_HEADS}, K={NUM_K_HEADS}, "
          f"V={NUM_V_HEADS}, head_size={HEAD_SIZE}")

    # ---- Warmup: triggers JIT compilation ----
    # NCU does NOT profile this region (--profile-from-start off)
    print("[ncu_profile] Warmup (JIT compile + warmup)...", flush=True)
    for _ in range(3):
        cuda_kernel_run(*args)
    torch.cuda.synchronize()

    # ---- Profiled launch: only this call is captured by NCU ----
    print("[ncu_profile] Starting profiler...", flush=True)
    torch.cuda.cudart().cudaProfilerStart()

    output, final_state = cuda_kernel_run(*args)
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStop()
    print("[ncu_profile] Profiler stopped.", flush=True)

    print(f"[ncu_profile] Done. output shape={output.shape}, "
          f"state shape={final_state.shape}")


if __name__ == "__main__":
    main()
