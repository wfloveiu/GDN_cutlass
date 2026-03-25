"""
Modal deployment for GDN prefill FlashInfer CUDA kernel on B200 (SM100).

Usage:
    modal run run_on_modal.py --which bench   # correctness + benchmark
    modal run run_on_modal.py --which ncu     # NCU profiling
    modal run run_on_modal.py --which all     # bench then ncu
"""

import subprocess
from pathlib import Path

import modal

APP_NAME = "gdn-prefill-flashinfer-b200"
PROJECT_ROOT = Path(__file__).resolve().parent

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("gcc", "g++", "ninja-build")
    .run_commands(
        "pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128",
    )
    .pip_install_from_requirements(str(PROJECT_ROOT / "requirements.txt"))
    .add_local_dir(
        str(PROJECT_ROOT),
        remote_path="/root/gdn_prefill",
        copy=True,
    )
    .workdir("/root/gdn_prefill")
)


def _run_cmd(cmd: list[str]):
    print(f"\n[Modal] Running: {' '.join(cmd)}\n", flush=True)
    subprocess.run(cmd, check=True)


@app.function(image=image, gpu="B200", timeout=60 * 60)
def run_bench():
    """Run correctness test + benchmark for FlashInfer GDN prefill kernel."""
    _run_cmd(["python", "bench.py"])


@app.function(image=image, gpu="B200", timeout=60 * 60)
def run_ncu(
    kernel_filter: str = "",
    ncu_set: str = "detailed",
    num_seqs: int = 4,
    seq_len: int = 8192,
):
    """
    Run NCU profiling on FlashInfer GDN prefill CUDA kernel.

    Args:
        kernel_filter: regex to filter kernel names (e.g. "flash.*delta.*").
                       Empty string = profile all kernels.
        ncu_set:       ncu metric set — "basic", "detailed", or "full".
        num_seqs:      number of sequences.
        seq_len:       sequence length per sequence.
    """
    cmd = [
        "ncu",
        "--set", ncu_set,
        "--profile-from-start", "off",
        "--target-processes", "all",
        "--replay-mode", "kernel",
        "--page", "details",
        "--csv",
    ]
    if kernel_filter:
        cmd += ["--kernel-name", kernel_filter]

    cmd += [
        "python", "ncu_profile.py",
        str(num_seqs), str(seq_len),
    ]
    _run_cmd(cmd)


@app.function(image=image, gpu="B200", timeout=60 * 60)
def run_all():
    """Run benchmark then NCU profiling sequentially."""
    _run_cmd(["python", "bench.py"])
    _run_cmd([
        "ncu",
        "--set", "detailed",
        "--profile-from-start", "off",
        "--target-processes", "all",
        "--replay-mode", "kernel",
        "--page", "details",
        "--csv",
        "python", "ncu_profile.py",
    ])


@app.local_entrypoint()
def main(which: str = "all"):
    dispatch = {
        "bench": run_bench,
        "ncu": run_ncu,
        "all": run_all,
    }
    fn = dispatch.get(which)
    if fn is None:
        raise ValueError(
            f"Unknown option: {which}. Choose from {' / '.join(dispatch)}"
        )
    fn.remote()
