"""
Self-contained JIT compilation system for GDN prefill kernel on SM90.

Minimal extraction from FlashInfer's JIT infrastructure. Compiles the GDN
prefill CUDA kernel using Jinja2 template instantiation + ninja build,
then loads the shared library via tvm_ffi.

Dependencies: CUDA toolkit (>=12.3), PyTorch, apache-tvm-ffi, ninja, jinja2.
"""

import functools
import itertools
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import List, Optional

import jinja2
import torch
import tvm_ffi

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
CSRC_DIR = _THIS_DIR / "csrc"
INCLUDE_DIR = _THIS_DIR / "include"


def _find_cutlass_root() -> Path:
    """Locate CUTLASS installation directory."""
    # 1. Environment variable override
    env = os.environ.get("CUTLASS_PATH")
    if env:
        p = Path(env)
        if (p / "include").is_dir():
            return p
        raise RuntimeError(
            f"CUTLASS_PATH={env} does not contain an include/ directory"
        )

    # 2. Bundled copy in this project (3rdparty/cutlass)
    local_cutlass = _THIS_DIR / "3rdparty" / "cutlass"
    if (local_cutlass / "include").is_dir():
        return local_cutlass

    raise RuntimeError(
        "Cannot find CUTLASS. The bundled 3rdparty/cutlass/ is missing.\n"
        "Either restore it or set CUTLASS_PATH=/path/to/cutlass."
    )


def _find_cuda_home() -> str:
    """Locate CUDA installation."""
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        return cuda_home
    try:
        nvcc = subprocess.check_output(["which", "nvcc"], text=True).strip()
        return str(Path(nvcc).parent.parent)
    except (subprocess.CalledProcessError, FileNotFoundError):
        default = "/usr/local/cuda"
        if Path(default).exists():
            return default
    raise RuntimeError("Cannot find CUDA installation. Set CUDA_HOME.")


# ---------------------------------------------------------------------------
# Code generation (Jinja2 template instantiation)
# ---------------------------------------------------------------------------

def _generate_kernel_instances(gen_dir: Path) -> List[Path]:
    """Generate .cu files for parallel compilation.

    Only the variants we actually need are compiled.
    Currently: bf16, is_gva=true, needs_beta=true, needs_alpha=true, init_state=true.
    Add more entries to VARIANTS below if you need other combinations.
    """
    gen_dir.mkdir(parents=True, exist_ok=True)

    with open(CSRC_DIR / "gdn_prefill_sm90_kernel_inst.jinja") as f:
        template = jinja2.Template(f.read())

    # -----------------------------------------------------------------
    # Only compile the variants you need.
    # Format: (dtype_name, c++ type, is_gva, needs_beta, needs_alpha, init_state)
    # -----------------------------------------------------------------
    VARIANTS = [
        ("bf16", "nv_bfloat16", True, True, True, True),
        # Uncomment below to add more variants as needed:
        # ("bf16", "nv_bfloat16", True, True, True, False),
        # ("half", "half",        True, True, True, True),
    ]

    source_paths: List[Path] = []
    for dtype_name, dtype, is_gva, needs_beta, needs_alpha, init_state in VARIANTS:
        suffix = (
            f"{dtype_name}_g{int(is_gva)}b{int(needs_beta)}"
            f"a{int(needs_alpha)}i{int(init_state)}"
        )
        filename = f"gdn_prefill_kernel_{suffix}.cu"
        dest = gen_dir / filename
        source_paths.append(dest)

        content = template.render(
            dtype=dtype,
            is_gva=str(is_gva).lower(),
            needs_beta=str(needs_beta).lower(),
            needs_alpha=str(needs_alpha).lower(),
            init_state=str(init_state).lower(),
        )
        _write_if_different(dest, content)

    # Copy static source files
    for fname in ["gdn_prefill_launcher.cu", "prefill_kernel_delta_rule_sm90.cu"]:
        src = CSRC_DIR / fname
        dest = gen_dir / fname
        _write_if_different(dest, src.read_text())
        source_paths.append(dest)

    return source_paths


def _write_if_different(path: Path, content: str) -> None:
    """Write file only if contents changed (avoids unnecessary recompilation)."""
    if path.exists():
        if path.read_text() == content:
            return
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


# ---------------------------------------------------------------------------
# Ninja build generation
# ---------------------------------------------------------------------------

def _generate_ninja(
    name: str,
    sources: List[Path],
    build_dir: Path,
    cuda_home: str,
    cutlass_root: Path,
) -> Path:
    """Generate a build.ninja file for compiling the kernel."""
    build_dir.mkdir(parents=True, exist_ok=True)
    ninja_path = build_dir / "build.ninja"

    # Include paths
    system_includes = [
        sysconfig.get_path("include"),
        f"{cuda_home}/include",
        str(INCLUDE_DIR.resolve()),
        str(CSRC_DIR.resolve()),
        str((cutlass_root / "include").resolve()),
        str((cutlass_root / "tools" / "util" / "include").resolve()),
        tvm_ffi.libinfo.find_include_path(),
        tvm_ffi.libinfo.find_dlpack_include_path(),
    ]
    # Add CUDA cccl if present
    cccl = Path(cuda_home) / "include" / "cccl"
    if cccl.is_dir():
        system_includes.append(f"{cuda_home}/include/cccl")

    glibcxx_abi = str(int(torch._C._GLIBCXX_USE_CXX11_ABI))
    common_flags = [f"-D_GLIBCXX_USE_CXX11_ABI={glibcxx_abi}"]
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        common_flags.append("-DPy_LIMITED_API=0x03090000")
    for inc in system_includes:
        common_flags.append(f"-isystem {inc}")

    nvcc_threads = os.environ.get("FLASHINFER_NVCC_THREADS", "1")
    cuda_cflags = [
        *common_flags,
        "--compiler-options=-fPIC",
        "--expt-relaxed-constexpr",
        f"--threads={nvcc_threads}",
        "-std=c++20",
        "-use_fast_math",
        "-DNDEBUG",
        "-O3",
        # SM90 (Hopper) + SM100 (Blackwell, backward-compatible with SM90 TMA features)
        "-gencode=arch=compute_90a,code=sm_90a",
        "-gencode=arch=compute_100a,code=sm_100a",
        "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
        "-DFLAT_SM90A_ENABLED",
        # FlashInfer dtype enables
        "-DFLASHINFER_ENABLE_F16",
        "-DFLASHINFER_ENABLE_BF16",
        "-DFLASHINFER_ENABLE_FP8_E4M3",
        "-DFLASHINFER_ENABLE_FP8_E5M2",
        "-DFLASHINFER_ENABLE_FP8_E8M0",
        "-DFLASHINFER_ENABLE_FP4_E2M1",
    ]

    # Check for CUDA >= 12.8 to add -static-global-template-stub
    try:
        txt = subprocess.check_output(
            [f"{cuda_home}/bin/nvcc", "--version"], text=True
        )
        import re
        m = re.search(r"release (\d+)\.(\d+)", txt)
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            if major > 12 or (major == 12 and minor >= 8):
                cuda_cflags.append("-static-global-template-stub=false")
    except Exception:
        pass

    cc_env = os.environ.get("CC")
    if cc_env:
        cuda_cflags = ["-ccbin", cc_env] + cuda_cflags

    ldflags = [
        "-shared",
        f"-L{cuda_home}/lib64",
        f"-L{cuda_home}/lib64/stubs",
        "-lcudart",
        "-lcuda",
    ]

    cxx = os.environ.get("CXX", "c++")
    nvcc = os.environ.get("FLASHINFER_NVCC", f"{cuda_home}/bin/nvcc")

    def join_ml(vs):
        return " $\n    ".join(vs)

    lines = [
        "ninja_required_version = 1.3",
        f"cxx = {cxx}",
        f"nvcc = {nvcc}",
        "",
        "cuda_cflags = " + join_ml(cuda_cflags),
        "ldflags = " + join_ml(ldflags),
        "",
        "rule cuda_compile",
        "  command = $nvcc --generate-dependencies-with-compile "
        "--dependency-output $out.d $cuda_cflags -c $in -o $out",
        "  depfile = $out.d",
        "  deps = gcc",
        "",
        "rule link",
        "  command = $cxx $in $ldflags -o $out",
        "",
    ]

    objects = []
    for src in sources:
        obj_name = f"{src.parent.name}_{src.stem}.cuda.o"
        obj = str((build_dir / obj_name).resolve())
        objects.append(obj)
        lines.append(f"build {obj}: cuda_compile {src.resolve()}")

    lines.append("")
    output_so = str((build_dir / f"{name}.so").resolve())
    lines.append(f"build {output_so}: link " + " ".join(objects))
    lines.append(f"default {output_so}")
    lines.append("")

    _write_if_different(ninja_path, "\n".join(lines))
    return ninja_path


def _run_ninja(build_dir: Path, ninja_path: Path, verbose: bool = False) -> None:
    """Execute ninja build."""
    build_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ninja", "-v",
        "-C", str(build_dir.resolve()),
        "-f", str(ninja_path.resolve()),
    ]
    max_jobs = os.environ.get("MAX_JOBS")
    if max_jobs and max_jobs.isdigit():
        cmd += ["-j", max_jobs]

    sys.stdout.flush()
    sys.stderr.flush()
    try:
        subprocess.run(
            cmd,
            stdout=None if verbose else subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(build_dir.resolve()),
            check=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        msg = "Ninja build failed."
        if e.output:
            msg += " Ninja output:\n" + e.output
        raise RuntimeError(msg) from e


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@functools.cache
def build_and_load_module():
    """Build the GDN prefill SM90 kernel and return the loaded module.

    Results are cached so subsequent calls return immediately.
    """
    cuda_home = _find_cuda_home()
    cutlass_root = _find_cutlass_root()

    name = "gdn_prefill_sm90_standalone"
    cache_dir = _THIS_DIR / ".cache"
    gen_dir = cache_dir / "generated"
    build_dir = cache_dir / "build"

    # Step 1: Generate source files
    sources = _generate_kernel_instances(gen_dir)

    # Step 2: Generate ninja build
    ninja_path = _generate_ninja(name, sources, build_dir, cuda_home, cutlass_root)

    # Step 3: Build
    so_path = build_dir / f"{name}.so"
    verbose = os.environ.get("FLASHINFER_JIT_VERBOSE", "0") == "1"
    _run_ninja(build_dir, ninja_path, verbose)

    if not so_path.exists():
        raise RuntimeError(f"Build succeeded but {so_path} not found")

    # Step 4: Load
    return tvm_ffi.load_module(str(so_path))
