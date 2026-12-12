"""
Environment setup (replaces mamba_setup.py) and seeding.

Call setup_environment() before anything imports torch / mamba_ssm.
"""
import glob
import os
import random
import sys

from .config import CODEBASE_DIR

# Atipa HPC CUDA location used for every original run. Only applied if it exists.
_DEFAULT_CUDA_HOME = "/opt/ohpc/pub/apps/nvidia/nvhpc/24.11/Linux_x86_64/24.11/cuda/12.6"


def _mamba_candidates():
    env = os.environ.get("MAMBA_DIR")
    cands = [env] if env else []
    cands.append(os.path.join(CODEBASE_DIR, "mamba-main"))      # ./mamba-main (cloned + built, see README)
    return [os.path.abspath(c) for c in cands if c and os.path.isdir(os.path.join(c, "mamba_ssm"))]


def setup_environment(verbose=True):
    # CUDA toolchain (needed when mamba_ssm JIT-compiles / loads its kernels)
    cuda_home = os.environ.get("CUDA_HOME") or (_DEFAULT_CUDA_HOME if os.path.isdir(_DEFAULT_CUDA_HOME) else None)
    if cuda_home:
        os.environ["CUDA_HOME"] = cuda_home
        os.environ["CUDA_PATH"] = cuda_home
        os.environ["CPATH"] = f"{cuda_home}/targets/x86_64-linux/include:" + os.environ.get("CPATH", "")
        os.environ["LD_LIBRARY_PATH"] = (f"{cuda_home}/lib64:{cuda_home}/targets/x86_64-linux/lib:"
                                         + os.environ.get("LD_LIBRARY_PATH", ""))
        if os.path.exists("/usr/bin/gcc"):
            os.environ.setdefault("CC", "/usr/bin/gcc")
            os.environ.setdefault("CXX", "/usr/bin/g++")

    # mamba_ssm: use a pip-installed copy if present, otherwise a source tree on sys.path.
    # Prefer a tree that already contains the compiled selective_scan_cuda extension.
    cands = _mamba_candidates()
    compiled = [c for c in cands if glob.glob(os.path.join(c, "selective_scan_cuda*.so"))]
    chosen = (compiled or cands or [None])[0]
    if chosen and chosen not in sys.path:
        sys.path.insert(0, chosen)
    if verbose:
        print(f"[env] CUDA_HOME = {cuda_home or '(not set)'}")
        print(f"[env] mamba-main = {chosen or '(none found; relying on pip-installed mamba_ssm)'}")


def seed_everything(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
