"""Reproducibility helpers."""
from __future__ import annotations

import os
import random

import numpy as np


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (if available) for reproducibility.

    Note: full determinism on CUDA also requires
    ``torch.backends.cudnn.deterministic = True`` and
    ``torch.use_deterministic_algorithms(True)`` plus an env var. We do *not*
    enable that globally because it disables several fast kernels; the
    training script enables it on demand.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is optional at preprocessing time
        pass
