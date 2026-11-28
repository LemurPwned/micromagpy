import math

import numpy as np

DTYPE = np.float64
MU0 = 4e-7 * math.pi
GAMMA = 2.211e5
HBAR = 1.054571817e-34  # J s
ELECTRON_CHARGE = 1.602176634e-19  # C
BOLTZMANN = 1.380649e-23  # J / K


def vec(v):
    """Make ``v`` broadcast against a magnetisation of shape ``(3, nx, ny, nz)``.

    A 3-vector becomes ``(3, 1, 1, 1)``; scalars and per-cell arrays (``(3,) + n``)
    are returned as they are. Works for NumPy and JAX arrays.
    """
    v = v if hasattr(v, "ndim") else np.asarray(v, dtype=DTYPE)
    return v.reshape(3, 1, 1, 1) if v.ndim == 1 else v
