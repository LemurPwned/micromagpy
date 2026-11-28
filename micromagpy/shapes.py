import numpy as np

from .config import DTYPE


def init_m(n: tuple[int]):
    m = np.zeros((3,) + tuple(n), dtype=DTYPE)
    m[0, 1:-1] = 1.0
    m[1, [-1, 0]] = 1.0
    m_pad = np.zeros([3] + [2 * i - 1 for i in n], dtype=DTYPE)
    return m, m_pad


def span_grid(n: tuple[int]):
    """Index grid of shape ``(4, 3) + n``: ``grid[1]`` / ``grid[2]`` / ``grid[3]`` are the x / y / z cell indices."""
    return np.mgrid[:3, : n[0], : n[1], : n[2]]


def circular_mask(x0, y0, r, grid):
    _, xx, yy, _ = grid
    shape = (xx - x0) ** 2 + (yy - y0) ** 2
    return shape <= r**2


def elliptical_mask(x0, y0, r1, r2, grid):
    """Generate an elliptical mask."""
    _, xx, yy, _ = grid
    shape = (xx - x0) ** 2 / r1**2 + (yy - y0) ** 2 / r2**2
    return shape <= 1
