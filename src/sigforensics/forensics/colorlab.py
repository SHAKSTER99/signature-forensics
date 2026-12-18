"""sRGB to CIE L*a*b* for scan colour, not a calibrated print measurement.

The white point is the sum of the sRGB-to-XYZ matrix, so a file pixel of
(255, 255, 255) lands on L* = 100, a* = 0, b* = 0. A scanner rarely embeds
the profile that would make this a true CIE measurement. Treat the numbers
as a stable description of the file's colour, comparable inside one image
and only cautiously between two images.
"""

from __future__ import annotations

import numpy as np

# IEC 61966-2-1 linear sRGB to XYZ.
_MATRIX = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
_WHITE = _MATRIX.sum(axis=1)
_DELTA = 6.0 / 29.0


def _srgb_to_linear(channel: np.ndarray) -> np.ndarray:
    c = channel / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lab_f(t: np.ndarray) -> np.ndarray:
    return np.where(t > _DELTA ** 3, np.cbrt(t), t / (3 * _DELTA ** 2) + 4.0 / 29.0)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """``rgb`` is uint8 H x W x 3. Returns float64 H x W x 3 of L*, a*, b*."""
    linear = np.stack([_srgb_to_linear(rgb[..., i].astype(np.float64)) for i in range(3)], axis=-1)
    xyz = linear @ _MATRIX.T
    scaled = xyz / _WHITE
    f = _lab_f(scaled)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    diff = np.asarray(lab_a, dtype=np.float64) - np.asarray(lab_b, dtype=np.float64)
    return float(np.sqrt(np.sum(diff * diff)))


def mean_lab(lab: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    if mask.shape != lab.shape[:2] or int(mask.sum()) == 0:
        return None
    return lab[mask].mean(axis=0)
