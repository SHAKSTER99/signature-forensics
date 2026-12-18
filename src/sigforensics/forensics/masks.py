"""Ink and paper masks, and small-component counts."""

from __future__ import annotations

import numpy as np


def luminance(rgb: np.ndarray) -> np.ndarray:
    values = rgb.astype(np.float32)
    return 0.2126 * values[..., 0] + 0.7152 * values[..., 1] + 0.0722 * values[..., 2]


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    height, width = mask.shape
    padded = np.pad(mask.astype(bool), radius, mode="constant", constant_values=False)
    out = np.zeros((height, width), dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            if (dy - radius) ** 2 + (dx - radius) ** 2 > radius * radius:
                continue
            out |= padded[dy:dy + height, dx:dx + width]
    return out


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return ~dilate(~mask.astype(bool), radius)


def ink_and_paper(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(gray, ink, paper)``.

    Ink is darker than the local page. The paper mask steps two pixels away
    from the ink so the stroke edge does not colour the paper measurement.
    """
    gray = luminance(rgb)
    # Strokes are the dark tail. A shaded or pasted patch of paper is not ink.
    cutoff = min(110.0, float(np.percentile(gray, 25)))
    ink = gray < cutoff
    if float(ink.mean()) > 0.22:
        ink = gray < min(cutoff, float(np.percentile(gray, 6)))
    paper = ~dilate(ink, 2)
    if int(paper.sum()) < 50:
        paper = ~ink
    return gray, ink, paper


def count_small_components(mask: np.ndarray, min_area: int = 2, max_area: int = 40) -> int:
    """Count 4-connected components whose area is inside ``[min_area, max_area]``."""
    height, width = mask.shape
    seen = np.zeros(height * width, dtype=bool)
    count = 0
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        start = y * width + x
        if seen[start]:
            continue
        stack = [(y, x)]
        seen[start] = True
        area = 0
        overflow = False
        while stack:
            cy, cx = stack.pop()
            area += 1
            if area > max_area:
                overflow = True
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if ny < 0 or nx < 0 or ny >= height or nx >= width or not mask[ny, nx]:
                    continue
                index = ny * width + nx
                if seen[index]:
                    continue
                seen[index] = True
                stack.append((ny, nx))
        if not overflow and area >= min_area:
            count += 1
    return count
