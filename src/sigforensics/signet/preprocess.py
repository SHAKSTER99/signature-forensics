"""Signature crop normalisation used by SigNet.

The steps follow Hafemann, Sabourin, and Oliveira and the sigver reference
implementation: Otsu background suppression, centre the ink on a large canvas
by its centre of mass, invert to white strokes on black, resize to 170x242,
then take the centre 150x220. Pixels are left as uint8 here. The network
divides by 255 so the range is 0..1.

This is an independent implementation of that published procedure. Dark ink
on a light ground is the expected input, which is what a document crop looks
like. A crop that is already mostly black, with light strokes, is inverted
once so the same procedure can run.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from sigforensics.errors import EmptyInk, UserError
from sigforensics.signet.constants import INPUT_HEIGHT, INPUT_WIDTH

CANVAS_SIZE = (952, 1360)  # height, width
RESIZE_SIZE = (170, 242)  # height, width
INPUT_SIZE = (INPUT_HEIGHT, INPUT_WIDTH)


def to_gray_u8(image: Image.Image) -> np.ndarray:
    """Return an 8-bit luminance image. Alpha is composited onto white."""
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.getchannel("A"))
        image = background
    elif image.mode == "P":
        image = image.convert("RGBA")
        return to_gray_u8(image)
    if image.mode == "L":
        return np.asarray(image, dtype=np.uint8)
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    # skimage.color.rgb2gray coefficients, so a colour crop matches that path closely.
    gray = 0.2125 * rgb[..., 0] + 0.7154 * rgb[..., 1] + 0.0721 * rgb[..., 2]
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def otsu_threshold(gray_u8: np.ndarray) -> int:
    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0 or int(np.count_nonzero(hist)) < 2:
        return int(np.argmax(hist)) if total else 127
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    sigma = np.zeros(256, dtype=np.float64)
    valid = denom > 1e-12
    sigma[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
    return int(np.argmax(sigma))


def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    return kernel


def gaussian_blur(image: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    kernel = _gaussian_kernel(sigma)
    radius = len(kernel) // 2
    padded = np.pad(image.astype(np.float64), radius, mode="reflect")
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    blurred = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, horizontal)
    return blurred


def _resize_gray(image: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Resize without stretching, then centre-crop to ``size_hw`` (height, width)."""
    height, width = size_hw
    width_ratio = float(image.shape[1]) / width
    height_ratio = float(image.shape[0]) / height
    if width_ratio > height_ratio:
        resize_height = height
        resize_width = int(round(image.shape[1] / height_ratio))
    else:
        resize_width = width
        resize_height = int(round(image.shape[0] / width_ratio))
    resized = Image.fromarray(image).resize((resize_width, resize_height), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.uint8)
    if width_ratio > height_ratio:
        start = int(round((resize_width - width) / 2.0))
        return arr[:, start:start + width]
    start = int(round((resize_height - height) / 2.0))
    return arr[start:start + height, :]


def _crop_center(image: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    start_y = (image.shape[0] - size_hw[0]) // 2
    start_x = (image.shape[1] - size_hw[1]) // 2
    return image[start_y:start_y + size_hw[0], start_x:start_x + size_hw[1]]


def preprocess_signature(gray_u8: np.ndarray, canvas_size: tuple[int, int] = CANVAS_SIZE) -> np.ndarray:
    """Return a 150x220 uint8 image, white ink on black, ready to divide by 255."""
    if gray_u8.ndim != 2:
        raise UserError("A signature crop must be a single-channel image at this stage.")
    img = gray_u8.astype(np.uint8)
    if img.size == 0:
        raise EmptyInk("The signature crop is empty.")
    # A full-bleed dark crop is usually light ink on a black ground.
    if float(img.mean()) < 110:
        img = np.bitwise_not(img)

    threshold = otsu_threshold(img)
    # A thin stroke is a small dark tail. Otsu on a nearly white crop can sit
    # so high, or a blur can lift the stroke so far, that the ink disappears.
    # Measure the stroke against the bright background instead.
    background = float(np.percentile(img, 90))
    ink = img < max(40.0, background - 25.0)
    ys, xs = np.nonzero(ink)
    if ys.size < 15:
        raise EmptyInk("No stroke was found in this crop. Use a tight crop of dark ink on a light ground.")

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = img[y0:y1, x0:x1]
    r_center = int(ys.mean() - y0)
    c_center = int(xs.mean() - x0)

    max_rows, max_cols = canvas_size
    img_rows, img_cols = cropped.shape
    r_start = max_rows // 2 - r_center
    c_start = max_cols // 2 - c_center

    if img_rows > max_rows:
        r_start = 0
        crop_start = (img_rows - max_rows) // 2
        cropped = cropped[crop_start:crop_start + max_rows, :]
        img_rows = max_rows
    else:
        extra_r = (r_start + img_rows) - max_rows
        if extra_r > 0:
            r_start -= extra_r
        if r_start < 0:
            r_start = 0

    if img_cols > max_cols:
        c_start = 0
        crop_start = (img_cols - max_cols) // 2
        cropped = cropped[:, crop_start:crop_start + max_cols]
        img_cols = max_cols
    else:
        extra_c = (c_start + img_cols) - max_cols
        if extra_c > 0:
            c_start -= extra_c
        if c_start < 0:
            c_start = 0

    canvas = np.full((max_rows, max_cols), 255, dtype=np.uint8)
    canvas[r_start:r_start + img_rows, c_start:c_start + img_cols] = cropped
    canvas[canvas > threshold] = 255
    inverted = np.bitwise_not(canvas)
    resized = _resize_gray(inverted, RESIZE_SIZE)
    return _crop_center(resized, INPUT_SIZE)
