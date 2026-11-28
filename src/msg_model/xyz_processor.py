"""XYZ point maps through exactly the same geometric transform as Molmo2's RGB preprocessing.

Mirrors ``image_to_patches_and_grids`` of ``image_processing_molmo2.py`` (Molmo2-4B, revision
042abfa7) index for index: the global resize, the tiling, the resize before cropping, the crop
windows and the patch layout. Two differences, both intended (training design §3.2):

- nearest-neighbour resampling, so foreground and background depths are never blended at
  object edges;
- no clipping and no mean/std normalization: the values stay metric.

Output: ``[n_crops, 729, 14 * 14 * 4]`` float32 with channels (X, Y, Z, valid) per pixel, in
the same patch layout as ``pixel_values``. Numpy only.
"""

from __future__ import annotations

import numpy as np

BASE_SIZE = (378, 378)
PATCH_SIZE = 14
MAX_CROPS = 8
OVERLAP_MARGINS = (4, 4)
XYZ_CHANNELS = 4  # X, Y, Z, valid
XYZ_PATCH_DIM = PATCH_SIZE * PATCH_SIZE * XYZ_CHANNELS  # 784
RGB_PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3  # 588


def select_tiling(h: int, w: int, patch_size: int, max_num_crops: int) -> np.ndarray:
    """Same choice as the official ``select_tiling`` (float32 arithmetic included)."""
    tilings = [(i, j) for i in range(1, max_num_crops + 1) for j in range(1, max_num_crops + 1) if i * j <= max_num_crops]
    tilings.sort(key=lambda x: (x[0] * x[1], x[0]))
    candidates = np.array(tilings, dtype=np.int32)
    resolutions = candidates * patch_size
    original = np.stack([h, w], dtype=np.float32)
    with np.errstate(divide="ignore"):
        required = np.min(resolutions.astype(np.float32) / original, axis=-1)
    if np.all(required < 1):
        ix = int(np.argmax(required))
    else:
        ix = int(np.argmin(np.where(required < 1.0, 10e9, required)))
    return candidates[ix]


def resize_nearest(arr: np.ndarray, out_hw) -> np.ndarray:
    """Nearest-neighbour resize of (H, W, C) on the sampling grid of a bilinear resize without
    corner alignment: output pixel i looks at source coordinate (i + 0.5) * scale - 0.5."""
    h, w = arr.shape[:2]
    oh, ow = int(out_hw[0]), int(out_hw[1])
    ys = np.minimum(np.floor((np.arange(oh) + 0.5) * (h / oh)).astype(np.int64), h - 1)
    xs = np.minimum(np.floor((np.arange(ow) + 0.5) * (w / ow)).astype(np.int64), w - 1)
    return arr[ys[:, None], xs[None, :]]


def pixels_to_patches(array: np.ndarray, patch_size: int) -> np.ndarray:
    """[n, h, w, c] -> [n, n_patches, patch_size * patch_size * c], as ``batch_pixels_to_patches``."""
    n, h, w, c = array.shape
    hp, wp = h // patch_size, w // patch_size
    array = array.reshape(n, hp, patch_size, wp, patch_size, c).transpose(0, 1, 3, 2, 4, 5)
    return array.reshape(n, hp * wp, patch_size * patch_size * c)


def crop_layout(height: int, width: int, max_crops: int = MAX_CROPS, overlap_margins=OVERLAP_MARGINS,
                base_size=BASE_SIZE, patch_size: int = PATCH_SIZE):
    """(tiling, resized (h, w) the crops are cut from, crop window step in pixels)."""
    left, right = overlap_margins
    margin_px = patch_size * (left + right)
    window = (base_size[0] // patch_size - (left + right)) * patch_size
    tiling = select_tiling(height - margin_px, width - margin_px, window, max_crops)
    return tiling, (int(tiling[0]) * window + margin_px, int(tiling[1]) * window + margin_px), window


def map_to_crops(arr: np.ndarray, max_crops: int = MAX_CROPS, overlap_margins=OVERLAP_MARGINS,
                 base_size=BASE_SIZE, patch_size: int = PATCH_SIZE) -> np.ndarray:
    """(H, W, C) -> [1 + n_crops, base, base, C]: the global view first, then the overlapping
    crops in the official order (row by row)."""
    crop = base_size[0]
    tiling, resized_hw, window = crop_layout(arr.shape[0], arr.shape[1], max_crops, overlap_margins, base_size, patch_size)
    src = resize_nearest(arr, resized_hw)
    crops = [resize_nearest(arr, base_size)]
    for i in range(int(tiling[0])):
        for j in range(int(tiling[1])):
            y0, x0 = i * window, j * window
            crops.append(src[y0 : y0 + crop, x0 : x0 + crop])
    return np.stack(crops, axis=0)


def xyz_to_patches(xyz: np.ndarray, valid: np.ndarray, max_crops: int = MAX_CROPS, overlap_margins=OVERLAP_MARGINS,
                   base_size=BASE_SIZE, patch_size: int = PATCH_SIZE) -> np.ndarray:
    """Point map (H, W, 3) in metres and validity (H, W) -> [n_crops, 729, 784] float32.

    Invalid pixels carry XYZ = 0 and valid = 0.
    """
    valid = np.asarray(valid, dtype=bool)
    stacked = np.concatenate([np.where(valid[..., None], xyz, 0.0), valid[..., None]], axis=-1).astype(np.float32)
    crops = map_to_crops(stacked, max_crops, overlap_margins, base_size, patch_size)
    return pixels_to_patches(crops, patch_size)


def depth_to_xyz_patches(depth_m: np.ndarray, K: np.ndarray, **kwargs) -> np.ndarray:
    """Z-depth (H, W) in metres (0 = invalid) and K -> XYZ patches. X = Z K^-1 (u, v, 1)."""
    depth_m = np.asarray(depth_m, dtype=np.float64)
    h, w = depth_m.shape
    valid = np.isfinite(depth_m) & (depth_m > 0)
    z = np.where(valid, depth_m, 0.0)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return xyz_to_patches(np.stack([x, y, z], axis=-1), valid, **kwargs)
