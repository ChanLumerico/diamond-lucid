"""Pixel conventions, in one place.

The released data is ``uint8`` in ``[0, 255]`` and the model works in
``[-1, 1]``.  The Lucid weight entry advertises the same thing as an
``ImageClassification`` preset (``mean=std=0.5``, i.e. ``x/255`` then
``(x - 0.5) / 0.5``), which composes to ``x / 127.5 - 1``.

That is what the *inputs* want.  What the denoiser *emits* is a
different question -- an EDM sampler's last Euler step lands wherever it
lands, and nothing clamps it -- so :func:`to_uint8` clips rather than
assuming the range holds.  ``scripts/check_range.py`` measures the
actual output distribution; see the README for what it found.
"""

from __future__ import annotations

import numpy as np

import lucid
from lucid import Tensor

__all__ = ["to_model", "to_uint8", "to_display", "SCALE"]

SCALE = 127.5


def to_model(frames_u8: np.ndarray, device: str = "metal") -> Tensor:
    """``uint8`` array -> ``[-1, 1]`` float32 Lucid tensor on ``device``.

    Parameters
    ----------
    frames_u8 : numpy.ndarray
        Any shape, ``uint8``.
    device : str, default="metal"

    Returns
    -------
    lucid.Tensor
        Same shape, float32, in ``[-1, 1]``.
    """
    array = np.asarray(frames_u8, dtype=np.float32) / SCALE - 1.0
    return lucid.tensor(array, dtype=lucid.float32, device=device)


def to_uint8(frame: Tensor | np.ndarray) -> np.ndarray:
    """``[-1, 1]`` tensor -> ``uint8``, clipping whatever fell outside.

    Returns
    -------
    numpy.ndarray
        Same shape, ``uint8``.
    """
    array = frame.numpy() if isinstance(frame, Tensor) else np.asarray(frame)
    return np.clip((array + 1.0) * SCALE, 0, 255).astype(np.uint8)


def to_display(frame: Tensor | np.ndarray) -> np.ndarray:
    """``(C, H, W)`` or ``(1, C, H, W)`` in ``[-1, 1]`` -> ``(H, W, 3)`` uint8.

    The transpose a blitter wants, done once here so no caller has to
    remember which way round it goes.
    """
    array = to_uint8(frame)
    if array.ndim == 4:
        array = array[0]
    return np.transpose(array, (1, 2, 0))
