"""Record a whole play session and encode it when the window closes.

Frames are streamed to a raw file as they are produced rather than kept in
memory: a session is unbounded in length, and at 150x280 RGB each frame is
126 KB, so a long one would otherwise grow into gigabytes.  Writing them
out costs ~3 MB/s at 25 fps, which is nothing next to the model.

The frame rate is not known until the session ends -- it depends on the
denoising steps and whether the upsampler was on, and the player can change
both mid-session -- so timestamps are collected and the encode uses the
measured mean.  That makes the clip play back at the speed it was generated.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

__all__ = ["SessionRecorder"]

# 150x280 is the upsampled frame; the low-resolution one is exactly a fifth
# of it, so a 5x nearest expansion lands on the same grid with no resampling.
FULL_SHAPE = (150, 280)


class SessionRecorder:
    """Stream frames to disk, then encode.

    Parameters
    ----------
    out_dir : pathlib.Path
        Where the finished clip goes.  Created if absent.
    scale : int, default=3
        Nearest-neighbour magnification applied at encode time, so the clip
        matches what was on screen instead of being a 280x150 postage stamp.
    crf : int, default=18
        libx264 quality; lower is better.

    Notes
    -----
    Frames of either resolution may be handed in -- toggling the upsampler
    changes the shape mid-session -- and both are normalised to
    :data:`FULL_SHAPE` so the video has one constant size.
    """

    def __init__(self, out_dir: Path, *, scale: int = 3, crf: int = 18) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.scale = scale
        self.crf = crf
        self.stamp = time.strftime("%Y%m%d-%H%M%S")
        self._raw_path = self.out_dir / f".session_{self.stamp}.raw"
        self._handle = open(self._raw_path, "wb")
        self._times: list[float] = []
        self.frames = 0

    def add(self, frame_hwc: np.ndarray) -> None:
        """Append one displayed frame, ``(H, W, 3)`` uint8."""
        height, width = frame_hwc.shape[:2]
        if (height, width) != FULL_SHAPE:
            factor_h, factor_w = FULL_SHAPE[0] // height, FULL_SHAPE[1] // width
            if factor_h * height != FULL_SHAPE[0] or factor_w * width != FULL_SHAPE[1]:
                raise ValueError(f"cannot expand {(height, width)} to {FULL_SHAPE}")
            frame_hwc = np.kron(frame_hwc, np.ones((factor_h, factor_w, 1), np.uint8))
        self._handle.write(np.ascontiguousarray(frame_hwc, dtype=np.uint8).tobytes())
        self._times.append(time.perf_counter())
        self.frames += 1

    @property
    def fps(self) -> float:
        """Mean frames per second observed so far."""
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0

    def finish(self) -> Path | None:
        """Close the stream and encode.

        Returns
        -------
        pathlib.Path or None
            The clip, or ``None`` if nothing was recorded.  Falls back to a
            PNG sequence when ffmpeg is unavailable.
        """
        self._handle.close()
        if self.frames == 0:
            self._raw_path.unlink(missing_ok=True)
            return None

        rate = self.fps or 10.0
        height, width = FULL_SHAPE
        target = self.out_dir / f"session_{self.stamp}.mp4"

        if shutil.which("ffmpeg") is None:
            return self._to_pngs()

        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{rate:.4f}",
            "-i", str(self._raw_path),
            "-vf", f"scale=iw*{self.scale}:ih*{self.scale}:flags=neighbor",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(self.crf),
            "-pix_fmt", "yuv420p", str(target),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True)
        except (subprocess.CalledProcessError, OSError) as error:
            detail = getattr(error, "stderr", b"")
            print(f"ffmpeg failed ({detail[-200:]!r}); writing PNGs instead")
            return self._to_pngs()

        self._raw_path.unlink(missing_ok=True)
        return target

    def _to_pngs(self) -> Path:
        """Fallback: expand the raw stream into a directory of PNGs."""
        from PIL import Image

        height, width = FULL_SHAPE
        target = self.out_dir / f"session_{self.stamp}"
        target.mkdir(parents=True, exist_ok=True)
        data = np.fromfile(self._raw_path, dtype=np.uint8)
        data = data.reshape(-1, height, width, 3)
        for index, frame in enumerate(data):
            Image.fromarray(frame).save(target / f"{index:06d}.png")
        self._raw_path.unlink(missing_ok=True)
        return target
