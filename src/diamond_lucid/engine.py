"""Rollout buffers over lucid's own CS:GO sampler.

There is no reimplementation here.  ``lucid-dl>=3.10.2`` samples correctly,
so this module only does what the model does not: keep the four-frame /
four-action history, keep the previous full-resolution frame the upsampler
conditions on, and decide when to pay for full resolution.

The two networks are deliberately kept apart.  The world model runs at
30x56 and the upsampler at 150x280 -- 25x the pixels -- and on an M4 Max
the upsampler is the larger half of a full step.  Anything that wants to
stay interactive drives :meth:`Rollout.step` and treats
:meth:`Rollout.upsample` as optional.
"""

from __future__ import annotations

import time

import numpy as np

import lucid
import lucid.nn as nn
from lucid import Tensor

from diamond_lucid.actions import ACTION_DIM, neutral
from diamond_lucid.spawn import SpawnPoint

__all__ = [
    "Rollout",
    "build_model",
    "seed_everything",
    "COND_SIGMA",
    "WM_STEPS",
    "UP_STEPS",
]

# From the released ``config/world_model_env/higher_quality.yaml``: the
# CS:GO world model noises its conditioning frames at this level and tells
# the network so.  ``imagine_frame`` takes it directly.
COND_SIGMA = 0.005
WM_STEPS = 3
UP_STEPS = 3


def seed_everything(seed: int) -> None:
    """Fix the sampler's randomness.

    ``lucid`` exposes no seeding entry point, so this goes through MLX,
    which is what actually draws the noise.
    """
    import mlx.core as mx

    mx.random.seed(seed)


class _Compiled(nn.Module):
    """Route a sub-module's forward through :func:`lucid.compile`.

    ``CompiledModule`` is not an ``nn.Module``, so assigning one directly
    onto ``model.denoiser`` drops that network out of the module tree and
    ``model.parameters()`` silently under-reports (measured: 17.8M -> 8.7M
    on a small build).  Holding the original as a child keeps the tree
    intact; ``conditioning`` is forwarded because ``DIAMONDModel.denoise``
    calls it alongside the forward pass.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        self._compiled = lucid.compile(module, dynamic=False)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        return self._compiled(x, cond)

    def conditioning(self, *args, **kwargs):
        return self.module.conditioning(*args, **kwargs)


def build_model(device: str = "metal", *, compile: bool = False):
    """Load the pretrained CS:GO world model.

    Parameters
    ----------
    device : str, default="metal"
    compile : bool, default=False
        Wrap the two inner networks with :func:`lucid.compile`.

        Only the U-Nets are compiled, not the model: ``lucid.compile``
        routes ``__call__``, and a rollout never goes through
        ``DIAMONDModel.forward`` -- it goes through ``imagine_frame`` /
        ``upsample_frame``, which call the sub-modules.  Wrapping those
        captures the part worth capturing and leaves the sampling maths in
        Python; the wrapper still delegates ``conditioning``.

    Returns
    -------
    lucid.models.generative.diamond.DIAMONDModel
    """
    from lucid.models import diamond_csgo

    model = diamond_csgo(pretrained=True).eval().to(device)
    if compile:
        model.denoiser = _Compiled(model.denoiser)
        model.upsampler = _Compiled(model.upsampler)
    return model


class Rollout:
    """An episode in progress: history buffers, stepping, optional upsampling.

    Parameters
    ----------
    model : DIAMONDModel
        From :func:`build_model`.
    spawn : SpawnPoint
        Starting state; see :mod:`diamond_lucid.spawn`.
    device : str, default="metal"
    cond_sigma : float, default=0.005
        Passed to ``imagine_frame``; see :data:`COND_SIGMA`.

    Notes
    -----
    ``step`` and ``upsample`` are separate calls on purpose: the caller
    decides how often to pay for full resolution.  ``upsample`` reads the
    frame ``step`` produced and the previous full-resolution frame, and
    keeps the latter itself -- feeding it back is what makes the
    sharpening temporally stable rather than flickering per frame.
    """

    def __init__(
        self,
        model,
        spawn: SpawnPoint,
        *,
        device: str = "metal",
        cond_sigma: float = COND_SIGMA,
    ) -> None:
        self.model = model
        self.device = device
        self.cond_sigma = cond_sigma
        self.config = model.config
        self.reset(spawn)

    # -- state ---------------------------------------------------------
    def reset(self, spawn: SpawnPoint) -> None:
        """Load a spawn point into the buffers."""
        self.spawn = spawn
        self.frames = self._to_model(spawn.low_res)[None]  # (1, 4, 3, 30, 56)
        self.actions = lucid.tensor(
            spawn.actions[None].astype(np.float32),
            dtype=lucid.float32,
            device=self.device,
        )  # (1, 4, 51) multi-hot
        self.full = self._to_model(spawn.full_res[-1])[None]  # (1, 3, 150, 280)
        self.low = self.frames[:, -1]  # (1, 3, 30, 56)
        self.previous_stale = False
        self.steps_taken = 0

    def _to_model(self, array: np.ndarray) -> Tensor:
        return lucid.tensor(
            np.asarray(array, np.float32) / 127.5 - 1.0,
            dtype=lucid.float32,
            device=self.device,
        )

    def invalidate_previous(self) -> None:
        """Declare the stored full-resolution frame no longer adjacent.

        The upsampler conditions on the previous full-resolution frame to
        stay temporally stable.  If it has been switched off for a while,
        that frame is many steps old and conditioning on it would ask for
        consistency with a moment that no longer exists.  After this call
        the next :meth:`upsample` passes ``previous=None``, which is what
        the model already does for the first frame of a rollout.
        """
        self.previous_stale = True

    # -- stepping ------------------------------------------------------
    def step(self, action: np.ndarray, *, steps: int = WM_STEPS) -> Tensor:
        """Imagine one low-resolution frame and advance the buffers.

        Parameters
        ----------
        action : numpy.ndarray
            ``(51,)`` multi-hot, from :func:`diamond_lucid.actions.encode`.
        steps : int, default=3
            Denoising steps.

        Returns
        -------
        lucid.Tensor
            ``(1, 3, 30, 56)`` in ``[-1, 1]``.
        """
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"action must be ({ACTION_DIM},), got {action.shape}")

        # The buffer's last slot is the action taken *now*, from the last
        # conditioning frame.  Roll, then overwrite the tail.
        latest = lucid.tensor(
            action.reshape(1, 1, ACTION_DIM).astype(np.float32),
            dtype=lucid.float32,
            device=self.device,
        )
        self.actions = lucid.cat([self.actions[:, 1:], latest], dim=1)

        low = self.model.imagine_frame(
            self.frames, self.actions, steps=steps, cond_sigma=self.cond_sigma
        )
        self.frames = lucid.cat([self.frames[:, 1:], low[:, None]], dim=1)
        self.low = low
        self.steps_taken += 1
        return low

    def upsample(self, low: Tensor | None = None, *, steps: int = UP_STEPS) -> Tensor:
        """Sharpen a low-resolution frame to ``150x280``.

        Parameters
        ----------
        low : lucid.Tensor or None, optional
            Defaults to the frame the last :meth:`step` produced.
        steps : int, default=3
            Denoising steps.

        Returns
        -------
        lucid.Tensor
            ``(1, 3, 150, 280)`` in ``[-1, 1]``.  Also stored as
            ``self.full`` so the next call conditions on it.
        """
        low = self.low if low is None else low
        previous = None if self.previous_stale else self.full
        self.previous_stale = False
        self.full = self.model.upsample_frame(low, previous, steps=steps)
        return self.full

    def warmup(self, *, upsample: bool = True) -> float:
        """Run one throwaway step so compilation happens before the GUI opens.

        Compiling costs roughly half a second per network on an M4 Max, and
        it happens on first call -- which would otherwise be the first frame
        the player sees.

        Returns
        -------
        float
            Seconds spent.
        """
        start = time.perf_counter()
        state = (
            self.frames,
            self.actions,
            self.full,
            self.low,
            self.previous_stale,
            self.steps_taken,
        )
        with lucid.no_grad():
            lucid.eval(self.step(neutral()))
            if upsample:
                lucid.eval(self.upsample())
        (
            self.frames,
            self.actions,
            self.full,
            self.low,
            self.previous_stale,
            self.steps_taken,
        ) = state
        return time.perf_counter() - start
