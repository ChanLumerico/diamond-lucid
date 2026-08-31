"""The rollout engine: EDM sampling for the CS:GO world model and upsampler.

This reimplements the layer above lucid's modules -- preconditioners,
conditioning, the Euler/Heun sampler -- because
``DIAMONDModel.imagine_frame`` / ``upsample_frame`` diverge from the
released implementation in ways that matter.  :mod:`diamond_lucid.compat`
lists them.  lucid still provides everything below that line: the U-Net,
the residual blocks, the weights, and Metal execution.

The two networks are deliberately kept apart.  The world model runs at
30x56 and the upsampler at 150x280 -- 25x the pixels -- and on an M4 Max
the upsampler costs roughly two thirds of a full step.  Anything that
wants to stay interactive drives :meth:`Rollout.step` and treats
:meth:`Rollout.upsample` as optional.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import lucid
import lucid.nn.functional as F
from lucid import Tensor

from diamond_lucid import compat
from diamond_lucid.actions import ACTION_DIM
from diamond_lucid.spawn import SpawnPoint

__all__ = [
    "SamplerConfig",
    "WORLD_MODEL_SAMPLER",
    "UPSAMPLER_SAMPLER",
    "Rollout",
    "build_model",
    "seed_everything",
]

SIGMA_DATA = 0.5
SIGMA_OFFSET_NOISE = 0.1


def seed_everything(seed: int) -> None:
    """Fix the sampler's randomness.

    ``lucid`` exposes no seeding entry point, so this goes through MLX,
    which is what actually draws the noise.
    """
    import mlx.core as mx

    mx.random.seed(seed)


@dataclass(frozen=True)
class SamplerConfig:
    """One EDM sampler's settings.

    Defaults are the released ``config/world_model_env/*.yaml``; the two
    module-level instances below are those files verbatim.

    Parameters
    ----------
    num_steps : int
        Denoising steps.
    sigma_min, sigma_max : float
        Ends of Karras et al.'s rho-schedule.  Note the upsampler stops
        at ``1.0``, not ``2e-3``.
    rho : float
        Schedule curvature.
    order : int
        ``1`` Euler, ``2`` Heun.
    s_churn, s_tmin, s_tmax, s_noise : float
        Stochasticity: how much noise is re-injected, and over which
        sigma band.  The world model uses none; the upsampler uses a lot.
    s_cond : float
        Noise level applied to the *conditioning frames*, and reported to
        the network as ``log(s_cond) / 4``.  ``0`` disables it.
    """

    num_steps: int
    sigma_min: float = 2e-3
    sigma_max: float = 5.0
    rho: float = 7.0
    order: int = 1
    s_churn: float = 0.0
    s_tmin: float = 0.0
    s_tmax: float = float("inf")
    s_noise: float = 1.0
    s_cond: float = 0.0

    def sigmas(self) -> np.ndarray:
        """The descending schedule, with an explicit ``0`` appended."""
        ramp = np.linspace(0.0, 1.0, self.num_steps)
        lo, hi = self.sigma_min ** (1 / self.rho), self.sigma_max ** (1 / self.rho)
        return np.concatenate([(hi + ramp * (lo - hi)) ** self.rho, [0.0]])


# config/world_model_env/higher_quality.yaml, verbatim.
WORLD_MODEL_SAMPLER = SamplerConfig(num_steps=3, s_cond=0.005)
UPSAMPLER_SAMPLER = SamplerConfig(
    num_steps=10, sigma_min=1.0, s_churn=10.0, s_tmin=1.0, s_tmax=5.0, s_noise=0.9
)


def build_model(device: str = "metal"):
    """Load the pretrained CS:GO world model with lucid's defects patched.

    Returns
    -------
    lucid.models.generative.diamond.DIAMONDModel
    """
    compat.apply_patches()
    from lucid.models import diamond_csgo

    return diamond_csgo(pretrained=True).eval().to(device)


def _preconditioners(sigma: float) -> tuple[float, float, float, float]:
    r"""EDM's scalings, with ``sigma_offset_noise`` folded in.

    The release computes them from
    :math:`\sqrt{\sigma^2 + \sigma_{\text{offset}}^2}`, which matters at
    the low-noise end of the schedule: at ``sigma = 2e-3`` the effective
    level is ``0.1``, not ``0.002``.

    Returns
    -------
    (float, float, float, float)
        ``c_in``, ``c_out``, ``c_skip``, ``c_noise``.
    """
    s = math.sqrt(sigma**2 + SIGMA_OFFSET_NOISE**2)
    c_skip = SIGMA_DATA**2 / (s**2 + SIGMA_DATA**2)
    return (
        1.0 / math.sqrt(s**2 + SIGMA_DATA**2),
        s * math.sqrt(c_skip),
        c_skip,
        math.log(s) / 4.0,
    )


def _scalar(value: float, device: str) -> Tensor:
    """A ``(1,)`` tensor, which is what the Fourier embedding wants."""
    return lucid.tensor(
        np.array([value], np.float32), dtype=lucid.float32, device=device
    )


def _inner(module, stacked: Tensor, cond: Tensor, num_down: int) -> Tensor:
    """``InnerModel.forward``: conv_in, pad, U-Net, crop, out.

    The padding is the release's: the U-Net halves ``num_down`` times, so
    the input is padded up to a multiple of ``2 ** num_down`` and cropped
    back afterwards.  lucid instead resizes each decoder stage to its
    skip, which lands on different pixel alignments than training used.
    """
    h = module.conv_in(stacked)
    height, width = int(h.shape[2]), int(h.shape[3])
    step = 2**num_down
    pad_h = math.ceil(height / step) * step - height
    pad_w = math.ceil(width / step) * step - width
    if pad_h or pad_w:
        h = F.pad(h, (0, pad_w, 0, pad_h))
    h = module.unet(h, cond)
    if pad_h or pad_w:
        h = h[..., :height, :width]
    return module.conv_out(module.act(module.norm_out(h)))


def _wrap(noised: Tensor, model_out: Tensor, c_skip: float, c_out: float) -> Tensor:
    """``wrap_model_output``: mix, clamp to ``[-1, 1]``, quantise to 8 bits.

    The quantisation is in the release and is not cosmetic -- it is what
    keeps an autoregressive rollout on the manifold of real 8-bit frames
    instead of letting it drift off into values no frame ever had.
    """
    denoised = c_skip * noised + c_out * model_out
    denoised = lucid.clip(denoised, -1.0, 1.0)
    return lucid.round((denoised + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0


class Rollout:
    """An episode in progress: buffers, stepping, and optional upsampling.

    Parameters
    ----------
    model : DIAMONDModel
        From :func:`build_model`.
    spawn : SpawnPoint
        Starting state; see :mod:`diamond_lucid.spawn`.
    device : str, default="metal"
    wm_sampler, up_sampler : SamplerConfig, optional
        Default to the released ``higher_quality`` settings.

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
        wm_sampler: SamplerConfig | None = None,
        up_sampler: SamplerConfig | None = None,
        compile: bool = False,
    ) -> None:
        self.model = model
        self.device = device
        self.wm_sampler = wm_sampler or WORLD_MODEL_SAMPLER
        self.up_sampler = up_sampler or UPSAMPLER_SAMPLER
        self.config = model.config
        self._num_down_wm = len(self.config.unet_channels) - 1
        assert self.config.upsampler_channels is not None
        self._num_down_up = len(self.config.upsampler_channels) - 1
        self.factor = self.config.upsampling_factor

        # Only F_theta is compiled -- a pure tensor-in/tensor-out callable.
        # Wrapping the model itself would be pointless: lucid.compile routes
        # __call__, and nothing in a rollout goes through forward().
        self.compiled = compile
        denoiser, upsampler = model.denoiser, model.upsampler
        wm_down, up_down = self._num_down_wm, self._num_down_up
        if compile:
            self._wm_net = lucid.compile(
                lambda stacked, cond: _inner(denoiser, stacked, cond, wm_down),
                dynamic=False,
            )
            self._up_net = lucid.compile(
                lambda stacked, cond: _inner(upsampler, stacked, cond, up_down),
                dynamic=False,
            )
        else:
            self._wm_net = lambda stacked, cond: _inner(
                denoiser, stacked, cond, wm_down
            )
            self._up_net = lambda stacked, cond: _inner(
                upsampler, stacked, cond, up_down
            )

        self.reset(spawn)

    # -- state ---------------------------------------------------------
    def reset(self, spawn: SpawnPoint) -> None:
        """Load a spawn point into the buffers."""
        self.spawn = spawn
        self.frames = self._u8(spawn.low_res)[None]  # (1, 4, 3, 30, 56)
        self.actions = lucid.tensor(
            spawn.actions[None].astype(np.float32),
            dtype=lucid.float32,
            device=self.device,
        )  # (1, 4, 51)
        self.full = self._u8(spawn.full_res[-1])[None]  # (1, 3, 150, 280)
        self.low = self.frames[:, -1]  # (1, 3, 30, 56)
        self.previous_stale = False
        self.steps_taken = 0

    def _u8(self, array: np.ndarray) -> Tensor:
        return lucid.tensor(
            np.asarray(array, np.float32) / 127.5 - 1.0,
            dtype=lucid.float32,
            device=self.device,
        )

    # -- the world model ----------------------------------------------
    def _denoise_wm(
        self, x: Tensor, sigma: float, history: Tensor, actions: Tensor, s_cond: float
    ) -> Tensor:
        c_in, c_out, c_skip, c_noise = _preconditioners(sigma)
        denoiser = self.model.denoiser

        # The action history enters as a multi-hot matrix product against
        # the embedding table, not as an index lookup -- see actions.py.
        embedded = (actions @ denoiser.action_embed.weight).reshape(1, -1)
        c_noise_cond = math.log(s_cond) / 4.0 if s_cond > 0 else 0.0
        cond = denoiser.cond_proj(
            denoiser.noise_emb(_scalar(c_noise, self.device))
            + denoiser.noise_cond_emb(_scalar(c_noise_cond, self.device))
            + embedded
        )
        obs = history / SIGMA_DATA
        stacked = lucid.cat([obs, x * c_in], dim=1)
        return _wrap(x, self._wm_net(stacked, cond), c_skip, c_out)

    def step(self, action: np.ndarray, *, steps: int | None = None) -> Tensor:
        """Imagine one low-resolution frame and advance the buffers.

        Parameters
        ----------
        action : numpy.ndarray
            ``(51,)`` multi-hot, from :func:`diamond_lucid.actions.encode`.
        steps : int or None, optional
            Override the denoising step count.

        Returns
        -------
        lucid.Tensor
            ``(1, 3, 30, 56)`` in ``[-1, 1]``.
        """
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"action must be ({ACTION_DIM},), got {action.shape}")

        cfg = self.wm_sampler
        if steps is not None and steps != cfg.num_steps:
            cfg = SamplerConfig(**{**cfg.__dict__, "num_steps": steps})

        # The action buffer's last slot is the action taken *now*, from
        # the last conditioning frame.  Roll, then overwrite the tail.
        act = lucid.tensor(
            action.reshape(1, 1, ACTION_DIM).astype(np.float32),
            dtype=lucid.float32,
            device=self.device,
        )
        actions = lucid.cat([self.actions[:, 1:], act], dim=1)

        history = self.frames.reshape(1, -1, *self.frames.shape[3:])
        low = self._sample(
            cfg,
            (1, 3, *self.frames.shape[3:]),
            lambda x, s, hist: self._denoise_wm(x, s, hist, actions, cfg.s_cond),
            history,
        )

        self.frames = lucid.cat([self.frames[:, 1:], low[:, None]], dim=1)
        self.actions = actions
        self.low = low
        self.steps_taken += 1
        return low

    def invalidate_previous(self) -> None:
        """Declare the stored full-resolution frame no longer adjacent.

        The upsampler conditions on the previous full-resolution frame to
        stay temporally stable.  If it has been switched off for a while,
        that frame is many steps old and conditioning on it would ask for
        consistency with a moment that no longer exists.  After this call
        the next :meth:`upsample` treats the frame as its own first, which
        is what the release does at the start of a rollout.
        """
        self.previous_stale = True

    # -- the upsampler -------------------------------------------------
    def _denoise_up(self, x: Tensor, sigma: float, conditioning: Tensor) -> Tensor:
        c_in, c_out, c_skip, c_noise = _preconditioners(sigma)
        upsampler = self.model.upsampler
        cond = upsampler.cond_proj(
            upsampler.noise_emb(_scalar(c_noise, self.device))
            + upsampler.noise_cond_emb(_scalar(0.0, self.device))
        )
        stacked = lucid.cat([conditioning / SIGMA_DATA, x * c_in], dim=1)
        return _wrap(x, self._up_net(stacked, cond), c_skip, c_out)

    def upsample(
        self,
        low: Tensor | None = None,
        *,
        steps: int | None = None,
        interp: str = "bilinear",
    ) -> Tensor:
        """Sharpen a low-resolution frame to ``150x280``.

        Parameters
        ----------
        low : lucid.Tensor or None, optional
            Defaults to the frame the last :meth:`step` produced.
        steps : int or None, optional
            Override the denoising step count.
        interp : str, default="bilinear"
            How the low-resolution frame is scaled up before it becomes
            conditioning.  The release uses ``"bicubic"``, which
            ``lucid.nn.functional.interpolate`` documents but does not
            implement; ``"bilinear"`` is the closest available.

        Returns
        -------
        lucid.Tensor
            ``(1, 3, 150, 280)`` in ``[-1, 1]``.  Also stored as
            ``self.full`` so the next call conditions on it.
        """
        low = self.low if low is None else low
        cfg = self.up_sampler
        if steps is not None and steps != cfg.num_steps:
            cfg = SamplerConfig(**{**cfg.__dict__, "num_steps": steps})

        size = (int(low.shape[2]) * self.factor, int(low.shape[3]) * self.factor)
        scaled = F.interpolate(low, size=size, mode=interp)
        if self.previous_stale:
            # No adjacent predecessor: the frame's own upscaling stands in,
            # which is what the conditioning expects rather than a frame
            # from an unrelated moment.
            self.full = scaled
            self.previous_stale = False
        # [previous full-resolution frame, this frame scaled up]; the
        # noised frame is appended by _denoise_up.
        conditioning = lucid.cat([self.full, scaled], dim=1)

        full = self._sample(
            cfg, (1, 3, *size), lambda x, s, c: self._denoise_up(x, s, c), conditioning
        )
        self.full = full
        return full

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
        import time

        from diamond_lucid.actions import neutral

        start = time.perf_counter()
        state = (self.frames, self.actions, self.full, self.low, self.steps_taken)
        with lucid.no_grad():
            lucid.eval(self.step(neutral()))
            if upsample:
                lucid.eval(self.upsample())
        self.frames, self.actions, self.full, self.low, self.steps_taken = state
        return time.perf_counter() - start

    # -- the sampler ---------------------------------------------------
    def _sample(
        self, cfg: SamplerConfig, shape, denoise, conditioning: Tensor
    ) -> Tensor:
        """Karras et al.'s stochastic sampler, as the release runs it.

        Two details are the release's rather than EDM's, and both are
        reproduced deliberately: the walk starts from *unit-variance*
        noise (not ``randn * sigma_max``), and the denoiser is queried at
        ``sigma`` while the derivative is divided by ``sigma_hat``.
        """
        sigmas = cfg.sigmas()
        churn = min(cfg.s_churn / max(len(sigmas) - 1, 1), math.sqrt(2.0) - 1.0)
        x = lucid.randn(shape, device=self.device)

        for index in range(len(sigmas) - 1):
            sigma, next_sigma = float(sigmas[index]), float(sigmas[index + 1])
            gamma = churn if cfg.s_tmin <= sigma <= cfg.s_tmax else 0.0
            sigma_hat = sigma * (gamma + 1.0)
            if gamma > 0:
                extra = math.sqrt(max(sigma_hat**2 - sigma**2, 0.0))
                x = x + lucid.randn(shape, device=self.device) * (cfg.s_noise * extra)
            if cfg.s_cond > 0:
                conditioning = (
                    conditioning
                    + lucid.randn(conditioning.shape, device=self.device) * cfg.s_cond
                )

            denoised = denoise(x, sigma, conditioning)
            deriv = (x - denoised) / sigma_hat
            dt = next_sigma - sigma_hat

            if cfg.order == 1 or next_sigma == 0:
                x = x + deriv * dt
            else:
                x2 = x + deriv * dt
                deriv2 = (x2 - denoise(x2, next_sigma, conditioning)) / next_sigma
                x = x + (deriv + deriv2) * 0.5 * dt
        return x
