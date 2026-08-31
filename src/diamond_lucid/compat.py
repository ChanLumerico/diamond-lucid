"""Corrections applied to ``lucid-dl==3.10.0``'s DIAMOND port.

Every item here was found by running the released CS:GO checkpoint against
ground truth that ships with it (``spawn/*/full_res.npy``) and comparing
against ``eloialonso/diamond`` (branch ``csgo``).  Each is a *behavioural*
difference -- the weights themselves load perfectly (all 573 tensors match
the checkpoint bit for bit), so nothing here is a loading problem.

The one that actually breaks the model
--------------------------------------
``_SelfAttention2d.forward`` takes its residual from the **raw** input::

    return x + self.out_proj(out)              # lucid 3.10.0

while the released implementation takes it from the **normalised** one::

    x = self.norm(x)                           # src/models/blocks.py
    ...
    return x + self.out_proj(y)

``out_proj`` is zero-initialised, so at init an attention block *is* a
group-norm: the trained weights depend on the residual stream being
renormalised wherever attention appears.  Keeping the raw residual leaves
activations at a scale the following blocks were never trained for.

Measured on the world-model denoiser (denoise a real frame corrupted at a
known sigma; higher is better)::

    sigma   noisy input   lucid 3.10.0   with this fix
    0.1       26.03 dB       15.94 dB       36.37 dB
    0.3       16.76 dB       10.24 dB       33.13 dB
    1.0        9.04 dB        6.62 dB       29.92 dB
    3.0        6.31 dB        6.05 dB       28.30 dB

Unpatched, the denoiser emits a near-constant field (:math:`F_\\theta`
mean pinned at ``-2.03`` for every noise level, against an ideal that
moves from ``+0.05`` to ``+0.20``) and is almost blind to its image
input.  Rollouts come out black.

Why the upsampler still looked *almost* fine
--------------------------------------------
It has attention at one resolution rather than two, and its output is
dominated by the low-resolution frame it is handed, so the same defect
only cost it a few dB rather than everything.  It is patched by the same
change.

The rest are handled in :mod:`diamond_lucid.engine`
---------------------------------------------------
Not monkey-patched, because they live in ``DIAMONDModel.imagine_frame`` /
``upsample_frame`` -- the engine reimplements that layer rather than
reaching into it:

1. **Channel order into ``conv_in``.**  lucid stacks
   ``[noised, history]``; the release stacks ``[history, noised]``
   (``torch.cat((obs, noisy_next_obs), dim=1)``).  The checkpoint agrees
   with the release -- per-input-channel weight norms of
   ``denoiser.conv_in`` are ``f0 0.436, f1 0.437, f2 0.520, f3 0.676``
   then ``noisy 2.365``: history first, oldest to newest, noised frame
   last and weighted most.

2. **Conditioning frames are not rescaled.**  The release divides them
   by ``sigma_data`` (``rescaled_obs = obs / self.cfg.sigma_data``);
   lucid passes them raw.

3. **No U-Net padding.**  The release pads to a multiple of
   ``2 ** (len(channels) - 1)`` and crops at the end (30 -> 32 here);
   lucid resizes each decoder stage to its skip instead.  Small effect
   once (1) and the attention fix are in, but it is a real difference.

4. **The action space is not 51 discrete actions.**  See
   :mod:`diamond_lucid.actions`.  ``imagine_frame`` takes ``(B, L)``
   int64 indices, which cannot express any action in the training data.

5. **``sigma_offset_noise`` is not folded into sigma.**  The release
   computes the preconditioners from
   ``sqrt(sigma**2 + sigma_offset_noise**2)``.

6. **No 8-bit quantisation between denoising steps.**  The release
   clamps to ``[-1, 1]`` and quantises to 8 bits after every step
   (``wrap_model_output``).  Without it, lucid's output leaves ``[-1, 1]``.

7. **``s_cond`` is ignored.**  The released CS:GO sampler noises the
   conditioning frames at ``s_cond=0.005`` and passes
   ``log(s_cond) / 4`` as the second noise embedding; lucid always
   passes zeros, which claims ``sigma_cond = 1``.

Also worth knowing, though not corrections:

* ``lucid-dl`` does not declare ``safetensors``, which
  ``diamond_csgo(pretrained=True)`` needs.
* ``lucid.nn.functional.interpolate`` documents ``"bicubic"`` and
  ``"area"`` but implements only ``nearest``/``nearest-exact``/
  ``bilinear``/``trilinear``.
* There is no seeding entry point in ``lucid``; use ``mlx.core.random.seed``.
"""

from __future__ import annotations

import lucid
from lucid.models.generative import diamond as DIAMOND

__all__ = ["apply_patches", "PATCHED"]

PATCHED = False


def _attention_forward(self, x):  # type: ignore[no-untyped-def]
    """``SelfAttention2d`` with the residual taken from ``norm(x)``.

    Mirrors ``src/models/blocks.py`` in ``eloialonso/diamond@csgo``.  The
    q/k/v split and the ``1/sqrt(head_dim)`` scale already agree with the
    release; only the residual source differs.
    """
    batch, channels = int(x.shape[0]), int(x.shape[1])
    height, width = int(x.shape[2]), int(x.shape[3])

    normed = self.norm(x)
    qkv = self.qkv_proj(normed)
    qkv = qkv.reshape(batch, 3, self.heads, channels // self.heads, height * width)
    query = qkv[:, 0].permute(0, 1, 3, 2)
    key = qkv[:, 1].permute(0, 1, 3, 2)
    value = qkv[:, 2].permute(0, 1, 3, 2)

    scale = float(channels // self.heads) ** -0.5
    scores = lucid.softmax(query @ key.permute(0, 1, 3, 2) * scale, dim=-1)
    out = (scores @ value).permute(0, 1, 3, 2).reshape(batch, channels, height, width)
    return normed + self.out_proj(out)


def apply_patches() -> None:
    """Patch lucid in place.  Idempotent; safe to call more than once."""
    global PATCHED
    if PATCHED:
        return
    DIAMOND._model._SelfAttention2d.forward = _attention_forward
    PATCHED = True
