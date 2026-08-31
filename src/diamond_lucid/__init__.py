"""Play the DIAMOND CS:GO diffusion world model on Apple Silicon, via Lucid.

The released checkpoint (``eloialonso/diamond``, CS:GO) run through
``lucid-dl``'s port, with the port's defects corrected -- see
:mod:`diamond_lucid.compat` for what and why, all of it measured against
ground truth that ships with the checkpoint.

Typical use::

    from diamond_lucid import actions, spawn
    from diamond_lucid.engine import build_model, Rollout, seed_everything

    model = build_model("metal")
    seed_everything(0)
    rollout = Rollout(model, spawn.load(0), compile=True)
    rollout.warmup()

    low = rollout.step(actions.encode(actions.CSGOAction(keys=["w"])))
    full = rollout.upsample()
"""

from diamond_lucid import actions, compat, frames, spawn

__version__ = "0.1.0"
__all__ = ["actions", "compat", "frames", "spawn", "__version__"]
