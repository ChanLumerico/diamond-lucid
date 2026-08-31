"""Play the DIAMOND CS:GO diffusion world model on Apple Silicon, via Lucid.

The released checkpoint (``eloialonso/diamond``, CS:GO) run through
``lucid-dl``'s port.  ``lucid-dl>=3.10.2`` samples it correctly, so this
package is buffers, an action space, and a front end -- no reimplementation
of the model or its sampler.

Typical use::

    from diamond_lucid import actions, spawn
    from diamond_lucid.engine import build_model, Rollout, seed_everything

    model = build_model("metal", compile=True)
    seed_everything(0)
    rollout = Rollout(model, spawn.load(0))
    rollout.warmup()

    low = rollout.step(actions.encode(actions.CSGOAction(keys=["w"])))
    full = rollout.upsample()
"""

from diamond_lucid import actions, frames, spawn

__version__ = "0.1.0"
__all__ = ["actions", "frames", "spawn", "__version__"]
