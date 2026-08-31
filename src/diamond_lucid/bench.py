"""Timing for the two networks, separately and together.

MLX is lazy.  A call that "returns a frame" has usually only built a
graph, so timing it without forcing evaluation measures graph
construction and nothing else -- and the work then lands at whatever
later point something reads the tensor, which makes a naive frame loop
look fast and stutter anyway.  Every measurement here calls
``lucid.eval`` before stopping the clock.
"""

from __future__ import annotations

import argparse
import time

import lucid

from diamond_lucid import actions as A
from diamond_lucid import spawn
from diamond_lucid.engine import Rollout, build_model, seed_everything

__all__ = ["main"]


def _time(fn, repeat: int, warmup: int) -> tuple[float, float]:
    """Return ``(mean_ms, stdev_ms)``, forcing evaluation each iteration."""
    for _ in range(warmup):
        lucid.eval(fn())
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        lucid.eval(fn())
        samples.append((time.perf_counter() - start) * 1000.0)
    mean = sum(samples) / len(samples)
    var = sum((s - mean) ** 2 for s in samples) / max(len(samples) - 1, 1)
    return mean, var**0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", default="metal")
    parser.add_argument("--wm-steps", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--up-steps", type=int, nargs="+", default=[1, 3, 10])
    parser.add_argument(
        "--compile", action="store_true", help="compile F_theta with lucid.compile"
    )
    args = parser.parse_args()

    print(f"loading model on {args.device} ...")
    model = build_model(args.device, compile=args.compile)
    seed_everything(0)
    rollout = Rollout(model, spawn.load(0), device=args.device)
    if args.compile:
        print(f"warmup (compiles both networks): {rollout.warmup():.2f}s")
    neutral = A.neutral()

    mode = "lucid.compile" if args.compile else "eager"
    print(
        f"\nbatch 1, {args.device}, {mode}, {args.repeat} reps after {args.warmup} warmup\n"
    )
    print(f"{'stage':34s} {'ms':>9} {'+/-':>7} {'fps':>8}")
    print("-" * 62)

    with lucid.no_grad():
        wm = {}
        for steps in args.wm_steps:
            mean, sd = _time(
                lambda s=steps: rollout.step(neutral, steps=s), args.repeat, args.warmup
            )
            wm[steps] = mean
            print(
                f"{'imagine_frame 30x56, ' + str(steps) + ' step':34s} {mean:9.1f} {sd:7.1f} {1000/mean:8.2f}"
            )

        up = {}
        for steps in args.up_steps:
            mean, sd = _time(
                lambda s=steps: rollout.upsample(steps=s), args.repeat, args.warmup
            )
            up[steps] = mean
            print(
                f"{'upsample_frame ->150x280, ' + str(steps) + ' st':34s} {mean:9.1f} {sd:7.1f} {1000/mean:8.2f}"
            )

        print("-" * 62)
        for w in args.wm_steps:
            print(
                f"{'low-res only (' + str(w) + ' step)':34s} {wm[w]:9.1f} {'':7s} {1000/wm[w]:8.2f}"
            )
        for w in args.wm_steps:
            for u in args.up_steps:
                total = wm[w] + up[u]
                print(
                    f"{f'full: wm {w} + up {u}':34s} {total:9.1f} {'':7s} {1000/total:8.2f}"
                )


if __name__ == "__main__":
    main()
