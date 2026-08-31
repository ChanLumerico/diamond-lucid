"""Headless smoke test: load, roll out, check shapes and finiteness.

No window, no pygame -- this is the path for CI and for debugging the
engine without a display.  It also prints the observed value range of the
generated frames, which is the check the frame convention rests on.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

import lucid

from diamond_lucid import actions as A
from diamond_lucid import spawn
from diamond_lucid.engine import Rollout, build_model, seed_everything

__all__ = ["main"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--wm-steps", type=int, default=3)
    parser.add_argument("--up-steps", type=int, default=3)
    parser.add_argument("--device", default="metal")
    parser.add_argument("--spawn", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-upsample", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
        if not ok:
            failures.append(name)

    print(f"lucid {lucid.__version__}, metal available: {lucid.metal.is_available()}")

    print("\naction space")
    check("ACTION_DIM == 51", A.ACTION_DIM == 51)
    neutral = A.neutral()
    check(
        "neutral() has exactly 2 bits",
        int(neutral.sum()) == 2,
        f"indices {np.nonzero(neutral)[0].tolist()}",
    )
    point = spawn.load(args.spawn)
    recorded = point.next_actions
    bits = recorded.sum(-1)
    check(
        "recorded actions are multi-hot (>=2 bits)",
        bool(bits.min() >= 2),
        f"min {int(bits.min())} max {int(bits.max())}",
    )
    round_trip = all(np.array_equal(A.encode(A.decode(r)), r) for r in recorded)
    check(
        "encode(decode(a)) == a on released data",
        round_trip,
        f"{len(recorded)} actions",
    )

    print("\nspawn data")
    check("low_res  (4, 3, 30, 56) uint8", point.low_res.shape == (4, 3, 30, 56))
    check("full_res (4, 3, 150, 280) uint8", point.full_res.shape == (4, 3, 150, 280))

    print(f"\nloading model on {args.device} (compile={args.compile}) ...")
    model = build_model(args.device, compile=args.compile)
    total = sum(int(np.prod(p.shape)) for p in model.parameters())
    check("381,642,502 parameters", total == 381_642_502, f"{total:,}")
    check(
        "no agent (with_agent=False)",
        model.reward_end is None and model.actor_critic is None,
    )

    seed_everything(args.seed)
    rollout = Rollout(model, point, device=args.device)
    if args.compile:
        print(f"  warmup {rollout.warmup(upsample=not args.no_upsample):.2f}s")

    print(f"\nrolling out {args.steps} steps")
    lo_min, lo_max = np.inf, -np.inf
    with lucid.no_grad():
        for index in range(args.steps):
            low = rollout.step(recorded[index % len(recorded)], steps=args.wm_steps)
            array = low.numpy()
            lo_min, lo_max = min(lo_min, array.min()), max(lo_max, array.max())
            if low.shape != (1, 3, 30, 56):
                failures.append(f"low-res shape at step {index}")
            if not np.isfinite(array).all():
                failures.append(f"non-finite low-res at step {index}")
            if not args.no_upsample:
                full = rollout.upsample(steps=args.up_steps)
                farr = full.numpy()
                if full.shape != (1, 3, 150, 280):
                    failures.append(f"full-res shape at step {index}")
                if not np.isfinite(farr).all():
                    failures.append(f"non-finite full-res at step {index}")

    check("low-res shapes and finiteness", not any("low-res" in f for f in failures))
    if not args.no_upsample:
        check(
            "full-res shapes and finiteness", not any("full-res" in f for f in failures)
        )
    check(
        "output stays within [-1, 1]",
        lo_min >= -1.0 and lo_max <= 1.0,
        f"observed [{lo_min:.4f}, {lo_max:.4f}]",
    )

    print(
        f"\n{'PASS' if not failures else 'FAIL: ' + ', '.join(sorted(set(failures)))}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
