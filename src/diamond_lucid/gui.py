"""Play the CS:GO world model with a keyboard and mouse.

pygame, not a browser.  Three reasons: it hands over raw relative mouse
deltas (``get_rel`` under a grab), which is the whole input axis of an
FPS and the thing a canvas in a browser tab makes awkward; it adds no
encode/transport latency to a loop that already has 40 ms of budget per
frame; and the released implementation is a pygame app too, so the key
names in :mod:`diamond_lucid.actions` map across without a translation
layer.  The cost is that it only runs locally.

The loop deliberately separates the two networks.  On an M4 Max the
world model is ~41 ms at 3 denoising steps and the upsampler ~64 ms at
3 -- so running both every frame roughly halves the rate.  The upsampler
is therefore a toggle, and when it is off the low-resolution frame is
scaled up for display instead.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import lucid

from diamond_lucid import actions as A
from diamond_lucid import spawn
from diamond_lucid.engine import Rollout, build_model, seed_everything
from diamond_lucid.frames import to_display
from diamond_lucid.recorder import SessionRecorder

__all__ = ["main"]

# Physical key -> action slot name, matching keymap.py in the release.
_HELD_KEYS = {
    "w": "w",
    "a": "a",
    "s": "s",
    "d": "d",
    "space": "space",
    "left ctrl": "left ctrl",
    "left shift": "left shift",
    "1": "1",
    "2": "2",
    "3": "3",
    "r": "r",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
}

_HELP = [
    "WASD move   SPACE jump   LCTRL crouch   LSHIFT walk",
    "1/2/3 weapon   R reload   mouse look   LMB/RMB fire/scope",
    "arrows override mouse look",
    "",
    "TAB  upsampler on/off        P    pause",
    "[ ]  world-model steps       - =  upsampler steps",
    "F1-F7 spawn point            N    reset current spawn",
    "S+F9 reseed                  F10  dump frame",
    "ESC  release mouse / quit    (session records automatically)",
]


def _surface(frame_hwc: np.ndarray, pygame):
    """``(H, W, 3)`` uint8 -> a pygame surface (pygame wants W, H)."""
    return pygame.surfarray.make_surface(np.transpose(frame_hwc, (1, 0, 2)))


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="diamond-lucid", description="Play the DIAMOND CS:GO world model."
    )
    parser.add_argument("--device", default="metal")
    parser.add_argument("--spawn", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scale", type=int, default=3, help="window scale over 150x280"
    )
    parser.add_argument("--wm-steps", type=int, default=3)
    parser.add_argument("--up-steps", type=int, default=3)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--upsample", action="store_true", default=True)
    parser.add_argument("--no-upsample", dest="upsample", action="store_false")
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where clips and screenshots go (default: ./out, "
        "or ~/diamond-lucid/out when run from outside a writable cwd)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        default=True,
        help="record the whole session and encode it on exit (default)",
    )
    parser.add_argument("--no-record", dest="record", action="store_false")
    parser.add_argument(
        "--video-scale",
        type=int,
        default=None,
        help="clip magnification; defaults to --scale",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="exit after N frames; for headless testing",
    )
    args = parser.parse_args()

    # Resolved up front and always absolute: the command is on PATH, so it
    # gets run from arbitrary directories, and a relative "out" would
    # scatter clips wherever the shell happened to be.
    args.out = (args.out or Path.cwd() / "out").expanduser().resolve()

    import pygame

    print(f"loading model on {args.device} ...")
    model = build_model(args.device, compile=not args.no_compile)
    seed_everything(args.seed)
    rollout = Rollout(model, spawn.load(args.spawn), device=args.device)
    if not args.no_compile:
        print("compiling (warmup) ...")
        print(f"  {rollout.warmup():.2f}s")

    pygame.init()
    pygame.display.set_caption("DIAMOND CS:GO — lucid")
    width, height = 280 * args.scale, 150 * args.scale
    screen = pygame.display.set_mode((width, height + 96))
    font = pygame.font.SysFont("Menlo,Monaco,monospace", 13)
    clock = pygame.time.Clock()

    pygame.event.set_grab(True)
    pygame.mouse.set_visible(False)
    pygame.mouse.get_rel()

    upsample = args.upsample
    wm_steps, up_steps = args.wm_steps, args.up_steps
    paused = False
    grabbed = True
    seed = args.seed
    spawn_index = args.spawn
    args.out.mkdir(parents=True, exist_ok=True)
    recorder = (
        SessionRecorder(args.out, scale=args.video_scale or args.scale)
        if args.record
        else None
    )

    fps_times: list[float] = []
    frame = to_display(rollout.full)
    last_action = A.neutral()
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    key = pygame.key.name(event.key)
                    if key == "escape":
                        if grabbed:
                            grabbed = False
                            pygame.event.set_grab(False)
                            pygame.mouse.set_visible(True)
                        else:
                            running = False
                    elif key == "tab":
                        upsample = not upsample
                        if upsample:
                            # Its stored predecessor is however many frames old
                            # the toggle was off; don't condition on that.
                            rollout.invalidate_previous()
                    elif key == "p":
                        paused = not paused
                    elif key == "[":
                        wm_steps = max(1, wm_steps - 1)
                    elif key == "]":
                        wm_steps = min(10, wm_steps + 1)
                    elif key == "-":
                        up_steps = max(1, up_steps - 1)
                    elif key in ("=", "+"):
                        up_steps = min(20, up_steps + 1)
                    elif key == "n":
                        seed_everything(seed)
                        rollout.reset(spawn.load(spawn_index))
                    elif key == "f9":
                        seed += 1
                        seed_everything(seed)
                    elif key == "f10":
                        path = (
                            args.out
                            / f"frame_{int(time.time())}_{rollout.steps_taken:05d}.png"
                        )
                        pygame.image.save(_surface(frame, pygame), str(path))
                        print(f"wrote {path}")
                    elif (
                        key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 7
                    ):
                        spawn_index = int(key[1:]) - 1
                        seed_everything(seed)
                        rollout.reset(spawn.load(spawn_index))
                elif event.type == pygame.MOUSEBUTTONDOWN and not grabbed:
                    grabbed = True
                    pygame.event.set_grab(True)
                    pygame.mouse.set_visible(False)
                    pygame.mouse.get_rel()

            if not running:
                break

            if not paused:
                pressed = pygame.key.get_pressed()
                held = [
                    slot
                    for name, slot in _HELD_KEYS.items()
                    if pressed[pygame.key.key_code(name)]
                ]
                dx, dy = pygame.mouse.get_rel() if grabbed else (0, 0)
                buttons = pygame.mouse.get_pressed()
                last_action = A.encode(
                    A.CSGOAction(
                        keys=held,
                        mouse_x=dx * args.sensitivity,
                        mouse_y=dy * args.sensitivity,
                        l_click=bool(buttons[0]),
                        r_click=bool(buttons[2]),
                    )
                )

                start = time.perf_counter()
                with lucid.no_grad():
                    low = rollout.step(last_action, steps=wm_steps)
                    if upsample:
                        out = rollout.upsample(steps=up_steps)
                    else:
                        out = low
                    lucid.eval(out)  # MLX is lazy; measure real work
                frame = to_display(out)
                fps_times.append(time.perf_counter() - start)
                del fps_times[:-30]
                if recorder is not None:
                    recorder.add(frame)

            screen.fill((16, 16, 18))
            surface = _surface(frame, pygame)
            screen.blit(pygame.transform.scale(surface, (width, height)), (0, 0))

            mean = sum(fps_times) / len(fps_times) if fps_times else 0.0
            fps = 1.0 / mean if mean else 0.0
            status = (
                f"{fps:5.1f} fps  {mean*1000:6.1f} ms   "
                f"wm {wm_steps}  up {up_steps}{'' if upsample else ' (off)'}   "
                f"spawn {spawn_index}  seed {seed}  step {rollout.steps_taken}"
                f"{'   PAUSED' if paused else ''}"
                f"{'   REC ' + str(recorder.frames) if recorder is not None else ''}"
            )
            screen.blit(font.render(status, True, (235, 235, 240)), (8, height + 8))
            screen.blit(
                font.render(f"action: {A.describe(last_action)}", True, (150, 200, 255)),
                (8, height + 28),
            )
            screen.blit(
                font.render(
                    "TAB upsampler  [ ] wm steps  - = up steps  P pause  "
                    "F1-F7 spawn  F10 shot  ESC release",
                    True,
                    (120, 120, 130),
                ),
                (8, height + 52),
            )
            if not grabbed:
                screen.blit(
                    font.render("mouse released — click to grab", True, (255, 190, 90)),
                    (8, height + 72),
                )
            pygame.display.flip()
            clock.tick(120)

            if args.max_frames and rollout.steps_taken >= args.max_frames:
                running = False

    finally:
        pygame.quit()
        if recorder is not None:
            clip = recorder.finish()
            if clip is None:
                print("no frames recorded")
            else:
                print(
                    f"recorded {recorder.frames} frames "
                    f"at {recorder.fps:.2f} fps -> {clip.resolve()}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
