# 💎 DIAMOND in Lucid

Play the **DIAMOND CS:GO diffusion world model** interactively on Apple Silicon,
through [`lucid-dl`](https://pypi.org/project/lucid-dl/) and Metal.

No game engine underneath. Every frame is sampled from a 381,642,502-parameter
diffusion model conditioned on the last four frames and the last four actions.

<sub>Model: Alonso et al., *Diffusion for World Modeling: Visual Details Matter in
Atari*, NeurIPS 2024 (arXiv:2405.12399), Section 6 / Appendix M. Weights are
downloaded at runtime from the `lucid-dl` Hub mirror; none are redistributed here.</sub>

---

## Requires `lucid-dl >= 3.10.2`

This repo has **no reimplementation of the model or its sampler** — it calls
`diamond_csgo(pretrained=True)` and `imagine_frame` / `upsample_frame` directly.
That only works from 3.10.2 on.

Earlier versions load the checkpoint perfectly — all 573 tensors match bit for
bit — and still produce nothing usable, because every defect was shape-preserving
and so survived a port whose parameter count is exactly right. 3.10.0/3.10.1
emit **black frames** from the world model and **pure colour noise** from the
upsampler. Nine issues were found here against ground truth that ships with the
checkpoint, reported upstream, and fixed in 3.10.2:

| | | measured |
|---|---|---|
| ① | attention residual taken from `x` instead of `norm(x)` | denoise-identity at σ=1.0: 6.62 → **29.92 dB** |
| ② | `conv_in` channel order reversed, `/sigma_data` missing | upsampler vs GT: 14.40 → **24.96 dB** |
| ③ | no 8-bit quantisation between steps | output escaped to `[-1.392, 1.369]` |
| ④ | `sigma_offset_noise` not folded into σ | +0.16 dB |
| ⑤ | no U-Net padding (30→32) | +0.60 dB |
| ⑥ | sampler started at `randn * σ_max`, not unit variance | — |
| ⑦ | `s_cond` not expressible | — |
| ⑧ | `F.interpolate` documented `bicubic` but did not implement it | — |
| ⑨ | `safetensors` not declared as a dependency | install failed |

For ①, `out_proj` is zero-initialised, so an attention block *is* a group norm at
init — the trained weights depend on the residual stream being renormalised
wherever attention appears. That single line was the difference between a black
screen and a working world model.

<sub>Upstream also fixed four initialisers (`out_proj`/`conv2`/`conv_out` zero-init,
`Downsample` orthogonal) that were absent from Lucid — those affect training from
scratch, not this checkpoint.</sub>

### Verified on 3.10.2, no patches

```
upsample_frame(steps=3)   27.22 dB      (nearest-upscale baseline 21.52 dB)
                          range [-1.000, +1.000]

denoise identity          σ=0.1  noisy 26.22 → 38.66 dB
                          σ=1.0  noisy  9.12 → 35.64 dB
                          σ=3.0  noisy  6.49 → 34.92 dB

40-step rollout           std 0.401 → 0.285, range stays within ±0.99
```

---

## The 51 "actions" are not 51 actions

This is the other thing that fails quietly, and it is a property of the model, not
of any library.

`num_actions = 51` is the *width of a concatenated binary vector*, not the size of
a discrete action set:

```
[ 0:11]  keys      w a s d space lctrl lshift 1 2 3 r    multi-hot
[11:12]  l_click                                         binary
[12:13]  r_click                                         binary
[13:36]  mouse_x   one-hot over 23 bins  (±1000 … ±2, 0)
[36:51]  mouse_y   one-hot over 15 bins  (±200 … ±2, 0)
```

**No real CS:GO action is one-hot**: `mouse_x` and `mouse_y` each contribute
exactly one set bit, always. Measured over the 1,428 actions shipped in
`spawn/*/{act,next_act}.npy`: **2 to 5 bits set, never 1**. So passing an integer
index is not a lossy approximation of an action — it is a vector the model never
saw in training.

Since 3.10.1, `imagine_frame` accepts `(B, L, 51)` multi-hot directly and routes it
through the same `(51, 512)` embedding table by matmul, which is what the release
does. `actions.py` builds those vectors and is verified by exact round-trip on all
1,428 released actions.

> The release filters "forbidden" key pairs (`a`+`d`, `w`+`s`, …) on live input, but
> the recorded data **violates that** — 8 of the 1,428 actions hold `a`+`d` or
> `w`+`s`, i.e. counter-strafing. It is a controller convention, not a distribution
> constraint, so `decode()` does not re-filter; live capture does.

## Install

Python 3.14, macOS, Apple Silicon.

```bash
git clone https://github.com/ChanLumerico/diamond-lucid
cd diamond-lucid
uv venv --python 3.14 && source .venv/bin/activate
uv pip install -e ".[gui]"
```

The GUI uses **`pygame-ce`**, not `pygame`: pygame 2.6.1 ships no cp314 build of
its font extension, so `import pygame.font` dies on a circular import under
Python 3.14.

First run downloads **1.46 GB** of weights to `~/.cache/lucid/` and ~3.7 MB of
spawn data to `assets/`.

```bash
source .venv/bin/activate
diamond-lucid               # play — opens the window, records the session
diamond-smoke --compile     # headless: load, roll out, check shapes + finiteness
diamond-bench --compile     # timings
```

The entry points live in the venv, so a shell without it activated will say
`command not found`. To call `diamond-lucid` from anywhere, link it onto your
PATH — the console script hard-codes the venv interpreter in its shebang, so the
symlink picks up every dependency on its own:

```bash
ln -sf "$PWD/.venv/bin/diamond-lucid" /opt/homebrew/bin/diamond-lucid
```

Clips and screenshots go to `./out` relative to wherever you launch it (override
with `--out`); the path printed on exit is absolute.

`diamond-lucid` records everything it renders and encodes it to
`out/session_<timestamp>.mp4` when the window closes — no key to arm, nothing to
remember afterwards. The clip is written at the rate it was actually generated
(the encoder is handed the measured mean fps), magnified `--scale`× with
nearest-neighbour so it matches what was on screen. `--no-record` turns it off,
`--out DIR` moves it, `--video-scale N` sizes it independently of the window.

Frames stream to a raw file as they are produced rather than piling up in memory —
a session has no fixed length, and at 126 KB per frame that would grow into
gigabytes. Toggling the upsampler mid-session changes the frame size; the recorder
expands the 30×56 frames by exactly 5× so the video keeps one constant resolution.
Without ffmpeg it falls back to a PNG sequence.

## Controls

| | |
|---|---|
| `WASD` / `Space` / `LCtrl` / `LShift` | move, jump, crouch, walk |
| `1` `2` `3` / `R` | weapon slots, reload |
| mouse / `LMB` `RMB` | look, fire, scope |
| arrow keys | override mouse look (fixed ±60 x, ±50 y) |
| `TAB` | **upsampler on/off** |
| `[` `]` | world-model denoising steps |
| `-` `=` | upsampler denoising steps |
| `F1`–`F7` | spawn point · `N` reset · `F9` reseed · `P` pause |
| `F10` | dump the current frame as a PNG |
| `ESC` | release mouse, then quit (the clip is encoded on exit) |

## Performance — measured, Mac Studio M4 Max

**32-core GPU / 410 GB/s / 36 GB**, lucid-dl 3.10.2, batch 1, Metal, 15 reps after
3 warmup. Every measurement forced with `lucid.eval` — MLX is lazy, so timing
without it measures graph construction, not work.

| stage | eager | `lucid.compile` | speedup |
|---|---|---|---|
| world model 30×56, 1 step | 27.6 ms · 36.2 fps | **13.5 ms · 73.9 fps** | 2.04× |
| world model 30×56, 3 steps | 84.2 ms · 11.9 fps | **40.5 ms · 24.7 fps** | 2.08× |
| upsampler →150×280, 1 step | 51.3 ms · 19.5 fps | **25.2 ms · 39.7 fps** | 2.04× |
| upsampler →150×280, 3 steps | 151.8 ms · 6.6 fps | **75.5 ms · 13.3 fps** | 2.01× |
| upsampler →150×280, 10 steps | 507.6 ms · 2.0 fps | **247.8 ms · 4.0 fps** | 2.05× |
| **full, wm 3 + up 3** | 236.0 ms · 4.24 fps | **115.9 ms · 8.63 fps** | 2.04× |
| **full, wm 1 + up 1** | 78.9 ms · 12.7 fps | **38.7 ms · 25.8 fps** | 2.04× |

Against the M1 Pro baseline (14-core GPU): **2.1× on the world model, 2.4× overall**,
eager to eager. That is at the low end of the projected 2.5–3.5×, because this is
the 32-core / 410 GB/s M4 Max bin rather than the 40-core / 546 GB/s one the
projection assumed. With `lucid.compile` the full pipeline reaches 8.63 fps, above
the projected 5–6.5 fps.

**The upsampler dominates**, as expected — 25× the pixels for a smaller network. So
the GUI keeps the two loops separate: the low-resolution world model is what runs
interactively, and the upsampler is a toggle. Turning it off is the difference
between 25 fps and 8.6 fps.

### `lucid.compile`: yes, use it

Compiling the two U-Nets with `dynamic=False` gives a consistent **~2.05×**.
Compilation costs ~0.5 s total, paid once by `Rollout.warmup()` before the window
opens.

Two notes. Wrapping the *model* would do nothing: `lucid.compile` routes
`__call__`/`forward`, and a rollout never goes through `DIAMONDModel.forward` — it
goes through `imagine_frame`/`upsample_frame`, which call the sub-modules. And
`CompiledModule` is not an `nn.Module`, so assigning one straight onto
`model.denoiser` drops that network out of the module tree and makes
`model.parameters()` silently under-report; `engine._Compiled` holds the original
as a child to keep the tree intact.

`dynamic=True` is not useful here: batch is fixed at 1, and conv graphs fall back
to per-shape static caching anyway.

## Layout

```
src/diamond_lucid/
  actions.py   the 51-dim multi-hot space, transcribed from the release
  engine.py    rollout buffers over lucid's sampler — no reimplementation
  frames.py    uint8 <-> [-1, 1]
  spawn.py     the 7 released spawn points, fetched on demand
  gui.py       pygame front end
  recorder.py  streams the session to disk, encodes it on exit
  smoke.py     headless correctness check
  bench.py     timings
```

**Why pygame and not a web UI:** raw relative mouse deltas under a grab are the
entire input axis of an FPS and are awkward through a browser canvas; there is no
encode/transport latency added to a ~40 ms frame budget; and the release is a
pygame app, so key names map across without a translation layer. The cost is that
it only runs locally.

**Starting state** is not bootstrapped or invented — the release ships seven spawn
points (`csgo/spawn/{0..6}/`), each with 4 low-res frames, 4 full-res frames, the
4 actions that led there, and 200 recorded human actions for scripted replay.

**Frame convention** is `uint8 [0,255] ↔ [-1,1]` via `x/127.5 - 1`, confirmed
against the release (`.div(255).mul(2).sub(1)`) *and* measured: generated frames
land inside `[-0.992, 0.977]`, because the sampler clamps and requantises to 8
bits after every denoising step.

**Sampler settings** come from the released `config/world_model_env/higher_quality.yaml`
— 3 denoising steps and `cond_sigma = 0.005` for the world model, which
`imagine_frame` takes directly. I also tested the released upsampler settings
(σ_min=1, `s_churn`=10, Heun) against the plain Euler schedule over a 40-step
feedback chain: visually and by frame statistics they are indistinguishable, so
the extra sampler surface is not worth it.

## Known limitation

Rollouts degrade into grey mush somewhere around **step 40–60**, regardless of
denoising steps, `cond_sigma`, or sampler settings. That is the model's own
compounding autoregressive drift, not a library problem — reset with `N` or a
spawn key when it happens.

## License

Code MIT. The DIAMOND checkpoint is MIT, © Eloi Alonso et al.; it is downloaded,
not redistributed.
