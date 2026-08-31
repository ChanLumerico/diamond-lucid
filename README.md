# diamond-lucid

Play the **DIAMOND CS:GO diffusion world model** interactively on Apple Silicon,
through [`lucid-dl`](https://pypi.org/project/lucid-dl/) 3.10.0 and Metal.

No game engine underneath. Every frame is sampled from a 381,642,502-parameter
diffusion model conditioned on the last four frames and the last four actions.

<sub>Model: Alonso et al., *Diffusion for World Modeling: Visual Details Matter in
Atari*, NeurIPS 2024 (arXiv:2405.12399), Section 6 / Appendix M. Weights are
downloaded at runtime from the `lucid-dl` Hub mirror; none are redistributed here.</sub>

---

## Read this first: `lucid-dl==3.10.0` cannot run this model correctly

The weights load perfectly — all 573 tensors match the checkpoint bit for bit —
but the port's **self-attention takes its residual from the wrong tensor**, and
that alone makes the world model emit black frames.

```python
# lucid 3.10.0, _SelfAttention2d.forward
return x + self.out_proj(out)          # residual from the raw input

# eloialonso/diamond@csgo, src/models/blocks.py
x = self.norm(x)                       # x is REASSIGNED
return x + self.out_proj(y)            # residual from the NORMALISED input
```

`out_proj` is zero-initialised, so at init an attention block *is* a group norm:
the trained weights depend on the residual stream being renormalised wherever
attention appears. Measured by corrupting a real frame at a known sigma and
denoising it once (higher is better):

| σ | noisy input | lucid 3.10.0 | corrected |
|---|---|---|---|
| 0.1 | 26.03 dB | 15.94 dB | **36.37 dB** |
| 0.3 | 16.76 dB | 10.24 dB | **33.13 dB** |
| 1.0 | 9.04 dB | 6.62 dB | **29.92 dB** |
| 3.0 | 6.31 dB | 6.05 dB | **28.30 dB** |

Unpatched, the denoiser is *worse than doing nothing* at every noise level: it
returns a near-constant field (`F_θ` mean pinned at −2.03 regardless of σ, against
an ideal moving +0.05 → +0.20) and is almost blind to its image input.

[`compat.py`](src/diamond_lucid/compat.py) patches this at import time and
documents six further divergences that this repo handles in
[`engine.py`](src/diamond_lucid/engine.py) instead of monkey-patching — channel
order into `conv_in`, the missing `obs / sigma_data` rescale, U-Net padding,
`sigma_offset_noise`, inter-step 8-bit quantisation, and `s_cond`.

**The upsampler, unpatched, produces pure colour noise** (14.40 dB — worse than
nearest-neighbour upscaling at 21.52 dB) because of the `conv_in` channel order.

---

## The 51 "actions" are not 51 actions

This is the single easiest thing to get wrong, and it fails quietly.

Lucid records `num_actions = 51` and `imagine_frame(frames, actions)` takes
`(B, 4)` **int64 indices**. But 51 is the *width of a concatenated binary vector*,
not the size of a discrete action set:

```
[ 0:11]  keys      w a s d space lctrl lshift 1 2 3 r    multi-hot
[11:12]  l_click                                         binary
[12:13]  r_click                                         binary
[13:36]  mouse_x   one-hot over 23 bins  (±1000 … ±2, 0)
[36:51]  mouse_y   one-hot over 15 bins  (±200 … ±2, 0)
```

The released model consumes it as a float matrix, not an index — in
`InnerModel.forward`, Atari takes the first branch and CS:GO the second:

```python
act_emb = self.act_emb(act) if act.ndim == 2 \
    else self.act_emb[1]((act.float() @ self.act_emb[0].weight))
```

Both use the *same* `(51, 512)` table. A one-hot row would make the two agree —
but **no real CS:GO action is one-hot**: `mouse_x` and `mouse_y` each contribute
exactly one set bit, always. Measured over the 1,428 actions shipped in
`spawn/*/{act,next_act}.npy`: **2 to 5 bits set, never 1**.

So feeding an integer index is not a lossy approximation of a CS:GO action; it is
a vector the model never saw in training. This repo builds the multi-hot vector
and reproduces the matmul branch.

`actions.py` is verified by exact round-trip on all 1,428 released actions.

> One wrinkle worth knowing: the release filters "forbidden" key pairs
> (`a`+`d`, `w`+`s`, …) on live input, but the recorded data **violates that** —
> 8 of the 1,428 actions hold `a`+`d` or `w`+`s`, i.e. counter-strafing. So it is
> a controller convention, not a distribution constraint. `decode()` therefore
> does not re-filter; live capture does.

---

## Install

Python 3.14, macOS, Apple Silicon.

```bash
git clone https://github.com/ChanLumerico/diamond-lucid
cd diamond-lucid
uv venv --python 3.14 && source .venv/bin/activate
uv pip install -e ".[gui]"
```

`lucid-dl` needs `safetensors` to load Hub checkpoints but does not declare it;
it is pinned here. The GUI uses **`pygame-ce`**, not `pygame`: pygame 2.6.1 ships
no cp314 build of its font extension, so `import pygame.font` dies on a circular
import under Python 3.14.

First run downloads **1.46 GB** of weights to `~/.cache/lucid/` and ~3.7 MB of
spawn data to `assets/`.

```bash
diamond-smoke --compile     # headless: load, roll out, check shapes + finiteness
diamond-bench --compile     # timings
diamond-play                # the GUI
```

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
| `F10` / `F11` | dump frame / record clip (PNGs + `.npy`) |
| `ESC` | release mouse, then quit |

## Performance — measured, Mac Studio M4 Max

**32-core GPU / 410 GB/s / 36 GB**, batch 1, Metal, 15 reps after 3 warmup, every
measurement forced with `lucid.eval` (MLX is lazy — timing without it measures
graph construction, not work).

| stage | eager | `lucid.compile` | speedup |
|---|---|---|---|
| world model 30×56, 1 step | 27.9 ms · 35.9 fps | **13.9 ms · 71.7 fps** | 2.01× |
| world model 30×56, 3 steps | 83.9 ms · 11.9 fps | **41.0 ms · 24.4 fps** | 2.05× |
| upsampler →150×280, 1 step | 47.8 ms · 20.9 fps | **21.4 ms · 46.7 fps** | 2.23× |
| upsampler →150×280, 3 steps | 141.1 ms · 7.1 fps | **63.6 ms · 15.7 fps** | 2.22× |
| upsampler →150×280, 10 steps | 468.9 ms · 2.1 fps | **211.0 ms · 4.7 fps** | 2.22× |
| **full, wm 3 + up 3** | 225.0 ms · 4.44 fps | **104.6 ms · 9.56 fps** | 2.15× |
| **full, wm 1 + up 1** | 75.6 ms · 13.2 fps | **35.4 ms · 28.3 fps** | 2.14× |

Against the M1 Pro baseline (14-core GPU): **2.13× on the world model, 2.56× on
the upsampler, 2.40× overall** — eager to eager. That is at the low end of the
projected 2.5–3.5×, because this is the 32-core / 410 GB/s M4 Max bin rather than
the 40-core / 546 GB/s one the projection assumed. With `lucid.compile` the full
pipeline reaches 9.56 fps, above the projected 5–6.5 fps.

**The upsampler dominates**, exactly as expected — 25× the pixels for a smaller
network. So the GUI keeps the two loops separate: the low-resolution world model
is what runs interactively, and the upsampler is a toggle. Turning it off is the
difference between 24 fps and 9.6 fps.

### `lucid.compile`: yes, use it

Compiling `F_θ` — a plain tensor-in/tensor-out callable — gives a consistent
**2.0–2.2×** with `dynamic=False`, and is numerically equivalent (max abs
difference 5.4e-6 world model, 2.6e-5 upsampler). Compilation costs ~0.5 s per
network, paid once by `Rollout.warmup()` before the window opens.

Wrapping the *model* would do nothing: `lucid.compile` routes `__call__`/`forward`,
and a rollout never goes through `forward` — it goes through the sampler. So the
engine compiles the inner network only. `dynamic=True` is not useful here: batch
is fixed at 1, and conv graphs fall back to per-shape static caching anyway.

## Layout

```
src/diamond_lucid/
  actions.py   the 51-dim multi-hot space, transcribed from the release
  compat.py    lucid 3.10.0 corrections + the full list of divergences
  engine.py    EDM samplers and the Rollout buffers
  frames.py    uint8 <-> [-1, 1]
  spawn.py     the 7 released spawn points, fetched on demand
  gui.py       pygame front end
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
land in `[-0.9843, 0.9765]`, because the sampler clamps and requantises to 8 bits
after every denoising step. Unpatched lucid escapes to `[-1.392, 1.369]`.

## Sampler settings

From the released `config/world_model_env/higher_quality.yaml`, which is what
`Rollout` defaults to:

| | world model | upsampler |
|---|---|---|
| steps | 3 | 10 |
| σ range | 5.0 → 2e-3 | 5.0 → **1.0** |
| order | Euler | Euler |
| `s_churn` / `s_noise` | 0 | 10.0 / 0.9 |
| `s_cond` | **0.005** | 0 |

`s_cond` matters: the conditioning frames are noised at 0.005 and the network is
told `log(0.005)/4`, not `0`. lucid always passes `0`, which claims `σ_cond = 1`.

Two quirks are reproduced deliberately because the weights were used with them:
the walk starts from **unit-variance** noise (not `randn * σ_max`), and the
denoiser is queried at `σ` while the derivative is divided by `σ_hat`.

## Known gaps

- `lucid.nn.functional.interpolate` documents `bicubic` and `area` but implements
  only `nearest` / `nearest-exact` / `bilinear` / `trilinear`. The release scales
  the low-res frame with **bicubic**; this repo uses `bilinear`. Measured effect
  is small (<0.1 dB in the sweep) but it is not exact.
- `lucid` exposes no seeding entry point; `seed_everything` goes through
  `mlx.core.random.seed`.
- The U-Net padding correction is implemented, but its isolated effect once
  attention is fixed was not separately quantified.

## License

Code MIT. The DIAMOND checkpoint is MIT, © Eloi Alonso et al.; it is downloaded,
not redistributed.
