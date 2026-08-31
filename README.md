# 💎 DIAMOND in Lucid

<p align="center">
  <img src="docs/clip1.gif" width="32%" />
  <img src="docs/clip2.gif" width="32%" />
  <img src="docs/clip3.gif" width="32%" />
</p>

<p align="center">
  <sub>Live capture, Mac Studio M4 Max. Every pixel is sampled from a diffusion model —
  there is no game engine, no renderer, and no map data underneath.</sub>
</p>

An interactive port of the **DIAMOND CS:GO diffusion world model** to Apple Silicon,
running on [`lucid-dl`](https://pypi.org/project/lucid-dl/) and Metal. A 381.6M-parameter
diffusion model predicts each next frame from the last four frames and the last four
actions; a second diffusion model upsamples 30×56 to 150×280.

This document records what the model costs to run and to train on this hardware.

---

## 1. The model

DIAMOND (Alonso et al., NeurIPS 2024, arXiv:2405.12399) replaces the discrete latent
bottleneck of DreamerV3 / IRIS with a diffusion model over pixels, under an EDM
parameterisation chosen so that three denoising steps suffice. The CS:GO variant is the
paper's Section 6 experiment: a world model trained on static gameplay with no
reinforcement learning at all, and therefore no reward head and no actor-critic.

| Details | Values |
|---|---|
| parameters | 381,642,502 (51M of it the upsampler) |
| world-model resolution | 30 × 56 |
| output resolution | 150 × 280 (×5 upsampler) |
| conditioning | 4 frames + 4 actions |
| denoising steps | 3 world model · 10 upsampler |
| action space | 51-dimensional multi-hot |
| agent | none |

Weights are the released checkpoint, downloaded at runtime from the `lucid-dl` Hub
mirror. Nothing is redistributed here.

## 2. Inference performance

Mac Studio **M4 Max, 32-core GPU, 410 GB/s, 36 GB**. Batch 1, Metal, 15 repetitions after
3 warmup. Every measurement forced with `lucid.eval`: MLX is lazy, and timing without it
measures graph construction rather than work.

| stage | eager | `lucid.compile` | speedup |
|---|---|---|---|
| world model 30×56, 1 step | 27.6 ms · 36.2 fps | **13.5 ms · 73.9 fps** | 2.04× |
| world model 30×56, 3 steps | 84.2 ms · 11.9 fps | **40.5 ms · 24.7 fps** | 2.08× |
| upsampler →150×280, 1 step | 51.3 ms · 19.5 fps | **25.2 ms · 39.7 fps** | 2.04× |
| upsampler →150×280, 3 steps | 151.8 ms · 6.6 fps | **75.5 ms · 13.3 fps** | 2.01× |
| upsampler →150×280, 10 steps | 507.6 ms · 2.0 fps | **247.8 ms · 4.0 fps** | 2.05× |
| **full, wm 3 + up 3** | 236.0 ms · 4.24 fps | **115.9 ms · 8.63 fps** | 2.04× |
| **full, wm 1 + up 1** | 78.9 ms · 12.7 fps | **38.7 ms · 25.8 fps** | 2.04× |

The paper reports the model running at 10 Hz on an RTX 3090. Compiled, this machine
reaches 8.6 fps at comparable settings.

**The upsampler dominates.** It is the smaller network and costs more, because 150×280 is
25× the pixels of 30×56. So the two loops are kept apart: the low-resolution world model
is what runs interactively, and full resolution is a toggle. Turning it off is the
difference between 25 fps and 8.6 fps.

**`lucid.compile` is worth it** — a consistent ~2.05× at `dynamic=False`, paid for by
~0.5 s of compilation that `Rollout.warmup()` absorbs before the window opens. Two
details: compiling the *model* does nothing, because `lucid.compile` routes
`__call__`/`forward` and a rollout never goes through `DIAMONDModel.forward`; and
`CompiledModule` is not an `nn.Module`, so assigning one straight onto `model.denoiser`
drops that network out of the module tree and makes `model.parameters()` silently
under-report. `engine._Compiled` holds the original as a child to keep the tree intact.

## 3. What training this would cost

### The original run

| | |
|---|---|
| dataset | Pearce & Zhu (2022) *Online* set — 5.5M frames, 95 h of human play, 16 Hz, Dust II |
| training split | 5M frames (87 h); 0.5M frames (500 episodes, 8 h) held out |
| schedule | 600 epochs × 400 optimizer steps, 8 gradient-accumulation micro-batches |
| batch | 16 (world model) · 4 (upsampler), 5 and 2 autoregressive sub-steps respectively |
| optimizer | AdamW, lr 1e-4, weight decay 1e-2, grad clip 10.0 |
| **hardware** | **a single RTX 4090** |
| **wall clock** | **12 days** |

> "The combined model was trained for 12 days on an RTX 4090." — arXiv:2405.12399 §6

### Projected on this Mac Studio

I did not train this model — the checkpoint is the authors'. But the training graph runs
here, so the cost is measurable rather than guessed. Timing a real
forward + backward + AdamW step at the released batch sizes:

| | measured (median) |
|---|---|
| world-model micro-batch, 16 @ 30×56 | 377.8 ms |
| upsampler micro-batch, 4 @ 150×280 | 554.4 ms |

Scaling by the released schedule — 600 × 400 × 8 = 1,920,000 micro-batches per network,
with 5 autoregressive sub-steps for the world model and 2 for the upsampler:

| | projected |
|---|---|
| world model | 1,007 h — **42.0 days** |
| upsampler | 591 h — **24.6 days** |
| **combined** | 1,599 h — **≈ 66.6 days** |

**≈ 5.5× the 12 days the RTX 4090 took**, which is about what the raw arithmetic
throughput gap predicts (4090 ≈ 83 TFLOPS fp32 against ≈ 17 for a 32-core M4 Max, before
the 4090's tensor cores enter the picture). The two figures agreeing to that degree is
the useful part: it suggests the port is not leaving large amounts of performance on the
floor, it is simply on a smaller machine.

Caveats, stated plainly: this is eager-mode, single-process, with synthetic batches and no
data loading; `lucid.compile` gives ~2× on the inference graph and was *not* applied here,
so a compiled training loop would land materially below 66 days. Treat it as an upper
bound with the right order of magnitude, not a schedule.

## 4. Implementation notes

**Starting state** is not bootstrapped or invented. The release ships seven spawn points
(`csgo/spawn/{0..6}/`): four low-res frames, four full-res frames, the four actions that
led there, and 200 recorded human actions for scripted replay.

**Frame convention** is `uint8 [0,255] ↔ [-1,1]` via `x/127.5 - 1`, matching the release
(`.div(255).mul(2).sub(1)`) and confirmed by measurement — generated frames land inside
`[-0.992, 0.977]`, because the sampler clamps and requantises to 8 bits after every step.

**Sampler settings** come from the released `config/world_model_env/higher_quality.yaml`:
3 denoising steps and `cond_sigma = 0.005` for the world model. The released upsampler
settings (σ_min = 1, `s_churn` = 10, Heun) were also tested against a plain Euler schedule
over a 40-step feedback chain; visually and by frame statistics they are
indistinguishable, so the extra sampler surface is not used.

**Why pygame and not a web UI.** Raw relative mouse deltas under a grab are the entire
input axis of an FPS and are awkward through a browser canvas; there is no encode or
transport latency added to a ~40 ms frame budget; and the release is a pygame application,
so key names map across without a translation layer. The cost is that it only runs locally.

**Known limitation.** Rollouts degrade into grey mush somewhere around step 40–60,
regardless of denoising steps, `cond_sigma`, or sampler settings. This is the model's own
compounding autoregressive drift — the paper describes the same behaviour, noting the
model "is more likely to drift out-of-distribution in less frequently visited areas of the
map" and that approaching walls or losing visibility can make it forget the current state.
Reset with `N` or a spawn key.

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

## Usage

Python 3.14, macOS, Apple Silicon. Requires `lucid-dl >= 3.10.2`.

```bash
git clone https://github.com/ChanLumerico/diamond-lucid
cd diamond-lucid
uv venv --python 3.14 && source .venv/bin/activate
uv pip install -e ".[gui]"
```

```bash
diamond-lucid               # play — opens the window, records the session
diamond-smoke --compile     # headless: load, roll out, check shapes and finiteness
diamond-bench --compile     # timings
```

To call it from anywhere, link it onto your PATH; the console script hard-codes the venv
interpreter in its shebang, so the symlink carries every dependency with it:

```bash
ln -sf "$PWD/.venv/bin/diamond-lucid" /opt/homebrew/bin/diamond-lucid
```

First run downloads 1.46 GB of weights to `~/.cache/lucid/` and ~3.7 MB of spawn data to
`assets/`. The GUI needs **`pygame-ce`**, not `pygame`: pygame 2.6.1 ships no cp314 build
of its font extension, so `import pygame.font` dies on a circular import under Python 3.14.

### Controls

| | |
|---|---|
| `WASD` / `Space` / `LCtrl` / `LShift` | move, jump, crouch, walk |
| `1` `2` `3` / `R` | weapon slots, reload |
| mouse / `LMB` `RMB` | look, fire, scope |
| arrow keys | override mouse look (fixed ±60 x, ±50 y) |
| `TAB` | upsampler on/off |
| `[` `]` | world-model denoising steps |
| `-` `=` | upsampler denoising steps |
| `F1`–`F7` | spawn point · `N` reset · `F9` reseed · `P` pause |
| `F10` | dump the current frame as a PNG |
| `ESC` | release mouse, then quit (the clip is encoded on exit) |

Every session is recorded and encoded to `out/session_<timestamp>.mp4` on exit — nothing
to arm, nothing to remember. Frames stream to a raw file rather than accumulating in
memory, and the encoder is handed the measured mean frame rate, so the clip plays back at
the speed it was generated. `--no-record` disables it.

## References

- Alonso, E., Jelley, A., Micheli, V., Kanervisto, A., Storkey, A., Pearce, T., Fleuret, F.
  *Diffusion for World Modeling: Visual Details Matter in Atari.* NeurIPS 2024.
  [arXiv:2405.12399](https://arxiv.org/abs/2405.12399) · [eloialonso/diamond](https://github.com/eloialonso/diamond)
- Pearce, T., Zhu, J. *Counter-Strike Deathmatch with Large-Scale Behavioural Cloning.*
  IEEE CoG 2022 — the dataset the CS:GO model is trained on.
- Karras, T., Aittala, M., Aila, T., Laine, S. *Elucidating the Design Space of
  Diffusion-Based Generative Models.* NeurIPS 2022 — the EDM preconditioners.

## License

Code MIT. The DIAMOND checkpoint is MIT, © Eloi Alonso et al.; it is downloaded, not
redistributed.
