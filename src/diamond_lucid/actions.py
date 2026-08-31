"""The CS:GO action space, transcribed from the released implementation.

Provenance
----------
Every constant here is copied from ``eloialonso/diamond`` (branch
``csgo``), files ``src/csgo/action_processing.py`` and
``src/csgo/keymap.py``.  Nothing is guessed.

The important thing, and the thing that is easy to get wrong: the
number 51 that Lucid records as ``num_actions`` is **not** the size of a
discrete action set.  It is the width of a concatenated binary vector::

    [ 0:11]  keys      w a s d space lctrl lshift 1 2 3 r   (multi-hot)
    [11:12]  l_click                                        (binary)
    [12:13]  r_click                                        (binary)
    [13:36]  mouse_x   one-hot over MOUSE_X_POSSIBLES (23)
    [36:51]  mouse_y   one-hot over MOUSE_Y_POSSIBLES (15)
             --------------------------------------------
             11 + 1 + 1 + 23 + 15 = 51

The released model consumes it as a float matrix, not an index.  In the
original ``InnerModel.forward``::

    act_emb = self.act_emb(act) if act.ndim == 2 else \
        self.act_emb[1]((act.float() @ self.act_emb[0].weight))

Atari takes the first branch (``(B, L)`` indices, an embedding lookup);
CS:GO takes the second (``(B, L, 51)`` multi-hot, a matmul against the
*same* ``(51, 512)`` table).  A one-hot row would make the two agree,
but a real CS:GO action is never one-hot: ``mouse_x`` and ``mouse_y``
each contribute exactly one set bit, always, so **every action in the
training data has at least two bits set** (measured range over the
released ``spawn/*/next_act.npy``: 2 to 5).

Consequence: feeding a single integer index is not a lossy
approximation of a CS:GO action, it is a vector the model never saw.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "N_KEYS",
    "N_CLICKS",
    "N_MOUSE_X",
    "N_MOUSE_Y",
    "ACTION_DIM",
    "KEY_ORDER",
    "MOUSE_X_POSSIBLES",
    "MOUSE_Y_POSSIBLES",
    "SLICE_KEYS",
    "SLICE_L_CLICK",
    "SLICE_R_CLICK",
    "SLICE_MOUSE_X",
    "SLICE_MOUSE_Y",
    "FORBIDDEN_COMBINATIONS",
    "CSGOAction",
    "encode",
    "decode",
    "describe",
]


# fmt: off
# -- The discretisation grids ------------------------------------------------
# Verbatim from action_processing.py.  Note they are not symmetric in
# count around zero by accident: both lists contain an explicit 0.

MOUSE_X_POSSIBLES: list[int] = [
    -1000, -500, -300, -200, -100, -60, -30, -20, -10, -4, -2,
    0,
    2, 4, 10, 20, 30, 60, 100, 200, 300, 500, 1000,
]

MOUSE_Y_POSSIBLES: list[int] = [
    -200, -100, -50, -20, -10, -4, -2,
    0,
    2, 4, 10, 20, 50, 100, 200,
]

# The 11 key slots, in the exact order encode_csgo_action writes them.
# These are the *physical* keys; keymap.py additionally gives them
# gameplay names (w -> "up", lshift -> "walk", ...) which only matter
# for the forbidden-combination filter.
KEY_ORDER: list[str] = [
    "w", "a", "s", "d", "space", "left ctrl", "left shift",
    "1", "2", "3", "r",
]

# keymap.py: physical key -> gameplay name.
KEY_NAMES: dict[str, str] = {
    "w": "up",
    "d": "right",
    "a": "left",
    "s": "down",
    "space": "jump",
    "left ctrl": "crouch",
    "left shift": "walk",
    "1": "weapon1",
    "2": "weapon2",
    "3": "weapon3",
    "r": "reload",
    # Arrow keys are not action slots; they override the mouse deltas.
    "up": "camera_up",
    "right": "camera_right",
    "left": "camera_left",
    "down": "camera_down",
}

FORBIDDEN_COMBINATIONS: list[set[str]] = [
    {"up", "down"},
    {"left", "right"},
    {"weapon1", "weapon2"},
    {"weapon1", "weapon3"},
    {"weapon2", "weapon3"},
    {"camera_up", "camera_down"},
    {"camera_left", "camera_right"},
]

# Arrow-key overrides, from CSGOAction.process_mouse.
ARROW_OVERRIDES: dict[str, tuple[str, int]] = {
    "left": ("x", -60),
    "right": ("x", +60),
    "up": ("y", -50),
    "down": ("y", +50),
}

N_KEYS = len(KEY_ORDER)          # 11
N_CLICKS = 2                     # left, right
N_MOUSE_X = len(MOUSE_X_POSSIBLES)  # 23
N_MOUSE_Y = len(MOUSE_Y_POSSIBLES)  # 15
ACTION_DIM = N_KEYS + N_CLICKS + N_MOUSE_X + N_MOUSE_Y  # 51

SLICE_KEYS = slice(0, N_KEYS)
SLICE_L_CLICK = slice(N_KEYS, N_KEYS + 1)
SLICE_R_CLICK = slice(N_KEYS + 1, N_KEYS + N_CLICKS)
SLICE_MOUSE_X = slice(N_KEYS + N_CLICKS, N_KEYS + N_CLICKS + N_MOUSE_X)
SLICE_MOUSE_Y = slice(N_KEYS + N_CLICKS + N_MOUSE_X, ACTION_DIM)

_KEY_INDEX = {name: i for i, name in enumerate(KEY_ORDER)}

assert ACTION_DIM == 51, ACTION_DIM
# fmt: on


def _snap(value: float, grid: list[int]) -> int:
    """Clip to the grid's range, then take the nearest allowed value.

    This is ``CSGOAction.process_mouse``: clip first, then nearest.  The
    order matters at the extremes -- an unclipped -5000 would still snap
    to -1000, but clipping keeps the intent explicit.
    """
    clipped = float(np.clip(value, grid[0], grid[-1]))
    return min(grid, key=lambda g: abs(g - clipped))


def _filter_forbidden(keys: list[str]) -> list[str]:
    """Drop keys that would complete a forbidden combination.

    Mirrors ``filter_keys_pressed_forbidden``: keys are accepted in
    order, and one that completes a forbidden pair with an already
    accepted key is dropped (the earlier key wins).
    """
    accepted: list[str] = []
    names: set[str] = set()
    for key in keys:
        name = KEY_NAMES.get(key)
        if name is None:
            continue
        names.add(name)
        if any(f.issubset(names) for f in FORBIDDEN_COMBINATIONS):
            names.discard(name)
            continue
        accepted.append(key)
    return accepted


@dataclass
class CSGOAction:
    """One frame's worth of input, before encoding.

    Parameters
    ----------
    keys : list of str
        Physical key names held this frame.  Names outside
        :data:`KEY_NAMES` are ignored, exactly as the original does.
        Arrow keys (``"up"``/``"down"``/``"left"``/``"right"``) are
        accepted and override the mouse deltas rather than occupying a
        key slot.
    mouse_x, mouse_y : float
        Raw mouse delta in pixels; snapped to the discretisation grid.
    l_click, r_click : bool
        Mouse buttons.
    filter_forbidden : bool, default=True
        Drop keys completing a :data:`FORBIDDEN_COMBINATIONS` pair.

        ⚠️ This is a property of *live input capture*, not of the action
        space.  The original applies it unconditionally in
        ``__post_init__``, but the released demonstration data does not
        obey it: 8 of the 1428 actions in ``spawn/*/{act,next_act}.npy``
        hold ``a``+``d`` or ``w``+``s`` simultaneously -- counter-strafing,
        which is ordinary CS:GO play.  So the model has certainly seen
        these, and filtering is a controller convention rather than a
        distribution constraint.  :func:`decode` passes ``False`` so that
        reading recorded data is lossless.
    """

    keys: list[str] = field(default_factory=list)
    mouse_x: float = 0.0
    mouse_y: float = 0.0
    l_click: bool = False
    r_click: bool = False
    filter_forbidden: bool = True

    def __post_init__(self) -> None:
        if self.filter_forbidden:
            self.keys = _filter_forbidden(list(self.keys))
        else:
            self.keys = [k for k in self.keys if k in KEY_NAMES]
        self.mouse_x = _snap(self.mouse_x, MOUSE_X_POSSIBLES)
        self.mouse_y = _snap(self.mouse_y, MOUSE_Y_POSSIBLES)
        # Arrows override, and they do so *after* snapping because the
        # override values (-60/+60/-50/+50) are themselves grid points.
        for key in self.keys:
            override = ARROW_OVERRIDES.get(key)
            if override is None:
                continue
            axis, value = override
            if axis == "x":
                self.mouse_x = value
            else:
                self.mouse_y = value


def encode(action: CSGOAction) -> np.ndarray:
    """Encode one action as the ``(51,)`` float32 multi-hot vector.

    Returns
    -------
    numpy.ndarray
        ``(51,)`` float32, values in ``{0.0, 1.0}``.  The ``mouse_x``
        and ``mouse_y`` blocks each carry exactly one set bit, so the
        result always has at least two.
    """
    vector = np.zeros(ACTION_DIM, dtype=np.float32)
    for key in action.keys:
        index = _KEY_INDEX.get(key)
        if index is not None:
            vector[index] = 1.0
    vector[SLICE_L_CLICK] = float(action.l_click)
    vector[SLICE_R_CLICK] = float(action.r_click)
    vector[SLICE_MOUSE_X][MOUSE_X_POSSIBLES.index(int(action.mouse_x))] = 1.0
    vector[SLICE_MOUSE_Y][MOUSE_Y_POSSIBLES.index(int(action.mouse_y))] = 1.0
    return vector


def decode(vector: np.ndarray) -> CSGOAction:
    """Invert :func:`encode`; the round trip is exact.

    Mirrors ``decode_csgo_action``: keys and clicks are rounded, the two
    mouse blocks are argmaxed -- except that the forbidden-combination
    filter is *not* applied, so ``encode(decode(v)) == v`` holds for
    every action in the released data.
    """
    vector = np.asarray(vector).reshape(ACTION_DIM)
    keys = [KEY_ORDER[i] for i in range(N_KEYS) if round(float(vector[i])) == 1]
    return CSGOAction(
        keys=keys,
        mouse_x=MOUSE_X_POSSIBLES[int(np.argmax(vector[SLICE_MOUSE_X]))],
        mouse_y=MOUSE_Y_POSSIBLES[int(np.argmax(vector[SLICE_MOUSE_Y]))],
        l_click=bool(round(float(vector[SLICE_L_CLICK][0]))),
        r_click=bool(round(float(vector[SLICE_R_CLICK][0]))),
        # Recorded data contains forbidden pairs; re-filtering here would
        # silently rewrite it.  See CSGOAction.filter_forbidden.
        filter_forbidden=False,
    )


def describe(vector: np.ndarray) -> str:
    """A short human-readable rendering, for the GUI's HUD."""
    action = decode(vector)
    parts: list[str] = []
    named = [KEY_NAMES.get(k, k) for k in action.keys]
    if named:
        parts.append("+".join(named))
    clicks = "L" * action.l_click + "R" * action.r_click
    if clicks:
        parts.append(f"[{clicks}]")
    if action.mouse_x or action.mouse_y:
        parts.append(f"({action.mouse_x:+d},{action.mouse_y:+d})")
    return " ".join(parts) if parts else "idle"


def neutral() -> np.ndarray:
    """The do-nothing action: no keys, no clicks, zero mouse delta.

    Still two set bits -- the zero entries of the two mouse grids.
    """
    return encode(CSGOAction())
