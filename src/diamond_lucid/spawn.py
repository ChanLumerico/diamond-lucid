"""The seven released spawn points -- where a rollout starts.

A rollout needs four real conditioning frames before it can imagine a
fifth, and the CS:GO release ships them: ``csgo/spawn/{0..6}/`` in
``eloialonso/diamond`` on the Hub, each holding

============== ======================= =========================
file           shape / dtype           what it is
============== ======================= =========================
``low_res``    ``(4, 3, 30, 56)`` u8   world-model conditioning
``full_res``   ``(4, 3, 150, 280)`` u8 upsampler conditioning
``act``        ``(4, 51)`` u8          the actions that led there
``next_act``   ``(200, 51)`` u8        200 recorded human actions
``info.json``  --                      source hdf5 file + timestep
============== ======================= =========================

So no bootstrapping heuristic is needed, and ``next_act`` additionally
gives a 200-step scripted replay to sanity-check a rollout against
something a human actually did.

These are fetched to a local cache on first use rather than vendored:
they are someone else's data, and they are only ~530 KB each.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["SpawnPoint", "NUM_SPAWNS", "load", "cache_dir", "fetch_all"]

_REPO = "https://huggingface.co/eloialonso/diamond/resolve/main/csgo/spawn"
_FILES = ("low_res.npy", "full_res.npy", "act.npy", "next_act.npy", "info.json")

NUM_SPAWNS = 7


def cache_dir() -> Path:
    """Where spawn data is cached; override with ``DIAMOND_LUCID_ASSETS``."""
    root = os.environ.get("DIAMOND_LUCID_ASSETS")
    base = Path(root) if root else Path(__file__).resolve().parents[2] / "assets"
    return base / "spawn"


@dataclass(frozen=True)
class SpawnPoint:
    """One starting state.

    Attributes
    ----------
    index : int
        Which of the seven.
    low_res : numpy.ndarray
        ``(4, 3, 30, 56)`` uint8 -- the world model's conditioning.
    full_res : numpy.ndarray
        ``(4, 3, 150, 280)`` uint8 -- the upsampler's ``previous``.
    actions : numpy.ndarray
        ``(4, 51)`` float32 multi-hot, the actions behind ``low_res``.
    next_actions : numpy.ndarray
        ``(200, 51)`` float32 multi-hot, recorded human continuation.
    info : dict
        ``original_file_id`` and ``timestep_start`` from the release.
    """

    index: int
    low_res: np.ndarray
    full_res: np.ndarray
    actions: np.ndarray
    next_actions: np.ndarray
    info: dict


def _fetch(index: int) -> Path:
    """Download spawn ``index`` if absent; return its directory."""
    target = cache_dir() / str(index)
    target.mkdir(parents=True, exist_ok=True)
    for name in _FILES:
        path = target / name
        if path.exists() and path.stat().st_size > 0:
            continue
        url = f"{_REPO}/{index}/{name}"
        tmp = path.with_suffix(path.suffix + ".tmp")
        with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
            out.write(response.read())
        tmp.replace(path)
    return target


def load(index: int = 0) -> SpawnPoint:
    """Load one spawn point, downloading it on first use.

    Parameters
    ----------
    index : int, default=0
        ``0`` to ``6``.

    Returns
    -------
    SpawnPoint
    """
    if not 0 <= index < NUM_SPAWNS:
        raise ValueError(f"spawn index must be in [0, {NUM_SPAWNS}), got {index}")
    directory = _fetch(index)

    low = np.load(directory / "low_res.npy")
    full = np.load(directory / "full_res.npy")
    act = np.load(directory / "act.npy").astype(np.float32)
    nxt = np.load(directory / "next_act.npy").astype(np.float32)
    info = json.loads((directory / "info.json").read_text())

    # These shapes are load-bearing downstream; a silent change in the
    # release should fail here rather than three modules later.
    assert low.shape == (4, 3, 30, 56), low.shape
    assert full.shape == (4, 3, 150, 280), full.shape
    assert act.shape == (4, 51), act.shape
    assert nxt.shape[1] == 51, nxt.shape

    return SpawnPoint(index, low, full, act, nxt, info)


def fetch_all() -> None:
    """Pre-download every spawn point (~3.7 MB total)."""
    for index in range(NUM_SPAWNS):
        _fetch(index)
