"""Render logged trajectories (.npz from ``swarmscout run --log``) to an explanatory GIF.

Rendering is decoupled from simulation: it replays recorded state, so results are identical with
or without visuals. Several logs render side by side (same seed -> same target path), which is how
the README contrasts "share-all" herding with gated sharing.

Legend: blue = searching, orange = pursuing an estimate, grey = failed; thin lines = live comm
links; faint ring = sensing radius (drawn for agents that detect the target this step);
red dot + ring = target and capture radius; x = an agent's current shared estimate.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

BG, OBST, LINK, TEXT = (252, 252, 251), (205, 203, 196), (190, 205, 230), (40, 40, 38)
SEARCH, PURSUE, DEAD, TARGET = (42, 120, 214), (235, 104, 52), (160, 160, 160), (227, 73, 72)


def _load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _draw_panel(pg, surf, d: dict, t: int, scale: float, label: str, font, font_small) -> None:
    W, H = d["arena"]
    surf.fill(BG)

    def P(xy):
        return (int(xy[0] * scale), int(xy[1] * scale))

    for x, y, w, h in d["obstacles"]:
        pg.draw.rect(surf, OBST, (x * scale, y * scale, w * scale, h * scale), border_radius=4)
    pos, alive = d["pos"][t], d["alive"][t]
    n = int(d["n_agents"])
    adj = np.unpackbits(d["adj"][t], axis=-1, count=n).astype(bool)
    iu, ju = np.nonzero(np.triu(adj, 1))
    for i, j in zip(iu, ju, strict=True):
        pg.draw.line(surf, LINK, P(pos[i]), P(pos[j]), 1)
    det = d["detected"][t]
    for i in np.flatnonzero(det):
        pg.draw.circle(surf, (225, 232, 245), P(pos[i]), int(float(d["sensing_radius"]) * scale), 1)
    tgt = d["target"][t]
    pg.draw.circle(surf, (245, 200, 200), P(tgt), int(float(d["capture_radius"]) * scale), 1)
    pg.draw.circle(surf, TARGET, P(tgt), max(4, int(9 * scale)))
    bel = d["bel"][t]
    age = d["bel_age"][t]
    shown = set()
    for i in range(n):
        if alive[i] and age[i] >= 0 and np.isfinite(bel[i]).all():
            key = (int(bel[i][0]), int(bel[i][1]))
            if key in shown:
                continue
            shown.add(key)
            c = P(bel[i])
            pg.draw.line(surf, PURSUE, (c[0] - 3, c[1] - 3), (c[0] + 3, c[1] + 3), 1)
            pg.draw.line(surf, PURSUE, (c[0] - 3, c[1] + 3), (c[0] + 3, c[1] - 3), 1)
    roles = d["roles"][t]
    for i in range(n):
        col = DEAD if not alive[i] else (PURSUE if roles[i] == 1 else SEARCH)
        pg.draw.circle(surf, col, P(pos[i]), max(3, int(6 * scale)))
    within = int((alive & (np.linalg.norm(pos - tgt, axis=1) <= float(d["capture_radius"]))).sum())
    pursuers = int(((roles == 1) & alive).sum())
    surf.blit(font.render(label, True, TEXT), (8, 6))
    info = f"t={t:3d}  observers={within:2d}  pursuers={pursuers:2d}  links={len(iu):3d}"
    surf.blit(font_small.render(info, True, TEXT), (8, 26))
    if int(t) in set(d["relocation_steps"].tolist()):
        surf.blit(font_small.render("target relocated", True, TARGET), (8, 44))


def render_replay(
    npz_paths: list[str],
    out_path: str,
    every: int = 3,
    labels=None,
    fps: int = 15,
    max_steps: int | None = None,
    scale: float = 0.55,
) -> Path:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import imageio.v3 as iio
    import pygame as pg

    pg.font.init()
    font = pg.font.SysFont("arial", 15, bold=True)
    font_small = pg.font.SysFont("consolas", 12)
    logs = [_load(p) for p in npz_paths]
    labels = labels or [
        str(d.get("label", Path(p).stem)) for d, p in zip(logs, npz_paths, strict=True)
    ]
    T = min(len(d["pos"]) for d in logs)
    if max_steps:
        T = min(T, max_steps)
    W, H = logs[0]["arena"]
    pw, ph = int(W * scale), int(H * scale)
    gap = 6
    canvas = pg.Surface((len(logs) * pw + (len(logs) - 1) * gap, ph))
    panel = pg.Surface((pw, ph))
    frames = []
    for t in range(0, T, every):
        canvas.fill((255, 255, 255))
        for k, (d, lab) in enumerate(zip(logs, labels, strict=True)):
            _draw_panel(pg, panel, d, t, scale, lab, font, font_small)
            canvas.blit(panel, (k * (pw + gap), 0))
        frames.append(np.transpose(pg.surfarray.array3d(canvas), (1, 0, 2)).copy())
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out, np.stack(frames), duration=int(1000 / fps), loop=0)
    return out
