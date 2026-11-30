"""Figures of a run: three orthogonal planes with the predicted (and ground-truth) outlines, the keyframes as the model
saw and traced them, and a 3D surface per target."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .geometry import closed_spline
from .volume import ViewGeom, get_slice, make_display, render

from .export import COLORS  # one colour per target, shared with every export


def slug(p: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in p.strip().lower()).strip("_")


def _aspect(spacing, axis):
    sz, sy, sx = spacing
    return {"axial": sy / sx, "coronal": sz / sx, "sagittal": sz / sy}[axis]


def planes(path: Path, vol, spacing, modality, masks: dict, gts: dict, windows: dict) -> None:
    """Axial / coronal / sagittal through the centre of the union of the predicted masks. Solid line: prediction,
    dashed white: ground truth."""
    union = np.logical_or.reduce([m for m in masks.values()] + [g for g in gts.values()]) if masks else None
    c = np.argwhere(union).mean(axis=0).astype(int) if union is not None and union.any() else np.array(vol.shape) // 2
    win = next(iter(windows.values()), "soft_tissue")
    disp = make_display(vol, modality, spacing, win)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), facecolor="black")
    for ax, (axis, k) in zip(axes, (("axial", c[0]), ("coronal", c[1]), ("sagittal", c[2]))):
        ax.imshow(get_slice(disp.vol8, axis, int(k)), cmap="gray", aspect=_aspect(spacing, axis), interpolation="lanczos")
        for i, (p, m) in enumerate(masks.items()):
            col = COLORS[i % len(COLORS)]
            if m.any():
                ax.contour(get_slice(m, axis, int(k)).astype(float), levels=[0.5], colors=[col], linewidths=1.6)
            if p in gts and gts[p].any():
                ax.contour(get_slice(gts[p], axis, int(k)).astype(float), levels=[0.5], colors=["white"],
                           linewidths=1.0, linestyles="dashed")
        ax.set_title(f"{axis} slice {int(k) + 1}", color="white", fontsize=11)
        ax.axis("off")
    handles = [plt.Line2D([], [], color=COLORS[i % len(COLORS)], lw=2, label=p) for i, p in enumerate(masks)]
    if gts:
        handles.append(plt.Line2D([], [], color="white", lw=1, ls="--", label="ground truth"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, labelcolor="white", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=110, facecolor="black")
    plt.close(fig)


def keyframes(path: Path, vol, spacing, modality, window: str, kfs: list, title: str, max_n: int = 24) -> None:
    """The CROP of every traced keyframe (rendered as the model saw it) with the model's points and the spline through
    them; absent keyframes are marked."""
    kfs = sorted(kfs, key=lambda k: (k.get("track", 0), k["z"]))
    if len(kfs) > max_n:
        kfs = [kfs[i] for i in np.linspace(0, len(kfs) - 1, max_n).round().astype(int)]
    if not kfs:
        return
    disp = make_display(vol, modality, spacing, window)
    cols = min(6, len(kfs))
    rows = int(np.ceil(len(kfs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows + 0.5), facecolor="black", squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, k in zip(axes.ravel(), kfs):
        g = ViewGeom.from_dict(k["view"])
        img, _ = render(disp, "axial", k["z"], crop=k["crop"], long_side=max(g.out_size))
        ax.imshow(np.asarray(img), cmap="gray")
        for lp in k.get("loops_view") or []:
            curve = closed_spline(lp["points"])
            ax.plot(curve[:, 0], curve[:, 1], color="#ffd400" if lp["role"] == "outer" else "#00e5ff", lw=1.3)
            pts = np.asarray(lp["points"])
            ax.plot(pts[:, 0], pts[:, 1], "o", ms=2.2, color="#ff3b30")
        state = "present" if k["present"] else ("absent" if k.get("answered", True) else "no answer")
        ax.set_title(f"z={k['z'] + 1}{' part ' + str(k['track'] + 1) if k.get('track') else ''}: {state}",
                     color="white", fontsize=8)
    fig.suptitle(f'"{title}": keyframe crops traced by the MLLM (red: its points, yellow: spline through them)',
                 color="white", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100, facecolor="black")
    plt.close(fig)


def surface(path: Path, masks: dict, spacing, gts: dict) -> None:
    """3D surfaces (marching cubes) of the predicted masks, next to the ground truth when given."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage.measure import marching_cubes
    sets = [("prediction", masks)] + ([("ground truth", gts)] if gts else [])
    fig = plt.figure(figsize=(6 * len(sets), 6))
    lo, hi = None, None
    for j, (name, ms) in enumerate(sets):
        ax = fig.add_subplot(1, len(sets), j + 1, projection="3d")
        for i, (p, m) in enumerate(ms.items()):
            if m.sum() < 8:
                continue
            st = [max(1, int(np.ceil(n / 160))) for n in m.shape]       # keep the mesh light
            sub = m[::st[0], ::st[1], ::st[2]]
            sp = tuple(s * k for s, k in zip(spacing, st))
            v, f, _, _ = marching_cubes(np.pad(sub, 1).astype(np.float32), 0.5, spacing=sp)
            v = v[:, [2, 1, 0]] * np.array([1, -1, 1])                 # x right, anterior up, z up
            tri = v[f]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            shade = 0.3 + 0.7 * np.abs(n @ np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]))
            rgb = np.array(matplotlib.colors.to_rgb(COLORS[list(masks).index(p) % len(COLORS)]))
            ax.add_collection3d(Poly3DCollection(tri, facecolors=np.clip(shade[:, None] * rgb, 0, 1), edgecolor="none"))
            lo = v.min(0) if lo is None else np.minimum(lo, v.min(0))
            hi = v.max(0) if hi is None else np.maximum(hi, v.max(0))
        ax.set_title(name)
        ax.set_axis_off()
    if lo is not None:
        ctr, r = (lo + hi) / 2, (hi - lo).max() / 2
        for ax in fig.axes:
            ax.set_xlim(ctr[0] - r, ctr[0] + r)
            ax.set_ylim(ctr[1] - r, ctr[1] + r)
            ax.set_zlim(ctr[2] - r, ctr[2] + r)
            ax.view_init(elev=20, azim=-60)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_all(out: Path, vol, spacing, modality, res: dict, gts: dict) -> None:
    masks = res["masks"]
    windows = {p: res["plans"][p]["window"] for p in masks}
    planes(out / "planes.png", vol, spacing, modality, masks, {p: g for p, g in gts.items() if p in masks}, windows)
    surface(out / "surface.png", masks, spacing, {p: g for p, g in gts.items() if p in masks})
    for p, r in res["targets"].items():
        keyframes(out / f"keyframes_{slug(p)}.png", vol, spacing, modality, windows[p], r["keyframes"], p)
