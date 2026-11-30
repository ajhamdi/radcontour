"""Geometry without any model call: boxes, closed curves, keyframes, 3D assembly and intensity snapping.

  curves    a loop of n points p_j is turned into the closed interpolating cubic spline through them
            (periodic, chord-length parameterized) and rasterized; "hole" loops are carved out of "outer" ones
  extent    the z range of a target from its axial boxes (+/- half the view spacing)
  keyframes slices spread over the extent, plus one probe beyond each end
  assembly  every keyframe mask -> signed distance map (mm); linear blending between consecutive present
            keyframes; next to an absent keyframe (or past the last keyframe) the shape shrinks to nothing halfway
  snapping  voxels within a band b of the assembled surface take the side (inside / outside) whose robust intensity
            model fits them better; b = clip(0.08 x the mask's median cross-section diameter, 1, 8) mm
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline

from .volume import ViewGeom


# --------------------------------------------------------------------------- #
# Boxes                                                                        #
# --------------------------------------------------------------------------- #
def order_box(b) -> list:
    x1, y1, x2, y2 = (float(v) for v in b)
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def clamp_box(b, size) -> list | None:
    W, H = size
    x1, y1, x2, y2 = order_box(b)
    x1, x2, y1, y2 = np.clip(x1, 0, W), np.clip(x2, 0, W), np.clip(y1, 0, H), np.clip(y2, 0, H)
    return None if x2 - x1 < 1 or y2 - y1 < 1 else [float(x1), float(y1), float(x2), float(y2)]


def union_box(boxes) -> list | None:
    boxes = [order_box(b) for b in boxes if b is not None]
    if not boxes:
        return None
    a = np.array(boxes)
    return [float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 2].max()), float(a[:, 3].max())]


def box_iou(a, b) -> float:
    a, b = order_box(a), order_box(b)
    iw, ih = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mask_box(m: np.ndarray) -> list | None:
    ys, xs = np.nonzero(m)
    return None if ys.size == 0 else [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


# --------------------------------------------------------------------------- #
# Closed curves                                                                #
# --------------------------------------------------------------------------- #
def closed_spline(pts, n: int | None = None) -> np.ndarray:
    """Samples of the closed C2 cubic spline through *pts* (the curve passes through every point)."""
    pts = np.asarray(pts, float)
    keep = [0] + [i for i in range(1, len(pts)) if np.linalg.norm(pts[i] - pts[i - 1]) > 1e-6]
    pts = pts[keep]
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) <= 1e-6:
        pts = pts[:-1]
    if len(pts) < 4:
        return np.vstack([pts, pts[:1]])
    n = n or int(np.clip(24 * len(pts), 64, 4000))
    closed = np.vstack([pts, pts[:1]])
    t = np.concatenate([[0.0], np.cumsum(np.maximum(np.linalg.norm(np.diff(closed, axis=0), axis=1), 1e-6))])
    return CubicSpline(t, closed, bc_type="periodic", axis=0)(np.linspace(0.0, t[-1], n))


def fill_polygon(poly: np.ndarray, shape_hw: tuple) -> np.ndarray:
    H, W = shape_hw
    img = Image.new("1", (W, H), 0)
    if len(poly) >= 3:     # (x, y) are pixel centres; PIL samples corners
        ImageDraw.Draw(img).polygon([(float(x) + 0.5, float(y) + 0.5) for x, y in poly], fill=1, outline=1)
    return np.asarray(img, dtype=bool)


def valid_loops(loops) -> list:
    """Model loops -> [{"role": "outer" | "hole", "points": [[x, y], ...]}] with >= 3 points each."""
    out = []
    for lp in loops if isinstance(loops, list) else []:
        if isinstance(lp, dict):
            pts, role = lp.get("points") or [], "hole" if str(lp.get("role", "outer")).lower() == "hole" else "outer"
        elif isinstance(lp, list):
            pts, role = lp, "outer"
        else:
            continue
        clean = []
        for p in pts:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    clean.append([float(p[0]), float(p[1])])
                except (TypeError, ValueError):
                    pass
        if len(clean) >= 3:
            out.append({"role": role, "points": clean})
    return out


def loops_to_mask(loops: list, shape_hw: tuple, to_slice=None) -> np.ndarray:
    """Rasterize loops on an (H, W) slice grid; the spline is sampled in the model's own image, then mapped."""
    mask, holes = np.zeros(shape_hw, bool), np.zeros(shape_hw, bool)
    for lp in loops:
        poly = closed_spline(lp["points"])
        region = fill_polygon(to_slice(poly) if to_slice else poly, shape_hw)
        if lp["role"] == "hole":
            holes |= region
        else:
            mask |= region
    return mask & ~holes


def signed_distance(m: np.ndarray, sampling=None) -> np.ndarray:
    """Positive inside, negative outside, in mm (the paper's phi with the opposite sign)."""
    if not m.any():
        return np.full(m.shape, -1e4, np.float32)
    if m.all():
        return np.full(m.shape, 1e4, np.float32)
    return (ndi.distance_transform_edt(m, sampling=sampling) - ndi.distance_transform_edt(~m, sampling=sampling)
            ).astype(np.float32)


# --------------------------------------------------------------------------- #
# Extent, in-plane boxes, keyframes, tracks                                    #
# --------------------------------------------------------------------------- #
def target_extent(dets: list, Z: int, view_spacing: float) -> tuple | None:
    """(z0, z1) of a target: its axial boxes +/- half the view spacing, united with its coronal / sagittal boxes' rows."""
    ranges = []
    zs = sorted({d["index"] for d in dets if d["axis"] == "axial"})
    if zs:
        ranges.append((zs[0] - view_spacing / 2.0, zs[-1] + view_spacing / 2.0))
    for d in dets:
        if d["axis"] in ("coronal", "sagittal"):
            _, r1, _, r2 = d["box_slice"]                  # display rows: superior at the top
            ranges.append((Z - 1 - max(r1, r2), Z - 1 - min(r1, r2)))
    if not ranges:
        return None
    z0, z1 = max(0.0, min(r[0] for r in ranges)), min(Z - 1.0, max(r[1] for r in ranges))
    return (z0, z1) if z1 >= z0 else None


def inplane_box(dets: list, z: float, shape_yx: tuple) -> list | None:
    """Box at slice z: union of the boxes on the nearest localized axial slices below and above."""
    axial = [d for d in dets if d["axis"] == "axial"]
    zs = sorted({d["index"] for d in axial})
    if zs:
        pick = {v for v in ([max([v for v in zs if v <= z], default=None)] + [min([v for v in zs if v >= z], default=None)])
                if v is not None}
        return union_box([d["box_slice"] for d in axial if d["index"] in pick])
    Y, X = shape_yx                                        # only coronal / sagittal boxes
    cor = [d["box_slice"] for d in dets if d["axis"] == "coronal"]
    sag = [d["box_slice"] for d in dets if d["axis"] == "sagittal"]
    xs = union_box(cor) if cor else [0, 0, X, Y]
    ys = union_box(sag) if sag else [0, 0, Y, Y]
    return [xs[0], ys[0], xs[2], ys[2]]


def pick_keyframes(z0: float, z1: float, slice_mm: float, keyframe_mm: float = 8.0, kmin: int = 3, kmax: int = 16) -> list:
    k = int(np.clip(np.ceil((z1 - z0) * slice_mm / max(keyframe_mm, 1e-3)) + 1, kmin, kmax))
    k = max(1, min(k, int(np.floor(z1) - np.ceil(z0)) + 1))
    return sorted({int(v) for v in np.round(np.linspace(z0, z1, k)).astype(int)})


def link_tracks(dets: list, max_gap: float) -> list:
    """Axial boxes of a multi-part target -> tracks (one per part), greedily in slice order: a box joins the track whose
    last box (at most max_gap slices below) overlaps it (IoU >= 0.05) or has its centre within 0.6 x the larger diagonal."""
    centre = lambda b: np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])
    diag = lambda b: float(np.hypot(b[2] - b[0], b[3] - b[1]))
    axial = sorted((d for d in dets if d["axis"] == "axial"), key=lambda d: d["index"])
    tracks: list = []
    for z in sorted({d["index"] for d in axial}):
        here = [d for d in axial if d["index"] == z]
        pairs = []
        for di, d in enumerate(here):
            for ti, t in enumerate(tracks):
                last = t[-1]
                if z - last["index"] > max_gap or last["index"] == z:
                    continue
                iou = box_iou(last["box_slice"], d["box_slice"])
                dist = float(np.linalg.norm(centre(last["box_slice"]) - centre(d["box_slice"])))
                if iou >= 0.05 or dist <= 0.6 * max(diag(last["box_slice"]), diag(d["box_slice"])):
                    pairs.append((iou - 1e-3 * dist, di, ti))
        used_d, used_t = set(), set()
        for _, di, ti in sorted(pairs, reverse=True):
            if di not in used_d and ti not in used_t:
                tracks[ti].append(here[di])
                used_d.add(di)
                used_t.add(ti)
        tracks += [[d] for di, d in enumerate(here) if di not in used_d]
    return tracks


# --------------------------------------------------------------------------- #
# 3D assembly                                                                  #
# --------------------------------------------------------------------------- #
def keyframe_masks(kfs: list, shape_yx: tuple) -> dict:
    """{z: slice mask, or None where the model said absent}; unanswered keyframes are left out."""
    out = {}
    for k in kfs:
        if not k.get("answered", True):
            continue
        if not k.get("present"):
            out[int(k["z"])] = None
            continue
        g = ViewGeom.from_dict(k["view"])
        m = loops_to_mask(k["loops_view"], shape_yx, to_slice=g.to_slice)
        out[int(k["z"])] = m if m.any() else None
    return out


def interpolate(key: dict, shape_zyx: tuple, spacing: tuple) -> np.ndarray:
    """Keyframe masks {z: mask | None} -> (Z, Y, X) mask by signed-distance blending (Eq. 3 of the paper)."""
    Z, Y, X = shape_zyx
    vol = np.zeros(shape_zyx, bool)
    present = {z: m for z, m in key.items() if m is not None}
    if not present:
        return vol
    acc = np.logical_or.reduce(list(present.values()))
    ys, xs = np.nonzero(acc)
    y0, y1, x0, x1 = max(0, ys.min() - 8), min(Y, ys.max() + 9), max(0, xs.min() - 8), min(X, xs.max() + 9)
    sdf = {z: signed_distance(m[y0:y1, x0:x1], sampling=spacing[1:]) for z, m in present.items()}

    def put(z, field):
        if 0 <= z < Z:
            vol[z, y0:y1, x0:x1] |= field > 0

    def cap(z_from, z_to, s):           # shrink shape s from z_from to nothing at z_to
        span = z_to - z_from
        if abs(span) < 1e-6:
            return
        r, step, z = float(s.max()), 1 if span > 0 else -1, z_from + (1 if span > 0 else -1)
        while (z - z_from) * step < abs(span):
            put(z, s - (z - z_from) / span * r)
            z += step

    zs = sorted(key)
    for z in present:
        put(z, sdf[z])
    for za, zb in zip(zs[:-1], zs[1:]):
        a, b = key[za], key[zb]
        if a is not None and b is not None:
            for z in range(za + 1, zb):
                lam = (z - za) / (zb - za)
                put(z, (1 - lam) * sdf[za] + lam * sdf[zb])
        elif a is not None:
            cap(za, za + (zb - za) / 2.0, sdf[za])
        elif b is not None:
            cap(zb, zb - (zb - za) / 2.0, sdf[zb])
    half = max(1.0, float(np.median(np.diff(zs))) / 2.0) if len(zs) > 1 else 1.0
    if key[zs[0]] is not None:
        cap(zs[0], zs[0] - half, sdf[zs[0]])
    if key[zs[-1]] is not None:
        cap(zs[-1], zs[-1] + half, sdf[zs[-1]])
    return vol


def assemble(kfs: list, shape_zyx: tuple, spacing: tuple) -> np.ndarray:
    """Keyframe records -> 3D mask; each track (part) is interpolated on its own and the parts are united."""
    vol = np.zeros(shape_zyx, bool)
    by_track: dict = {}
    for k in kfs:
        by_track.setdefault(k.get("track", 0), []).append(k)
    for recs in by_track.values():
        vol |= interpolate(keyframe_masks(recs, shape_zyx[1:]), shape_zyx, spacing)
    return vol


# --------------------------------------------------------------------------- #
# Intensity snapping (Eq. 4 of the paper)                                      #
# --------------------------------------------------------------------------- #
def mask_diameter(m: np.ndarray, spacing: tuple) -> float:
    """Equivalent-circle diameter (mm) of the median non-empty axial cross-section."""
    areas = m.reshape(m.shape[0], -1).sum(axis=1)
    areas = areas[areas > 0]
    return float(2.0 * np.sqrt(np.median(areas) * spacing[1] * spacing[2] / np.pi)) if len(areas) else 0.0


def snap(vol: np.ndarray, mask: np.ndarray, spacing: tuple, band_mm: float, ring_mm: float = 6.0,
         min_sep: float = 0.5) -> tuple:
    """Reassign voxels within band_mm of the surface to the side whose robust intensity model fits better.
    Inside model: the mask beyond the band; outside model: a ring_mm shell beyond the band. Skipped when the two are
    not separable (|d'| < min_sep). -> (mask, info)"""
    if not mask.any():
        return mask, {"applied": False, "why": "empty"}
    pad = [int(np.ceil((ring_mm + band_mm) / s)) + 1 for s in spacing]
    idx = [np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    sl = tuple(slice(max(0, i[0] - p), min(n, i[-1] + 1 + p)) for i, p, n in zip(idx, pad, mask.shape))
    m, v = mask[sl], vol[sl].astype(np.float32)
    din, dout = ndi.distance_transform_edt(m, sampling=spacing), ndi.distance_transform_edt(~m, sampling=spacing)
    core = din > band_mm
    if core.sum() < 20:                                   # thin target: the inner half is the core
        core = din > 0.5 * din.max()
    ring = (dout > band_mm) & (dout <= band_mm + ring_mm)
    if core.sum() < 10 or ring.sum() < 10:
        return mask, {"applied": False, "why": "too small"}
    ci, co = v[core], v[ring]
    mu_i, mu_o = np.median(ci), np.median(co)
    s_i = 1.4826 * np.median(np.abs(ci - mu_i)) + 1e-3
    s_o = 1.4826 * np.median(np.abs(co - mu_o)) + 1e-3
    sep = abs(mu_i - mu_o) / np.sqrt(0.5 * (s_i ** 2 + s_o ** 2))
    info = {"band_mm": round(band_mm, 2), "separability": round(float(sep), 3)}
    if sep < min_sep:
        return mask, {**info, "applied": False, "why": "not separable"}
    band = ((din <= band_mm) & m) | ((dout <= band_mm) & ~m)
    inside = np.abs(v - mu_i) / s_i + np.log(s_i) < np.abs(v - mu_o) / s_o + np.log(s_o)
    new = core | (band & inside) | (m & ~band)
    new = ndi.binary_closing(ndi.binary_opening(new, structure=np.ones((1, 3, 3), bool)), structure=np.ones((1, 3, 3), bool))
    lab, n = ndi.label(new)
    if n > 1:                                            # keep the components that hold core voxels
        keep = np.unique(lab[core & new])
        new = np.isin(lab, keep[keep > 0])
    out = mask.copy()
    out[sl] = new
    return out, {**info, "applied": True}
