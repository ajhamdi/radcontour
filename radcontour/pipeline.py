"""The four stages end to end, and the default configuration behind the paper's main results.

  1 plan      one call, three overview views: per target the display window, appearance, location,
              confounders, multiplicity (single / multiple parts), shape (solid / shell / tubular / branching), size
  2 localize  coarse: one call per display window, sparse axial views + coronal + sagittal context -> boxes;
              fine: per target, dense axial slices over the coarse extent (whole body for multi-part targets) -> boxes
  3 contour   per target, keyframes over the extent (+ one probe beyond each end), <= 8 per call, each shown as a
              FULL slice with the crop outlined + a zoomed CROP -> closed loops or "absent"; growth while an end
              keyframe is present; two extra keyframes in every gap; keyframes whose loop touches the crop border
              are traced again on an enlarged crop
  4 assemble  signed-distance blending of the keyframe masks per part, then intensity snapping (no call)

Every model call goes through ``llm.Recorder``: it is stored in <out-dir>/records and reused when its inputs match.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import llm
from . import stages
from .geometry import (assemble, inplane_box, keyframe_masks, link_tracks, mask_box, mask_diameter, pick_keyframes,
                      snap, target_extent, union_box)
from .volume import (body_center, body_extent, crop_region, make_display, overview_views, pixel_aspect,
                     sample_indices)


@dataclass
class Config:
    """The default configuration, as used for the paper's main results."""
    effort: str | None = None        # effort of the plan / localization calls (None = the model's default)
    contour_effort: str = "xhigh"    # effort of the contour calls
    n_views: int = 16                # coarse localization: at least this many axial views ...
    max_views: int = 48              # ... at most this many, spaced <= size_frac x the planned size s
    size_frac: float = 0.5
    view_long_side: int = 768        # px, localization views
    fine_mm: float = 8.0             # fine localization: slices <= min(fine_mm, s / 2) apart ...
    fine_max: int = 24               # ... <= 24 per call (3 calls at most for multi-part targets)
    fine_chunks: int = 3
    fine_pad: float = 1.0            # fine search range = coarse extent +/- one coarse view spacing
    keyframe_mm: float = 8.0         # keyframes <= min(keyframe_mm, s / 2) apart ...
    kmin: int = 3                    # ... 3 to 16 per single structure
    kmax: int = 16
    kmax_track: int = 6              # keyframes per part of a multi-part target ...
    max_keyframes: int = 64          # ... and per target in all
    max_tracks: int = 40             # parts traced per target, largest first
    kf_sub: int = 2                  # extra keyframes in every gap between traced keyframes
    contour_chunk: int = 8           # keyframes per contour call (balanced)
    grow_rounds: int = 3             # extent growth: probe one step further while an end keyframe is present
    recrop: bool = True              # re-trace keyframes whose loop touches the crop border on an enlarged crop
    crop_frac: float = 0.3           # crop margin: 30 % of the box, at least 8 mm, crop at least 24 mm
    crop_px: int = 1024              # long side of the CROP images
    full_px: int = 448               # long side of the FULL images
    snap: bool = True
    parallel_targets: int = 8


def size_mm(plan: dict) -> float:
    """Planned size used for sampling: only solid targets densify it (a shell's or a tube's size is its thickness)."""
    if plan.get("shape", "solid") != "solid":
        return 50.0
    try:
        return max(10.0, float(plan.get("size_mm", 50.0)))
    except (TypeError, ValueError):
        return 50.0


def slug(p: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in p.strip().lower()).strip("_")


def run(vol: np.ndarray, spacing: tuple, modality: str, prompts: list, rec: llm.Recorder, cfg: Config,
        sequence: str | None = None, log=print) -> dict:
    """-> {"masks": {prompt: (Z, Y, X) bool}, "plans", "targets": {prompt: info + keyframes}}."""
    Z, Y, X = vol.shape
    aspect = pixel_aspect(spacing, "axial")

    # ---- 1. plan ---------------------------------------------------------------------------------------------
    center = body_center(vol, modality)
    overview = overview_views(make_display(vol, modality, spacing, "soft_tissue"), center, modality)
    plans = stages.plan(rec, prompts, modality=modality, sequence=sequence, overview=overview, effort=cfg.effort)
    for p in prompts:
        log(f"plan  {p!r}: {json.dumps(plans[p])}")

    # ---- 2a. coarse localization, one call per display window -------------------------------------------------
    z0b, z1b = body_extent(vol, modality)
    groups: dict = {}
    for p in prompts:
        groups.setdefault(plans[p]["window"], []).append(p)
    displays, dets, view_spacing = {}, {}, {}
    for win, members in sorted(groups.items()):
        step_mm = max(spacing[0], cfg.size_frac * min(size_mm(plans[p]) for p in members))
        n = int(np.clip(np.ceil((z1b - z0b + 1) * spacing[0] / step_mm), cfg.n_views, cfg.max_views))
        axial = sample_indices(z0b, z1b, n)
        displays[win] = make_display(vol, modality, spacing, win)
        found = stages.localize(rec, f"localize_{win}", displays[win], members, plans, modality=modality,
                                sequence=sequence, axial_idx=axial, ctx_center=center, effort=cfg.effort,
                                long_side=cfg.view_long_side)
        for p in members:
            dets[p] = found[p]
            view_spacing[p] = float(np.median(np.diff(axial))) if len(axial) > 1 else float(Z)
        log(f"localize [{win}] {len(axial)} axial views: " + ", ".join(f"{p!r} {len(found[p])} boxes" for p in members))

    # ---- 3. contour helpers ----------------------------------------------------------------------------------
    efforts = rec.be.fallback_efforts(cfg.contour_effort, cfg.effort)

    def contour_chunks(p, kfs, stage):
        out = []
        if not kfs:
            return out
        size = int(np.ceil(len(kfs) / np.ceil(len(kfs) / cfg.contour_chunk)))     # balanced: 20 -> 7 + 7 + 6
        for ci in range(0, len(kfs), size):
            out += stages.contour(rec, f"{stage}{ci // size:02d}__{slug(p)}", displays[plans[p]["window"]], p, plans[p],
                                  kfs[ci:ci + size], modality=modality, sequence=sequence, effort=cfg.contour_effort,
                                  efforts=efforts, crop_long_side=cfg.crop_px, context_long_side=cfg.full_px)
        return out

    def kf_for(z, box, track=0):
        return {"z": int(z), "crop": crop_region(box, (Y, X), aspect, frac=cfg.crop_frac), "track": track}

    def touching(k, frac=0.02):
        """Crop sides a present keyframe's loops come within 2 % of (the target may continue outside the crop)."""
        if not k.get("present") or not k.get("loops_view"):
            return []
        W, H = k["view"]["out_size"]
        pts = np.concatenate([np.asarray(lp["points"], float) for lp in k["loops_view"]])
        m = frac * max(W, H)
        return [s for s, hit in (("left", pts[:, 0] <= m), ("right", pts[:, 0] >= W - m), ("top", pts[:, 1] <= m),
                                 ("bottom", pts[:, 1] >= H - m)) if hit.any()]

    def expanded(k, sides, grow=0.5):
        r0, c0, r1, c1 = k["crop"]
        h, w = r1 - r0, c1 - c0
        return [max(0.0, r0 - (grow * h if "top" in sides else 0)), max(0.0, c0 - (grow * w if "left" in sides else 0)),
                min(float(Y), r1 + (grow * h if "bottom" in sides else 0)),
                min(float(X), c1 + (grow * w if "right" in sides else 0))]

    def trace(p, tracks, parts, ext, fine_spacing):
        pl = plans[p]
        kf_mm = max(spacing[0], min(cfg.keyframe_mm, cfg.size_frac * size_mm(pl)))
        kmax_track = max(2, min(cfg.kmax_track, cfg.max_keyframes // max(1, len(tracks))))
        kfs, steps = [], {}
        for tid, tr in enumerate(tracks):
            if parts:                                     # each part: its own z range
                zs = [d["index"] for d in tr]
                kz = pick_keyframes(max(0.0, min(zs) - fine_spacing / 2), min(Z - 1.0, max(zs) + fine_spacing / 2),
                                    spacing[0], kf_mm, 1, kmax_track)
            else:
                kz = pick_keyframes(ext[0], ext[1], spacing[0], kf_mm, cfg.kmin, cfg.kmax)
            steps[tid] = int(max(1, np.median(np.diff(kz)) if len(kz) > 1 else round(kf_mm / spacing[0])))
            kz = sorted(set(kz) | {max(0, kz[0] - steps[tid]), min(Z - 1, kz[-1] + steps[tid])})   # + end probes
            for z in kz:
                box = inplane_box(tr, z, (Y, X))
                if box is not None:
                    kfs.append(kf_for(z, box, tid))
        kfs = [k for k in kfs if k["crop"][2] - k["crop"][0] >= 2 and k["crop"][3] - k["crop"][1] >= 2]
        if not kfs:
            return None
        keyframes = contour_chunks(p, kfs, "contour")
        for rnd in range(cfg.grow_rounds):               # growth: while an end keyframe is present, probe further
            probes = []
            for tid in steps:
                mine = sorted((k for k in keyframes if k["track"] == tid), key=lambda k: k["z"])
                for end, d in ((mine[0], -1), (mine[-1], +1)) if mine else ():
                    znew = end["z"] + d * steps[tid]
                    if end["present"] and 0 <= znew < Z and all(k["z"] != znew for k in mine):
                        m = keyframe_masks([end], (Y, X)).get(end["z"])
                        box = mask_box(m) if m is not None else None
                        if box is not None:
                            probes.append(kf_for(znew, box, tid))
            if not probes:
                break
            keyframes += contour_chunks(p, probes, f"grow{rnd + 1}_")
        if cfg.kf_sub > 0:                                # extra keyframes in every gap next to a present keyframe
            extra = []
            for tid in steps:
                mine = sorted((k for k in keyframes if k["track"] == tid), key=lambda k: k["z"])
                have = {k["z"] for k in mine}
                for a, b in zip(mine[:-1], mine[1:]):
                    if not (a["present"] or b["present"]) or b["z"] - a["z"] < 2:
                        continue
                    km = keyframe_masks([k for k in (a, b) if k["present"]], (Y, X))
                    box = union_box([mask_box(m) for m in km.values() if m is not None and m.any()])
                    if box is None:
                        continue
                    for j in range(1, cfg.kf_sub + 1):
                        z = int(round(a["z"] + j * (b["z"] - a["z"]) / (cfg.kf_sub + 1)))
                        if z not in have:
                            have.add(z)
                            extra.append(kf_for(z, box, tid))
            keyframes += contour_chunks(p, extra, "subcontour")
        if cfg.recrop:                                    # loops touching the crop border: trace again, larger crop
            redo = [(i, s) for i, s in ((i, touching(k)) for i, k in enumerate(keyframes)) if s]
            if redo:
                more = contour_chunks(p, [{"z": keyframes[i]["z"], "crop": expanded(keyframes[i], s),
                                           "track": keyframes[i]["track"]} for i, s in redo], "recontour")
                for (i, _), k2 in zip(redo, more):
                    if k2["answered"]:
                        keyframes[i] = {**k2, "recropped": True}
        return sorted(keyframes, key=lambda k: (k["track"], k["z"]))

    # ---- 2b + 3, per target ----------------------------------------------------------------------------------
    def do_target(p):
        pl = plans[p]
        vs = view_spacing[p]
        ext = target_extent(dets[p], Z, vs)
        tdets, fine_spacing = dets[p], vs
        multiple = pl["multiplicity"] == "multiple"
        if multiple or ext is None:                       # parts can be anywhere / coarse call missed it: whole body
            lo, hi = z0b, z1b
        else:
            lo = max(z0b, int(np.floor(ext[0] - cfg.fine_pad * vs)))
            hi = min(z1b, int(np.ceil(ext[1] + cfg.fine_pad * vs)))
        fine_mm = max(spacing[0], min(cfg.fine_mm, cfg.size_frac * size_mm(pl)))
        cap = cfg.fine_max * (cfg.fine_chunks if (multiple or ext is None) else 1)
        n = int(np.clip(np.ceil((hi - lo) * spacing[0] / fine_mm) + 1, 4, cap))
        z_list = sorted({int(v) for v in np.round(np.linspace(lo, hi, n))})
        fdets = []
        for ci in range(0, len(z_list), cfg.fine_max):
            fdets += stages.localize_fine(rec, f"fine{ci // cfg.fine_max:02d}__{slug(p)}", displays[pl["window"]], p, pl,
                                          z_list[ci:ci + cfg.fine_max], modality=modality, sequence=sequence,
                                          effort=cfg.effort, long_side=cfg.view_long_side)
        fs = float(np.median(np.diff(z_list))) if len(z_list) > 1 else vs
        fext = target_extent(fdets, Z, fs)
        if fext is not None:
            ext, tdets, fine_spacing = fext, fdets, fs
        info = {"fine_slices": len(z_list), "fine_boxes": len(fdets)}
        if ext is None:
            return p, {**info, "found": False, "keyframes": []}
        axial = [d for d in tdets if d["axis"] == "axial"]
        if multiple and axial:                            # one track per part, largest first
            area = lambda t: sum((d["box_slice"][2] - d["box_slice"][0]) * (d["box_slice"][3] - d["box_slice"][1]) for d in t)
            tracks = sorted(link_tracks(axial, max_gap=2.0 * fine_spacing), key=lambda t: -area(t))[:cfg.max_tracks]
        else:
            tracks = [tdets]
        kfs = trace(p, tracks, bool(multiple and axial), ext, fine_spacing)
        if kfs is None:
            return p, {**info, "found": False, "keyframes": []}
        log(f"contour {p!r}: {len(tracks)} part(s), {len(kfs)} keyframes, "
            f"{sum(k['present'] for k in kfs)} present")
        return p, {**info, "found": True, "extent": [float(ext[0]), float(ext[1])], "parts": len(tracks), "keyframes": kfs}

    with ThreadPoolExecutor(max_workers=max(1, cfg.parallel_targets)) as pool:
        results = dict(pool.map(do_target, prompts))

    # ---- 4. assemble + snap ----------------------------------------------------------------------------------
    masks = {}
    for p in prompts:
        r = results[p]
        m = assemble(r["keyframes"], vol.shape, spacing) if r["found"] else np.zeros(vol.shape, bool)
        if cfg.snap and m.any():
            band = float(np.clip(0.08 * mask_diameter(m, spacing), 1.0, 8.0))
            m, r["snap"] = snap(vol, m, spacing, band_mm=band, min_sep=0.5)
        masks[p] = m
        r["voxels"] = int(m.sum())
    return {"masks": masks, "plans": plans, "targets": results}


# --------------------------------------------------------------------------------------------------------------
# Presets and overrides (the defaults above are the paper's; these trade accuracy for cost or for small servers)
# --------------------------------------------------------------------------------------------------------------
PRESETS = {
    "paper": {},                                          # the configuration of the paper's main results
    "fast": {"kf_sub": 0, "contour_effort": "high"},      # about a third fewer calls and cheaper ones; ~1-3 Dice lower
}


def make_config(preset: str = "paper", max_images: int | None = None, **overrides) -> Config:
    """A Config from a preset, an optional cap on images per call (for local servers with a small context or an image
    limit), and field overrides (any Config field, e.g. kf_sub=0, crop_px=768)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = Config(**PRESETS[preset])
    if max_images:
        n = max(4, int(max_images))
        cfg.max_views = max(4, n - 2)                     # + one coronal and one sagittal context view
        cfg.n_views = min(cfg.n_views, cfg.max_views)
        cfg.fine_max = n
        cfg.contour_chunk = max(1, n // 2)                # two images (FULL + CROP) per keyframe
    fields = set(asdict(cfg))
    for k, v in overrides.items():
        if v is None:
            continue
        if k not in fields:
            raise ValueError(f"unknown setting {k!r}; settings: {', '.join(sorted(fields))}")
        setattr(cfg, k, v)
    return cfg


def parse_setting(text: str) -> tuple:
    """'kf_sub=0' -> ('kf_sub', 0) with the type of the Config field."""
    if "=" not in text:
        raise ValueError(f"expected key=value, got {text!r}")
    k, v = (s.strip() for s in text.split("=", 1))
    default = getattr(Config(), k, None)
    if k not in asdict(Config()):
        raise ValueError(f"unknown setting {k!r}; settings: {', '.join(sorted(asdict(Config())))}")
    if isinstance(default, bool):
        return k, v.lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return k, int(v)
    if isinstance(default, float):
        return k, float(v)
    return k, (None if v.lower() in ("none", "") else v)
