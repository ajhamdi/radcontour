"""The four LLM stages: plan, coarse localization, fine localization, keyframe contouring.

Each function renders the views, fills the prompt, makes one call through ``llm.Recorder`` (so the call is stored
and can be replayed) and parses the reply. Boxes and loops come back in the pixels of the image they refer to and are
mapped to slice coordinates (col = x, row = y of the display slice) through each view's ``ViewGeom``.
"""

from __future__ import annotations

import numpy as np

from . import llm
from . import prompts as P
from .geometry import clamp_box, valid_loops
from .volume import Display, ViewGeom, caption, context_image, n_slices, render


def modality_text(modality: str, sequence: str | None) -> str:
    if modality == "CT":
        return "CT"
    if modality == "PET":
        return "FDG PET (brighter = higher tracer uptake)"
    return f"MRI ({sequence})" if sequence else "MRI"


def confounder_note(plan: dict) -> str:
    return f" Do not confuse it with: {plan['confounders']}" if plan.get("confounders") else ""


def _to_slice(g: ViewGeom, box) -> list:
    p = g.to_slice(np.array([[box[0], box[1]], [box[2], box[3]]]))
    return [round(float(v), 2) for v in (p[0, 0], p[0, 1], p[1, 0], p[1, 1])]


# --------------------------------------------------------------------------- #
# 1. Plan                                                                      #
# --------------------------------------------------------------------------- #
def plan(rec: llm.Recorder, targets: list, *, modality: str, sequence: str | None, overview: list,
         effort: str | None) -> dict:
    """{prompt: {window, appearance, location, multiplicity, shape, size_mm, confounders}} from one call that sees
    three overview views of the scan."""
    if modality == "CT":
        rule = ("the CT display window that best shows this target's boundary, one of: "
                + ", ".join(f"{k} ({v})" for k, v in P.WINDOW_CHOICES.items()))
    else:
        rule = '"auto" (intensity windowing is automatic for this modality)'
    ov = (f"The {len(overview)} images above are overview views of THIS scan ("
          + P.ORIENTATION["axial"].split(":")[0] + "; coronal / sagittal with superior at the top).\n")
    text = P.PLAN.format(modality=modality_text(modality, sequence), window_rule=rule, region="", overview=ov,
                         targets="\n".join(f'{i + 1}. "{t}"' for i, t in enumerate(targets)))
    r = rec.ask("plan", text, overview, effort, max_tokens=16000)
    items = {}
    for t in llm.parse_json(r["reply"]).get("targets") or []:
        if isinstance(t, dict):
            try:
                items[int(t.get("id", -1))] = t
            except (TypeError, ValueError):
                pass
    out = {}
    for i, p in enumerate(targets):
        t = items.get(i + 1, {})
        win = str(t.get("window", "")).strip().lower()
        win = (win if win in P.CT_WINDOWS else "soft_tissue") if modality == "CT" else "auto"
        try:
            size = float(t.get("size_mm", 50.0))
        except (TypeError, ValueError):
            size = 50.0
        shape = str(t.get("shape", "solid")).strip().lower()
        out[p] = {"window": win, "appearance": str(t.get("appearance", "")).strip(),
                  "location": str(t.get("location", "")).strip(),
                  "multiplicity": "multiple" if str(t.get("multiplicity", "")).lower().startswith("mult") else "single",
                  "shape": shape if shape in P.SHAPES else "solid", "size_mm": size,
                  "confounders": str(t.get("confounders", "")).strip()}
    return out


# --------------------------------------------------------------------------- #
# 2. Coarse localization (one call per display window)                         #
# --------------------------------------------------------------------------- #
def localize(rec: llm.Recorder, name: str, disp: Display, targets: list, plans: dict, *, modality: str,
             sequence: str | None, axial_idx: list, ctx_center: tuple, effort: str | None,
             long_side: int = 768) -> dict:
    """Sparse axial views + one coronal and one sagittal context view -> {prompt: [det]}, det = {"axis", "index",
    "box_slice": [x1, y1, x2, y2]}."""
    grid = rec.be.grid
    mip = modality == "PET"            # lesions are found on MIPs in PET
    images, geoms = [], []
    for k, z in enumerate(axial_idx):
        img, g = render(disp, "axial", z, long_side=long_side)
        images.append((caption(f"VIEW {k + 1}", g, disp), img))
        geoms.append(g)
    for axis, idx in (("coronal", ctx_center[1]), ("sagittal", ctx_center[2])):
        idx = -1 if mip else int(np.clip(idx, 0, n_slices(disp.vol8.shape, axis) - 1))
        img, g = render(disp, axis, idx, long_side=long_side)
        images.append((caption(f"VIEW {len(geoms) + 1}", g, disp), img))
        geoms.append(g)
    n_axial = len(axial_idx)
    ids = {f"T{i + 1}": t for i, t in enumerate(targets)}
    lines = []
    for tid, t in ids.items():
        pl = plans[t]
        desc = " ".join(s for s in (pl["appearance"], pl["location"],
                                    ("Not to be confused with: " + pl["confounders"]) if pl["confounders"] else "") if s)
        lines.append(f'{tid}: "{t}"' + (f" ({desc})" if desc else ""))
    kind = "maximum-intensity projection" if mip else "slice"
    note = (f"VIEW {n_axial + 1} is a coronal {kind} and VIEW {n_axial + 2} a sagittal {kind} of the same scan for "
            "context (box the targets there too when visible).")
    text = P.for_model(P.LOCALIZE, "localize", grid).format(
        modality=modality_text(modality, sequence), n_views=len(geoms), n_axial=n_axial, context_note=note,
        axial_orient=P.ORIENTATION["axial"], coronal_orient=P.ORIENTATION["coronal"],
        sagittal_orient=P.ORIENTATION["sagittal"], targets="\n".join(lines), coord=P.coord_text(grid))
    reply = rec.ask(name, text, images, effort)["reply"]
    parsed = llm.parse_json(reply)
    items = parsed.get("targets") or [o for o in llm.json_objects(reply) if isinstance(o, dict) and "detections" in o]
    found = []
    for item in items:
        t = ids.get(str(item.get("id", "")).strip().upper()) if isinstance(item, dict) else None
        for det in (item.get("detections") or []) if t else []:
            try:
                k = int(det.get("view")) - 1
            except (TypeError, ValueError, AttributeError):
                continue
            box = llm.box_entry(det)
            if box is not None and 0 <= k < len(geoms):
                found.append((t, k, box))
    px = llm.boxes_to_pixels([b for _, _, b in found], [geoms[k].out_size for _, k, _ in found], grid)
    res = {t: [] for t in targets}
    for (t, k, _), box in zip(found, px):
        box = clamp_box(box, geoms[k].out_size)
        if box is not None:
            res[t].append({"axis": geoms[k].axis, "index": geoms[k].index, "box_slice": _to_slice(geoms[k], box)})
    return res


# --------------------------------------------------------------------------- #
# 3. Fine localization (one target, dense axial slices)                        #
# --------------------------------------------------------------------------- #
def localize_fine(rec: llm.Recorder, name: str, disp: Display, prompt: str, plan: dict, z_list: list, *,
                  modality: str, sequence: str | None, effort: str | None, long_side: int = 768) -> list:
    grid = rec.be.grid
    images, geoms = [], []
    for z in z_list:
        img, g = render(disp, "axial", z, long_side=long_side)
        images.append((caption(f"VIEW {len(geoms) + 1}", g, disp), img))
        geoms.append(g)
    text = P.for_model(P.LOCALIZE_FINE, "fine", grid).format(
        prompt=prompt, modality=modality_text(modality, sequence), appearance=plan["appearance"],
        location=plan["location"], confounders=confounder_note(plan), n_views=len(geoms),
        axial_orient=P.ORIENTATION["axial"], coord=P.coord_text(grid))
    reply = rec.ask(name, text, images, effort)["reply"]
    raw = llm.parse_json(reply).get("detections")
    if not isinstance(raw, list):
        raw = [o for o in llm.json_objects(reply) if isinstance(o, dict) and llm.box_entry(o)]
    found = []
    for det in raw:
        try:
            k = int(det.get("view")) - 1
        except (TypeError, ValueError, AttributeError):
            continue
        box = llm.box_entry(det)
        if box is not None and 0 <= k < len(geoms):
            found.append((k, box))
    px = llm.boxes_to_pixels([b for _, b in found], [geoms[k].out_size for k, _ in found], grid)
    dets = []
    for (k, _), box in zip(found, px):
        box = clamp_box(box, geoms[k].out_size)
        if box is not None:
            dets.append({"axis": "axial", "index": geoms[k].index, "box_slice": _to_slice(geoms[k], box)})
    return dets


# --------------------------------------------------------------------------- #
# 4. Keyframe contouring (FULL slice + zoomed CROP per keyframe)               #
# --------------------------------------------------------------------------- #
def contour(rec: llm.Recorder, name: str, disp: Display, prompt: str, plan: dict, keyframes: list, *,
            modality: str, sequence: str | None, effort: str | None, efforts: list, crop_long_side: int = 1024,
            context_long_side: int = 448, min_pts: int = 8, max_pts: int = 40) -> list:
    """keyframes [{"z", "crop": (r0, c0, r1, c1)}] -> per keyframe {"z", "crop", "view", "answered", "present",
    "loops_view" (CROP pixels), "loops" (slice coordinates)}."""
    grid = rec.be.grid
    images, geoms = [], []
    for i, kf in enumerate(keyframes):
        full, fg = context_image(disp, kf["z"], kf["crop"], long_side=context_long_side)
        images.append((caption(f"FULL {i + 1}", fg, disp, extra=f", yellow rectangle = region of CROP {i + 1}"), full))
        img, g = render(disp, "axial", kf["z"], crop=kf["crop"], long_side=crop_long_side)
        images.append((caption(f"CROP {i + 1}", g, disp), img))
        geoms.append(g)
    text = P.for_model(P.CONTOUR, "contour", grid).format(
        prompt=prompt, modality=modality_text(modality, sequence), appearance=plan["appearance"],
        location=plan["location"], shape_note=P.SHAPE_NOTE.get(plan["shape"], ""), confounders=confounder_note(plan),
        n_crops=len(keyframes), axial_orient=P.ORIENTATION["axial"], min_pts=min_pts, max_pts=max_pts)

    def parse(reply: str) -> list:
        crops = llm.parse_json(reply).get("crops")
        if not isinstance(crops, list):
            crops = [o for o in llm.json_objects(reply) if isinstance(o, dict) and "crop" in o]
        by = {}
        for c in crops:
            try:
                by[int(c.get("crop")) - 1] = c
            except (TypeError, ValueError, AttributeError):
                pass
        return [by.get(i) for i in range(len(keyframes))]

    # a reply cut off at max_tokens with keyframes left unanswered is retried at the next effort of the chain
    accept = lambda rep: not (rep.stop_reason == "max_tokens" and any(a is None for a in parse(rep.text)))
    reply = rec.ask(name, text, images, effort, efforts=efforts, accept=accept)["reply"]
    answers = parse(reply)
    loops = llm.loops_to_pixels([valid_loops(a.get("loops")) if a else [] for a in answers],
                                [g.out_size for g in geoms], grid)
    out = []
    for kf, g, a, lps in zip(keyframes, geoms, answers, loops):
        present = bool(a.get("present", bool(lps))) if a else False
        out.append({"z": int(kf["z"]), "crop": [float(v) for v in kf["crop"]], "track": int(kf.get("track", 0)),
                    "view": g.to_dict(), "answered": a is not None, "present": bool(present and lps),
                    "loops_view": lps,
                    "loops": [{"role": lp["role"], "points": np.round(g.to_slice(np.array(lp["points"])), 2).tolist()}
                              for lp in lps]})
    return out
