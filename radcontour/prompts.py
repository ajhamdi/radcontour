"""Prompt templates of the four stages, verbatim as used for the paper's results.

Every coordinate the model sees or returns is in the pixels of the image it was shown. Backends that
answer on a normalized 0-1000 grid (Gemini, Gemma and some open models; see ``llm.coord_convention``)
get the same prompts with the coordinate sentences rewritten by ``for_model``.
"""

from __future__ import annotations

# CT display windows (level, width) in HU; the plan picks one per target. MR / PET use robust percentiles.
CT_WINDOWS = {
    "soft_tissue": (40.0, 400.0),
    "abdomen": (50.0, 350.0),
    "liver": (70.0, 170.0),
    "lung": (-600.0, 1500.0),
    "bone": (400.0, 1800.0),
    "mediastinum": (50.0, 450.0),
    "brain": (40.0, 80.0),
    "vessels": (150.0, 600.0),
}
WINDOW_CHOICES = {k: f"W{int(w)}/L{int(l)}" for k, (l, w) in CT_WINDOWS.items()}

ORIENTATION = {
    "axial": ("axial slice in radiological convention: the patient's RIGHT side is on the image LEFT and the "
              "patient's LEFT side on the image RIGHT; anterior (front of the body) is at the top"),
    "coronal": ("coronal slice: the patient's RIGHT side is on the image LEFT, superior (head) at the top, "
                "inferior (feet) at the bottom"),
    "sagittal": "sagittal slice: anterior (front) on the image LEFT, posterior on the right, superior (head) at the top",
}

PLAN = """You are an expert radiologist preparing to segment structures in a 3D {modality} volume{region}.
{overview}For each target below give (interpret every target in the context of THIS scan's body region and modality):
- "window": {window_rule}
- "appearance": one sentence on how the target looks on this modality (intensity vs. surroundings, texture, shape).
- "location": one sentence on where it lies (landmarks, side of the body).
- "multiplicity": "single" if it is one connected structure, "multiple" if it can appear as several separate pieces or lesions.
- "shape": "solid" if a cross-section is a filled region, "shell" if a cross-section is a thin ring or band around something else (e.g. a wall or a surface layer), "tubular" if it is a vessel / duct / canal whose cross-section is a small disc, "branching" for a branching tree of thin vessels or airways.
- "size_mm": its typical largest diameter in mm (a number).
- "confounders": one sentence naming the nearby structures or normal findings that look similar on this modality and are NOT the target (e.g. normal physiological uptake, adjacent organs or vessels), and how to tell them apart.

Targets:
{targets}

Return ONLY JSON: {{"targets": [{{"id": 1, "window": "...", "appearance": "...", "location": "...", "multiplicity": "single", "shape": "solid", "size_mm": 50, "confounders": "..."}}, ...]}}"""

LOCALIZE = """You are an expert radiologist locating targets in a 3D {modality} scan.
You are shown {n_views} images of ONE scan. VIEW 1..{n_axial} are axial slices ordered from inferior (feet) to superior (head); {context_note}
Display conventions: each axial view is an {axial_orient}. The coronal view is a {coronal_orient}. The sagittal view is a {sagittal_orient}.
Each caption states the view's size in pixels and its position in the volume.

Targets:
{targets}

For EVERY target and EVERY view in which the target is visible, give a tight bounding box [x1, y1, x2, y2] in the {coord}. Box the target in every view where any part of it appears, including where it is small. If the target has several separate parts or lesions in one view, give one box per part. Leave out views where the target is not visible; if a target is not visible anywhere, give an empty list. Do not confuse left and right: use the display convention above.

Return ONLY JSON: {{"targets": [{{"id": "T1", "detections": [{{"view": 3, "box": [x1, y1, x2, y2]}}, ...]}}, ...]}}"""

LOCALIZE_FINE = """You are an expert radiologist locating "{prompt}" in a 3D {modality} scan.
About the target: {appearance} {location}{confounders}
You are shown {n_views} axial slices (VIEW 1..{n_views}) of ONE scan, ordered from inferior (feet) to superior (head). Each view is an {axial_orient}. Each caption states the view's size in pixels and its slice position.

For EVERY view in which any part of "{prompt}" is visible, give a tight bounding box [x1, y1, x2, y2] around it in the {coord}. If it has several separate parts in one view, give one box per part. Leave out views where it is not visible. Do not confuse left and right: use the display convention above. Do not box neighbouring structures.

Return ONLY JSON: {{"detections": [{{"view": 1, "box": [x1, y1, x2, y2]}}, ...]}}"""

CONTOUR = """You are an expert radiologist delineating "{prompt}" in a 3D {modality} scan.
About the target: {appearance} {location}{confounders}{shape_note}
You are shown {n_crops} keyframes of axial slices, ordered from inferior to superior. Keyframe k is a pair of images: FULL k is the whole axial slice (small) with a yellow rectangle, and CROP k is the zoomed region inside that rectangle. Every slice is an {axial_orient}. Use FULL k to recognise the anatomy and decide whether "{prompt}" is present in that slice; trace it in CROP k. The target's shape and size change from slice to slice, so judge each slice on its own anatomy.

For EACH keyframe:
- if "{prompt}" is present in the slice, give one closed loop of {min_pts}-{max_pts} points [x, y] lying ON its boundary, in order around it, in CROP k pixel coordinates (origin top-left, x right, y down; sizes are in the captions). A smooth closed curve is drawn through the points, so use more points where the boundary bends.
- if it has several separate parts in that slice, give one loop per part; if it has an interior hole (a ring), add a loop with "role": "hole".
- if it is NOT present in that slice, set "present": false and give no loops.
Trace only "{prompt}", not neighbouring structures.

Return ONLY JSON: {{"crops": [{{"crop": 1, "present": true, "loops": [{{"role": "outer", "points": [[x, y], ...]}}]}}, ...]}}"""

SHAPES = ("solid", "shell", "tubular", "branching")
SHAPE_NOTE = {
    "solid": "",
    "shell": (" This target is a SHELL: in a slice it is a thin ring or band, not a filled region. Trace its OUTER "
              "boundary as an \"outer\" loop AND its INNER boundary as a \"hole\" loop, so only the thin layer is filled."),
    "tubular": (" This target is TUBULAR: in an axial slice it is usually a small round or oval cross-section; trace that "
                "cross-section tightly (do not include the surrounding tissue)."),
    "branching": (" This target is a BRANCHING tree of thin vessels or airways: in a slice it appears as several small "
                  "separate cross-sections or short segments; give one tight loop per visible piece."),
}

DEFAULT_PLAN = {"window": "soft_tissue", "appearance": "", "location": "", "multiplicity": "single", "shape": "solid",
                "size_mm": 50.0, "confounders": ""}


def coord_text(grid: bool) -> str:
    """The coordinate phrase of the localization prompts ("... in the {coord}")."""
    if grid:
        return ("NORMALIZED 0-1000 coordinates of THAT view, not pixels (x = 0 is its left edge and x = 1000 its right "
                "edge, y = 0 its top edge and y = 1000 its bottom edge, whatever its size in pixels)")
    return "pixel coordinates of THAT view (origin top-left, x right, y down; view sizes are in the captions)"


# Rewrites for grid backends: boxes as the native box_2d = [ymin, xmin, ymax, xmax] on the 0-1000 grid, points x first.
_GRID_BOX = "box_2d = [ymin, xmin, ymax, xmax] (y FIRST, the standard box_2d layout; ymin < ymax, xmin < xmax)"
GRID_PATCHES = {
    "localize": [("give a tight bounding box [x1, y1, x2, y2] in the {coord}.",
                  f"give a tight bounding box {_GRID_BOX} in the {{coord}}."),
                 ('{{"view": 3, "box": [x1, y1, x2, y2]}}', '{{"view": 3, "box_2d": [ymin, xmin, ymax, xmax]}}')],
    "fine": [("give a tight bounding box [x1, y1, x2, y2] around it in the {coord}.",
              f"give a tight bounding box {_GRID_BOX} around it in the {{coord}}."),
             ('{{"view": 1, "box": [x1, y1, x2, y2]}}', '{{"view": 1, "box_2d": [ymin, xmin, ymax, xmax]}}')],
    "contour": [("points [x, y] lying ON its boundary, in order around it, in CROP k pixel coordinates (origin top-left, "
                 "x right, y down; sizes are in the captions).",
                 "points [x, y] (x FIRST, then y) lying ON its boundary, in order around it, in NORMALIZED 0-1000 "
                 "coordinates of CROP k, not pixels (x = 0 is its left edge and x = 1000 its right edge, y = 0 its top "
                 "edge and y = 1000 its bottom edge, whatever its size in pixels).")],
}


def for_model(template: str, stage: str, grid: bool) -> str:
    """*template* in the coordinate convention of the backend (unchanged for pixel backends)."""
    if not grid:
        return template
    for old, new in GRID_PATCHES[stage]:
        assert old in template, f"prompt anchor not found: {old[:60]!r}"
        template = template.replace(old, new)
    return template
