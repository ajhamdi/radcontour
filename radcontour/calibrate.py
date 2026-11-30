"""Check how a model writes coordinates before running it on volumes (no medical data, four cheap calls).

    radcontour calibrate --model <model> [--base-url http://localhost:8000/v1]

Draws ellipses of known position on a black image at 512 / 1024 px, asks for their boxes once in pixel coordinates
and once on the 0-1000 grid (box_2d, y first), and prints the box IoU of each convention. Run the pipeline with
--coords set to the better one (the default is grid for Gemini / Gemma, pixel for most other models).
"""

from __future__ import annotations

import copy

import numpy as np
from PIL import Image, ImageDraw

from . import llm
from .geometry import box_iou

ASK = {"pixel": ("Give a tight bounding box [x1, y1, x2, y2] around each white ellipse, in pixel coordinates of the "
                 "image ({W} x {H} px; origin top-left, x right, y down). Return ONLY JSON: "
                 '{{"boxes": [{{"box": [x1, y1, x2, y2]}}, ...]}}'),
       "grid": ("Give a tight bounding box box_2d = [ymin, xmin, ymax, xmax] (y FIRST) around each white ellipse, in "
                "NORMALIZED 0-1000 coordinates of the image (x = 0 its left edge, x = 1000 its right edge, y = 0 its top "
                'edge, y = 1000 its bottom edge). Return ONLY JSON: {{"boxes": [{{"box_2d": [ymin, xmin, ymax, xmax]}}, ...]}}')}


def calibrate(be: llm.Backend, sizes=(512, 1024), log=print) -> str:
    """-> "pixel" or "grid", whichever gives the higher mean box IoU."""
    rng = np.random.default_rng(0)
    score = {"pixel": [], "grid": []}
    for size in sizes:
        W, H = size, int(size * 0.75)
        img = Image.new("L", (W, H), 0)
        truth = []
        for _ in range(3):
            w, h = rng.uniform(0.08, 0.25) * W, rng.uniform(0.08, 0.25) * H
            x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
            ImageDraw.Draw(img).ellipse([x, y, x + w, y + h], fill=230)
            truth.append([x, y, x + w, y + h])
        for conv in ("pixel", "grid"):
            b = copy.copy(be)
            b.coords = conv
            try:
                rep = llm.call(b, ASK[conv].format(W=W, H=H), [(f"IMAGE: {W} x {H} px", img)])
                boxes = [x for x in (llm.box_entry(o) for o in llm.parse_json(rep.text).get("boxes") or []) if x]
            except RuntimeError as e:
                log(f"{size:5d} px  {conv:5s}  call failed: {e}")
                boxes = []
            boxes = llm.boxes_to_pixels(boxes, [(W, H)] * len(boxes), conv == "grid")
            ious = [max((box_iou(t, x) for x in boxes), default=0.0) for t in truth]
            score[conv].append(float(np.mean(ious)))
            log(f"{size:5d} px  {conv:5s}  box IoU {np.mean(ious):.2f}  ({len(boxes)} boxes for 3 ellipses)")
    return max(score, key=lambda k: np.mean(score[k]))
