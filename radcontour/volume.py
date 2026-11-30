"""Reading a volume, display windows and the 2D views shown to the model.

Volumes are read with SimpleITK and reoriented to LPS, so arrays are (Z, Y, X) with x toward the patient's left,
y toward posterior and z toward superior. An axial slice shown as stored is in radiological convention (patient
right on the image left, anterior at the top). Coronal / sagittal views are shown with superior at the top.
Every rendered view carries a ``ViewGeom`` that maps its pixels back to slice coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

from .prompts import CT_WINDOWS, WINDOW_CHOICES


def read_lps(path) -> sitk.Image:
    img = sitk.ReadImage(str(path))
    return sitk.DICOMOrient(img, "LPS")


def to_grid(img: sitk.Image, ref: sitk.Image) -> sitk.Image:
    """A label image on *ref*'s grid (nearest neighbour; identity if already there)."""
    if img.GetSize() == ref.GetSize() and np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-3) \
            and np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-2):
        return img
    return sitk.Resample(img, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, img.GetPixelID())


def spacing_zyx(img: sitk.Image) -> tuple:
    sx, sy, sz = img.GetSpacing()
    return (float(sz), float(sy), float(sx))


# --------------------------------------------------------------------------- #
# Windows                                                                      #
# --------------------------------------------------------------------------- #
def robust_window(vol: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5, stride: int = 4) -> tuple:
    """Percentile window over the foreground (values above the 5th percentile)."""
    s = vol[::stride, ::stride, ::stride]
    s = s[np.isfinite(s)]
    if s.size == 0:
        return (0.0, 1.0)
    fg = s[s > np.percentile(s, 5)]
    if fg.size < 100:
        fg = s
    lo, hi = np.percentile(fg, [lo_pct, hi_pct])
    return (float(lo), float(hi if hi > lo else lo + 1.0))


def apply_window(arr: np.ndarray, window: tuple) -> np.ndarray:
    lo, hi = window
    out = np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (out * 255.0 + 0.5).astype(np.uint8)


@dataclass
class Display:
    """A volume windowed to uint8 for display, with what captions need."""
    vol8: np.ndarray
    spacing_zyx: tuple
    window_name: str
    window: tuple


def make_display(vol: np.ndarray, modality: str, spacing: tuple, window_name: str = "auto") -> Display:
    if modality == "CT":
        name = window_name if window_name in CT_WINDOWS else "soft_tissue"
        level, width = CT_WINDOWS[name]
        win = (level - width / 2.0, level + width / 2.0)
    elif modality == "PET":
        win, name = (0.0, max(robust_window(vol, 1.0, 99.8)[1], 1e-3)), "auto"
    else:
        win, name = robust_window(vol, 0.5, 99.5), "auto"
    return Display(apply_window(vol, win), tuple(spacing), name, win)


def _foreground(vol: np.ndarray, modality: str) -> np.ndarray:
    if modality == "CT":
        return vol > -500
    lo, hi = robust_window(vol, 1.0, 99.0)
    return vol > lo + 0.1 * (hi - lo)


def body_extent(vol: np.ndarray, modality: str) -> tuple:
    """(z0, z1) inclusive slice range holding the body."""
    frac = _foreground(vol, modality).reshape(vol.shape[0], -1).mean(axis=1)
    zs = np.nonzero(frac > 0.01)[0]
    return (int(zs[0]), int(zs[-1])) if zs.size else (0, vol.shape[0] - 1)


def body_center(vol: np.ndarray, modality: str) -> tuple:
    fg = _foreground(vol[::2, ::2, ::2], modality)
    if not fg.any():
        return tuple(s // 2 for s in vol.shape)
    return tuple(int(round(v)) for v in np.argwhere(fg).mean(axis=0) * 2)


def sample_indices(z0: int, z1: int, n: int) -> list:
    """Centres of n equal bins over [z0, z1]."""
    n = max(1, min(n, z1 - z0 + 1))
    edges = np.linspace(z0, z1 + 1, n + 1)
    return sorted({int(np.clip(np.floor((a + b) / 2), z0, z1)) for a, b in zip(edges[:-1], edges[1:])})


# --------------------------------------------------------------------------- #
# Views                                                                        #
# --------------------------------------------------------------------------- #
def n_slices(shape: tuple, axis: str) -> int:
    return shape[{"axial": 0, "coronal": 1, "sagittal": 2}[axis]]


def get_slice(vol: np.ndarray, axis: str, k: int) -> np.ndarray:
    """Display-oriented 2D slice (axial: radiological; coronal / sagittal: superior at the top)."""
    if axis == "axial":
        return vol[k]
    return vol[::-1, k, :] if axis == "coronal" else vol[::-1, :, k]


def pixel_aspect(spacing: tuple, axis: str) -> tuple:
    """(row_mm, col_mm) of a display slice."""
    sz, sy, sx = spacing
    return {"axial": (sy, sx), "coronal": (sz, sx), "sagittal": (sz, sy)}[axis]


@dataclass
class ViewGeom:
    """Maps a rendered view's pixels (x, y) back to slice (col, row) coordinates."""
    axis: str
    index: int                   # slice index along the axis (-1: maximum-intensity projection)
    crop: tuple                  # (r0, c0, r1, c1) shown, in slice coordinates
    out_size: tuple              # (W, H) of the rendered image

    def to_slice(self, xy) -> np.ndarray:
        r0, c0, r1, c1 = self.crop
        W, H = self.out_size
        xy = np.asarray(xy, float)
        return np.stack([c0 + xy[..., 0] * (c1 - c0) / W, r0 + xy[..., 1] * (r1 - r0) / H], axis=-1)

    def to_view(self, colrow) -> np.ndarray:
        r0, c0, r1, c1 = self.crop
        W, H = self.out_size
        cr = np.asarray(colrow, float)
        return np.stack([(cr[..., 0] - c0) * W / (c1 - c0), (cr[..., 1] - r0) * H / (r1 - r0)], axis=-1)

    def to_dict(self) -> dict:
        return {"axis": self.axis, "index": int(self.index), "crop": [float(v) for v in self.crop],
                "out_size": [int(v) for v in self.out_size]}

    @staticmethod
    def from_dict(d: dict) -> "ViewGeom":
        return ViewGeom(d["axis"], int(d["index"]), tuple(d["crop"]), tuple(d["out_size"]))


def render(disp: Display, axis: str, index: int, *, crop=None, long_side: int = 768) -> tuple:
    """(PIL grayscale image with square physical pixels, long side = long_side px, ViewGeom).
    index -1 on coronal / sagittal = maximum-intensity projection (used on PET)."""
    if index < 0 and axis != "axial":
        sl = disp.vol8.max(axis=1 if axis == "coronal" else 2)[::-1]
    else:
        sl = get_slice(disp.vol8, axis, index)
    rows, cols = sl.shape
    r0, c0, r1, c1 = crop if crop is not None else (0, 0, rows, cols)
    r0, c0, r1, c1 = max(0.0, float(r0)), max(0.0, float(c0)), min(float(rows), float(r1)), min(float(cols), float(c1))
    ar, ac = pixel_aspect(disp.spacing_zyx, axis)
    scale = long_side / max((r1 - r0) * ar, (c1 - c0) * ac, 1e-6)
    W, H = int(max(64, round((c1 - c0) * ac * scale))), int(max(64, round((r1 - r0) * ar * scale)))
    img = Image.fromarray(np.ascontiguousarray(sl)).transform((W, H), Image.EXTENT, (c0, r0, c1, r1),
                                                              resample=Image.BILINEAR)
    return img, ViewGeom(axis, int(index), (r0, c0, r1, c1), (W, H))


FROM_END = {"axial": "inferior", "coronal": "anterior", "sagittal": "right"}


def caption(label: str, g: ViewGeom, disp: Display, extra: str = "") -> str:
    W, H = g.out_size
    if g.index < 0:
        win = f", window {disp.window_name}" if disp.window_name != "auto" else ""
        return f"{label}: {g.axis} maximum-intensity projection of the whole volume, {W} x {H} px{win}{extra}"
    sz = disp.spacing_zyx
    pos = g.index * {"axial": sz[0], "coronal": sz[1], "sagittal": sz[2]}[g.axis]
    win = f", window {disp.window_name} {WINDOW_CHOICES.get(disp.window_name, '')}" if disp.window_name != "auto" else ""
    return (f"{label}: {g.axis} slice {g.index + 1} of {n_slices(disp.vol8.shape, g.axis)} ({pos:.0f} mm from the "
            f"{FROM_END[g.axis]} end), {W} x {H} px{win}{extra}")


def overview_views(disp: Display, center: tuple, modality: str, long_side: int = 512) -> list:
    """[(caption, image)]: axial / coronal / sagittal through the body centre (MIPs on PET), for the plan."""
    out = []
    for axis, idx in (("axial", center[0]), ("coronal", center[1]), ("sagittal", center[2])):
        img, g = render(disp, axis, -1 if modality == "PET" and axis != "axial" else int(idx), long_side=long_side)
        out.append((caption(f"OVERVIEW {len(out) + 1}", g, disp), img))
    return out


def context_image(disp: Display, z: int, crop_rc: tuple, long_side: int = 448) -> tuple:
    """The FULL view of a keyframe: the whole axial slice with the crop outlined in yellow."""
    img, g = render(disp, "axial", z, long_side=long_side)
    rgb = img.convert("RGB")
    r0, c0, r1, c1 = crop_rc
    p = g.to_view(np.array([[c0, r0], [c1, r1]]))
    ImageDraw.Draw(rgb).rectangle([float(p[0, 0]), float(p[0, 1]), float(p[1, 0]), float(p[1, 1])],
                                  outline=(255, 220, 0), width=2)
    return rgb, g


def crop_region(box, slice_shape, aspect_rc: tuple, frac: float = 0.3, min_pad_mm: float = 8.0,
                min_size_mm: float = 24.0) -> tuple:
    """Crop (r0, c0, r1, c1) around a slice box [x1, y1, x2, y2]: relative + physical margin, minimum size."""
    x1, y1, x2, y2 = min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])
    pc, pr = max((x2 - x1) * frac, min_pad_mm / aspect_rc[1]), max((y2 - y1) * frac, min_pad_mm / aspect_rc[0])
    x1, x2, y1, y2 = x1 - pc, x2 + pc, y1 - pr, y2 + pr
    mc, mr = min_size_mm / aspect_rc[1], min_size_mm / aspect_rc[0]
    if x2 - x1 < mc:
        c = (x1 + x2) / 2
        x1, x2 = c - mc / 2, c + mc / 2
    if y2 - y1 < mr:
        c = (y1 + y2) / 2
        y1, y2 = c - mr / 2, c + mr / 2
    rows, cols = slice_shape
    return (max(0.0, y1), max(0.0, x1), min(float(rows), y2), min(float(cols), x2))
