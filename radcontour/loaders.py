"""Reading scans: a DICOM folder (or a .zip of one), a single DICOM file, or any 3D file SimpleITK reads (NIfTI,
MHA / MHD, NRRD, ...).

Every scan is reoriented to LPS, so arrays are (z, y, x) with x toward the patient's left, y toward posterior and z
toward superior. For DICOM, the modality (CT / MR / PET) and, for MR, the series description are taken from the
header; nothing else from the header (no names, IDs or dates) is used or sent anywhere.
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

VOLUME_SUFFIXES = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd", ".nhdr", ".img", ".hdr", ".vtk", ".gipl", ".gipl.gz")
DICOM_MODALITIES = {"CT": "CT", "MR": "MR", "PT": "PET"}
NON_IMAGE = {"RTSTRUCT", "SEG", "PR", "SR", "KO", "RTPLAN", "RTDOSE", "RTRECORD", "REG", "DOC", "OT"}


@dataclass
class Scan:
    """A loaded volume and what the pipeline needs to know about it."""
    image: sitk.Image                   # reoriented to LPS
    modality: str                       # CT | MR | PET
    sequence: str | None = None         # MR sequence / series description shown to the model
    source: str = ""
    name: str = "scan"
    original: sitk.Image | None = None  # as read, before reorientation (DICOM export)
    dicom_files: list | None = None     # the series' files in slice order (DICOM input only)
    info: dict = field(default_factory=dict)
    _tmp: object = None                 # keeps an extracted zip alive

    @property
    def array(self) -> np.ndarray:
        return sitk.GetArrayFromImage(self.image).astype(np.float32)

    @property
    def spacing(self) -> tuple:
        sx, sy, sz = self.image.GetSpacing()
        return (float(sz), float(sy), float(sx))


def is_volume_file(p: Path) -> bool:
    n = p.name.lower()
    return any(n.endswith(s) for s in VOLUME_SUFFIXES)


def is_dicom_file(p: Path) -> bool:
    if p.suffix.lower() in (".dcm", ".dicom", ".ima"):
        return True
    try:
        with open(p, "rb") as f:
            head = f.read(132)
        return len(head) == 132 and head[128:132] == b"DICM"
    except OSError:
        return False


def _tags(path: str) -> dict:
    r = sitk.ImageFileReader()
    r.SetFileName(path)
    r.LoadPrivateTagsOff()
    try:
        r.ReadImageInformation()
    except RuntimeError:
        return {}
    get = lambda k: r.GetMetaData(k).strip() if r.HasMetaDataKey(k) else ""
    return {"modality": get("0008|0060").upper(), "description": get("0008|103e"), "series_number": get("0020|0011"),
            "sequence_name": get("0018|0024"), "rows": get("0028|0010"), "cols": get("0028|0011")}


def _dicom_dirs(root: Path) -> list:
    """Directories under *root* (itself included) that hold at least one DICOM file."""
    out = []
    for d, _, files in os.walk(root):
        for f in files[:50]:
            if is_dicom_file(Path(d) / f):
                out.append(Path(d))
                break
    return sorted(out)


def list_series(path) -> list:
    """Every image series in a DICOM folder or zip: [{index, uid, modality, description, n_files, folder, ...}]."""
    root, _ = _unzip_if_needed(Path(path))
    found = []
    for d in _dicom_dirs(root):
        for uid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(d)) or []:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(d), uid)
            if not files:
                continue
            tags = _tags(files[0])
            found.append({"uid": uid, "folder": str(d), "n_files": len(files), "files": list(files), **tags})
    found.sort(key=lambda s: (s["folder"], s.get("series_number") or "", s["uid"]))
    for i, s in enumerate(found):
        s["index"] = i + 1
        s["usable"] = s.get("modality") in DICOM_MODALITIES and s["n_files"] >= 3
    return found


def format_series(series: list) -> str:
    rows = ["  #  modality  slices  description"]
    for s in series:
        mark = "" if s["usable"] else "   (not a supported 3D image series)"
        rows.append(f"{s['index']:3d}  {s.get('modality') or '?':8s}  {s['n_files']:6d}  "
                    f"{s.get('description') or '(no description)'}{mark}")
    return "\n".join(rows)


def _unzip_if_needed(p: Path):
    if p.is_file() and p.suffix.lower() == ".zip":
        tmp = tempfile.TemporaryDirectory(prefix="radcontour_")
        with zipfile.ZipFile(p) as z:
            for m in z.infolist():                    # no absolute paths or ".." outside the folder
                target = (Path(tmp.name) / m.filename).resolve()
                if not str(target).startswith(str(Path(tmp.name).resolve())):
                    raise ValueError(f"unsafe path in zip: {m.filename}")
            z.extractall(tmp.name)
        return Path(tmp.name), tmp
    return p, None


def _pick_series(series: list, choice, log) -> dict:
    usable = [s for s in series if s["usable"]]
    if choice not in (None, ""):
        c = str(choice).strip()
        if c.isdigit():
            hit = [s for s in series if s["index"] == int(c)]
        else:
            hit = [s for s in series if s["uid"] == c] or \
                  [s for s in series if c.lower() in (s.get("description") or "").lower()]
        if not hit:
            raise ValueError(f"no series matches {choice!r}. Series found:\n{format_series(series)}")
        return hit[0]
    if not usable:
        raise ValueError("no CT, MR or PET image series with at least 3 slices was found. Series found:\n"
                         + format_series(series))
    best = max(usable, key=lambda s: s["n_files"])
    if len(usable) > 1:
        log(f"{len(usable)} image series found; using #{best['index']} ({best.get('modality')}, {best['n_files']} "
            f"slices, {best.get('description') or 'no description'}). Pick another with --series N:\n"
            + format_series(series))
    return best


def _as_3d(img: sitk.Image, log) -> sitk.Image:
    if img.GetNumberOfComponentsPerPixel() > 1:
        log("the image has several channels per voxel; using the first one")
        img = sitk.VectorIndexSelectionCast(img, 0)
    if img.GetDimension() == 4:
        log("the image is 4D (a time series or several volumes); using the first volume")
        size = list(img.GetSize())
        img = sitk.Extract(img, size[:3] + [0], [0, 0, 0, 0])
    if img.GetDimension() != 3 or min(img.GetSize()) < 2:
        raise ValueError(f"a 3D volume is needed, got an image of size {img.GetSize()}")
    return img


def guess_modality(arr: np.ndarray) -> str:
    """CT if the intensities look like Hounsfield units (air near -1000), else MR. PET must be stated."""
    s = arr[::4, ::4, ::4]
    lo, hi = np.percentile(s, [1, 99.5])
    return "CT" if lo < -500 and hi > -200 else "MR"


def _norm_modality(m: str | None) -> str | None:
    if not m:
        return None
    norm = {"PT": "PET", "MRI": "MR", "CT": "CT", "MR": "MR", "PET": "PET"}.get(m.strip().upper())
    if norm is None:
        raise ValueError(f"unsupported modality {m!r}: use CT, MR or PET")
    return norm


def load(path, modality: str | None = None, sequence: str | None = None, series=None, log=print) -> Scan:
    """Load a scan from a file, a DICOM folder or a zip of DICOM files."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(p)
    modality = _norm_modality(modality)
    root, tmp = _unzip_if_needed(p)
    if root.is_dir() or is_dicom_file(root) and not is_volume_file(root):
        if root.is_file():                            # one DICOM file: its whole series in the same folder
            everything = list_series(root.parent)
            me = str(root.resolve())
            series_list = [s for s in everything if any(str(Path(f).resolve()) == me for f in s["files"])] or everything
        else:
            series_list = list_series(root)
        if not series_list:
            vols = sorted(f for f in root.iterdir() if f.is_file() and is_volume_file(f)) if root.is_dir() else []
            hint = f" It holds {len(vols)} volume file(s); pass one of them." if vols else ""
            raise ValueError(f"no DICOM series found in {p}.{hint}")
        s = _pick_series(series_list, series, log)
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(s["files"])
        original = _as_3d(reader.Execute(), log)
        mod = modality or DICOM_MODALITIES.get(s.get("modality", ""))
        if mod is None:
            raise ValueError(f"series #{s['index']} has modality {s.get('modality')!r}; pass --modality CT|MR|PET")
        seq = sequence or ((s.get("description") or s.get("sequence_name") or None) if mod == "MR" else None)
        name = p.stem if p.is_file() else p.name
        info = {k: s.get(k) for k in ("index", "modality", "description", "n_files", "series_number")}
        scan = Scan(sitk.DICOMOrient(original, "LPS"), mod, seq, str(p), name or "scan", original, s["files"],
                    {"dicom_series": info}, tmp)
    else:
        original = _as_3d(sitk.ReadImage(str(root)), log)
        img = sitk.DICOMOrient(original, "LPS")
        mod = modality
        if mod is None:
            mod = guess_modality(sitk.GetArrayViewFromImage(img))
            log(f"modality not given; the intensities look like {mod}"
                + (" (pass --modality PET for a PET scan)" if mod == "MR" else "") + ".")
        n = root.name
        for suf in sorted(VOLUME_SUFFIXES, key=len, reverse=True):
            if n.lower().endswith(suf):
                n = n[: -len(suf)]
                break
        scan = Scan(img, mod, sequence if mod == "MR" else None, str(p), n or "scan", original, None, {}, tmp)
    sz, sy, sx = scan.spacing
    scan.info.update({"size_zyx": list(scan.image.GetSize())[::-1], "spacing_zyx_mm": [round(v, 4) for v in (sz, sy, sx)]})
    return scan


def load_label(path, ref: sitk.Image) -> np.ndarray:
    """A label / mask file on *ref*'s grid (nearest neighbour), as a bool array (z, y, x)."""
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    if not (img.GetSize() == ref.GetSize() and np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-3)
            and np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-2)):
        img = sitk.Resample(img, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, img.GetPixelID())
    return sitk.GetArrayFromImage(img) > 0
