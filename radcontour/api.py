"""Python API: one call from (scan, text prompts) to 3D masks.

    import radcontour

    res = radcontour.segment("scan.nii.gz", ["liver", "left kidney"], modality="CT")
    res.masks["liver"]                 # (z, y, x) bool, LPS orientation, on the scan's grid
    res.volume_ml("liver")             # 1534.2
    res.measurements                   # per target: volume, extent, centroid, parts, intensity statistics
    res.save("results/scan")           # NIfTI masks, label image, Slicer segmentation, STL / GLB surfaces,
                                       # viewer.html, figures, measurements.csv, result.json
    res.show()                         # matplotlib figure: three planes with the masks

The scan can be a file path (NIfTI, MHA, NRRD, ...), a DICOM folder, a .zip of DICOM files, a SimpleITK image, a
``loaders.Scan``, or a numpy array (z, y, x) with ``spacing=(sz, sy, sx)`` in mm.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import export as X
from . import llm, loaders, pipeline

EXPORTS = ("masks", "labels", "meshes", "viewer", "figures", "measurements", "dicom-seg")
DEFAULT_EXPORTS = ("masks", "labels", "meshes", "viewer", "figures", "measurements")


@dataclass
class Result:
    scan: loaders.Scan
    prompts: list
    masks: dict                       # prompt -> (z, y, x) bool on scan.image's grid (LPS)
    plans: dict
    targets: dict                     # prompt -> extent, parts, keyframes (with the model's loops), snapping info
    model: str
    provider: str
    calls: int
    replayed: int
    usage: dict
    seconds: float
    config: dict
    out_dir: Path | None = None
    metrics: dict = field(default_factory=dict)      # prompt -> {"dice", "hd95_mm"} when a reference mask is given
    _meas: list | None = None
    _meshes: dict | None = None
    _gts: dict = field(default_factory=dict)

    # ---- quantities --------------------------------------------------------------------------------------------
    @property
    def spacing(self) -> tuple:
        return self.scan.spacing

    @property
    def measurements(self) -> list:
        if self._meas is None:
            self._meas = X.measure(self.masks, self.scan.array, self.scan.image, self.scan.modality)
            for row in self._meas:
                row.update(self.metrics.get(row["target"], {}))
        return self._meas

    def volume_ml(self, prompt: str) -> float:
        sz, sy, sx = self.spacing
        return float(self.masks[prompt].sum()) * sx * sy * sz / 1000.0

    def mask_image(self, prompt: str) -> sitk.Image:
        img = sitk.GetImageFromArray(self.masks[prompt].astype(np.uint8))
        img.CopyInformation(self.scan.image)
        return img

    def meshes(self, light: bool = False) -> list:
        """Surfaces of every found target: [{"name", "vertices" (LPS mm), "faces", "color"}]; light = at most
        60K triangles per target (for viewing), else at most 200K (STL, 3D printing)."""
        key = "light" if light else "full"
        if self._meshes is None:
            self._meshes = {}
        if key not in self._meshes:
            self._meshes[key] = X.build_meshes(self.masks, self.scan.image, max_faces=60_000 if light else 200_000)
        return self._meshes[key]

    # ---- files -------------------------------------------------------------------------------------------------
    def save(self, out_dir=None, exports=DEFAULT_EXPORTS, log=print) -> dict:
        """Write the chosen exports (see export.py) and result.json; -> {name: path}."""
        out = Path(out_dir or self.out_dir or "radcontour_output")
        out.mkdir(parents=True, exist_ok=True)
        exports = _exports(exports, self.scan)
        paths: dict = {}
        if "masks" in exports:
            paths.update({f"mask:{p}": q for p, q in X.save_masks(out, self.masks, self.scan.image).items()})
        if "labels" in exports:
            paths.update(X.save_labels(out, self.masks, self.scan.image))
        if "meshes" in exports:
            saved = X.save_meshes(out, self.meshes(), self.meshes(light=True))
            paths.update({f"mesh:{p}" if p != "glb" else "glb": q for p, q in saved.items()})
        if "measurements" in exports:
            paths["measurements"] = X.save_measurements(out, self.measurements)
        for p, r in self.targets.items():
            (out / f"keyframes_{X.slug(p)}.json").write_text(json.dumps(r.get("keyframes", []), indent=1))
        if "dicom-seg" in exports:
            try:
                paths["dicom_seg"] = X.save_dicom_seg(out, self.masks, self.scan)
            except (ImportError, ValueError) as e:
                log(f"DICOM-SEG skipped: {e}")
        if "figures" in exports:
            from . import viz
            vol = self.scan.array
            res = {"masks": self.masks, "plans": self.plans, "targets": self.targets}
            gts = self._gts
            viz.save_all(out, vol, self.spacing, self.scan.modality, res, gts)
            paths["planes"] = out / "planes.png"
            paths["surface"] = out / "surface.png"
        if "viewer" in exports:
            from . import viewer
            first = next(iter(self.plans.values()), {}).get("window") if self.plans else None
            paths["viewer"] = viewer.build(
                out / "viewer.html", self.scan.array, self.spacing, self.scan.modality, self.masks, ref=self.scan.image,
                title=f"RadContour: {self.scan.name}", subtitle=f"{self.scan.modality}"
                + (f" ({self.scan.sequence})" if self.scan.sequence else "") + f", model {self.model}",
                measurements=self.measurements, window=first, meshes=self.meshes(light=True))
        (out / "result.json").write_text(json.dumps(self.summary(), indent=1, default=float))
        paths["result"] = out / "result.json"
        self.out_dir = out
        return paths

    def summary(self) -> dict:
        from . import __version__
        targets = {}
        for p, r in self.targets.items():
            e = {k: v for k, v in r.items() if k != "keyframes"}
            e["n_keyframes"] = len(r.get("keyframes", []))
            e.update(self.metrics.get(p, {}))
            targets[p] = e
        # only the file / folder name: full paths can hold patient names
        return {"radcontour": __version__, "scan": {"source": Path(self.scan.source).name, "name": self.scan.name,
                                                    "modality": self.scan.modality, "sequence": self.scan.sequence,
                                                    **self.scan.info},
                "model": self.model, "provider": self.provider, "config": self.config, "calls": self.calls,
                "replayed_calls": self.replayed, "usage": self.usage, "elapsed_s": round(self.seconds, 1),
                "plans": self.plans, "targets": targets, "measurements": self.measurements}

    def show(self, prompt: str | None = None):
        """Matplotlib figure: axial, coronal and sagittal planes through the target(s) with their outlines."""
        import matplotlib.pyplot as plt
        from . import viz
        masks = {prompt: self.masks[prompt]} if prompt else self.masks
        with tempfile.TemporaryDirectory() as td:
            first = next(iter(self.plans.values()), {}).get("window", "soft_tissue")
            viz.planes(Path(td) / "p.png", self.scan.array, self.spacing, self.scan.modality, masks, {},
                       {p: self.plans.get(p, {}).get("window", first) for p in masks})
            img = plt.imread(Path(td) / "p.png")
        fig = plt.figure(figsize=(12, 4.4))
        plt.imshow(img)
        plt.axis("off")
        return fig


def _exports(exports, scan) -> set:
    if exports in (None, "none", ()):
        return set()
    auto = exports == "default"
    if isinstance(exports, str):
        exports = DEFAULT_EXPORTS if exports == "default" else EXPORTS if exports == "all" else exports.split(",")
    out = {e.strip().lower() for e in exports if e.strip()}
    if auto and scan.dicom_files:                     # DICOM in -> DICOM-SEG out, when highdicom is installed
        try:
            import highdicom  # noqa: F401
            out.add("dicom-seg")
        except ImportError:
            pass
    bad = out - set(EXPORTS)
    if bad:
        raise ValueError(f"unknown export(s) {sorted(bad)}; choose from {EXPORTS}")
    return out


def as_scan(image, modality=None, sequence=None, series=None, spacing=None, log=print) -> loaders.Scan:
    if isinstance(image, loaders.Scan):
        return image
    if isinstance(image, sitk.Image):
        img = sitk.DICOMOrient(image, "LPS")
        mod = modality or loaders.guess_modality(sitk.GetArrayViewFromImage(img))
        return loaders.Scan(img, loaders._norm_modality(mod), sequence, "<image>", "scan", image)
    if isinstance(image, np.ndarray):
        if spacing is None:
            raise ValueError("a numpy volume needs spacing=(sz, sy, sx) in mm")
        img = sitk.GetImageFromArray(np.asarray(image, np.float32))
        img.SetSpacing([float(spacing[2]), float(spacing[1]), float(spacing[0])])
        mod = modality or loaders.guess_modality(np.asarray(image))
        return loaders.Scan(img, loaders._norm_modality(mod), sequence, "<array>", "scan", img)
    return loaders.load(image, modality=modality, sequence=sequence, series=series, log=log)


def segment(image, prompts, *, modality: str | None = None, sequence: str | None = None, series=None,
            spacing=None, model: str | None = None, provider: str = "auto", base_url: str | None = None,
            api_key: str | None = None, coords: str = "auto", max_tokens: int | None = None,
            send_effort: str = "auto", effort: str | None = None, contour_effort: str | None = None,
            preset: str = "paper", max_images: int | None = None, config: pipeline.Config | None = None,
            settings: dict | None = None, out_dir=None, offline: bool = False, reference: dict | None = None,
            exports="default", name: str | None = None, log=print) -> Result:
    """Segment every prompt in a 3D scan with a multimodal LLM. See the module docstring and the README.

    reference: {prompt: path to a reference mask} to score the result (Dice, HD95) against.
    name: the scan's name in titles (default: the file or folder name).
    exports: "default", "all", "none", or a list from EXPORTS; written to out_dir (default: no files unless out_dir
    is given, then the default exports).
    """
    prompts = [prompts] if isinstance(prompts, str) else [str(p).strip() for p in prompts if str(p).strip()]
    if not prompts:
        raise ValueError("give at least one text prompt (what to segment)")
    if len(set(prompts)) != len(prompts):
        raise ValueError("prompts must be distinct")
    scan = as_scan(image, modality, sequence, series, spacing, log)
    if name:
        scan.name = name
    be = llm.Backend(model, provider=provider, base_url=base_url, coords=coords, max_tokens=max_tokens,
                     send_effort=send_effort, api_key=api_key)
    cfg = config or pipeline.make_config(preset, max_images, **(settings or {}))
    if effort is not None:
        cfg.effort = effort
    if contour_effort is not None:
        cfg.contour_effort = contour_effort
    work = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="radcontour_"))
    rec = llm.Recorder(work / "records", be, offline=offline)
    vol, sp = scan.array, scan.spacing
    log(f"{scan.name}: {scan.modality}{' (' + scan.sequence + ')' if scan.sequence else ''}, {vol.shape[::-1]} voxels "
        f"(x, y, z), spacing {tuple(round(s, 2) for s in sp[::-1])} mm; model {be.describe()}")
    t0 = time.time()
    res = pipeline.run(vol, sp, scan.modality, prompts, rec, cfg, sequence=scan.sequence, log=log)
    result = Result(scan, prompts, res["masks"], res["plans"], res["targets"], be.model, be.provider, rec.calls,
                    rec.reused, dict(rec.usage), time.time() - t0, asdict(cfg), work if out_dir else None)
    if reference:
        from .metrics import dice, hd95
        gts = {}
        for p, path in reference.items():
            if p not in result.masks:
                continue
            g = loaders.load_label(path, scan.image)
            gts[p] = g
            result.metrics[p] = {"dice": round(dice(result.masks[p], g), 4),
                                 "hd95_mm": round(hd95(result.masks[p], g, sp), 2)}
            log(f"{p!r}: Dice {result.metrics[p]['dice']:.3f}, HD95 {result.metrics[p]['hd95_mm']:.1f} mm")
        result._gts = gts
    log(f"{rec.calls} model calls ({rec.reused} replayed from records), {rec.usage['input_tokens']:,} input / "
        f"{rec.usage['output_tokens']:,} output tokens, {time.time() - t0:.0f} s")
    if out_dir:
        result.save(out_dir, exports, log=log)
    return result
