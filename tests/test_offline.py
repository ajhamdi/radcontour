"""Offline tests: no API key, no network. A scripted stand-in model answers every call from the pixels it is shown
(it thresholds a bright sphere), so the whole pipeline, the loaders and every export run end to end."""

from __future__ import annotations

import json
import re
import struct
import zipfile

import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image
from skimage.measure import find_contours

import radcontour
from radcontour import export, geometry, llm, loaders, pipeline

SPACING = (2.5, 2.0, 2.0)                    # (z, y, x) mm
RADIUS = 20.0                                # mm


# --------------------------------------------------------------------------- #
# Synthetic CT: air, a cylindrical body (0 HU) and a sphere (200 HU)           #
# --------------------------------------------------------------------------- #
def phantom():
    Z, Y, X = 36, 80, 80
    z, y, x = np.mgrid[:Z, :Y, :X].astype(float)
    zc, yc, xc = Z / 2, Y / 2 + 3, X / 2 - 4
    vol = np.full((Z, Y, X), -1000.0, np.float32)
    vol[((y - Y / 2) * SPACING[1]) ** 2 + ((x - X / 2) * SPACING[2]) ** 2 <= 70 ** 2] = 0.0
    sphere = (((z - zc) * SPACING[0]) ** 2 + ((y - yc) * SPACING[1]) ** 2 + ((x - xc) * SPACING[2]) ** 2) <= RADIUS ** 2
    vol[sphere] = 200.0
    return vol, sphere


def phantom_image():
    vol, sphere = phantom()
    img = sitk.GetImageFromArray(vol)
    img.SetSpacing(SPACING[::-1])
    img.SetOrigin((-80.0, -80.0, -45.0))
    return img, sphere


# --------------------------------------------------------------------------- #
# A stand-in model that reads the images                                       #
# --------------------------------------------------------------------------- #
def _bright_box(img: Image.Image):
    a = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(a > 200)
    return None if ys.size < 4 else [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _bright_loop(img: Image.Image):
    a = (np.asarray(img.convert("L")) > 200).astype(float)
    if a.sum() < 8:
        return None
    cs = find_contours(np.pad(a, 1), 0.5)
    c = max(cs, key=len)[:-1] - 1
    idx = np.linspace(0, len(c) - 1, 24).astype(int)
    return [[float(p[1]), float(p[0])] for p in c[idx]]


def fake_call(be, prompt, images, effort=None, max_tokens=None):
    if "preparing to segment" in prompt:
        n = len(re.findall(r'^\d+\. "', prompt, re.M))
        t = [{"id": i + 1, "window": "soft_tissue", "appearance": "a bright round mass", "location": "mid body",
              "multiplicity": "single", "shape": "solid", "size_mm": 40, "confounders": ""} for i in range(n)]
        return llm.Reply(json.dumps({"targets": t}), "end_turn", {"input_tokens": 1, "output_tokens": 1})
    if "locating targets" in prompt or "locating \"" in prompt:
        dets = []
        for k, (_, img) in enumerate(images):
            b = _bright_box(img)
            if b:
                dets.append({"view": k + 1, "box": b})
        body = {"targets": [{"id": "T1", "detections": dets}]} if "locating targets" in prompt else {"detections": dets}
        return llm.Reply(json.dumps(body), "end_turn", {"input_tokens": 1, "output_tokens": 1})
    crops = []
    for k in range(len(images) // 2):
        loop = _bright_loop(images[2 * k + 1][1])
        crops.append({"crop": k + 1, "present": bool(loop),
                      "loops": [{"role": "outer", "points": loop}] if loop else []})
    return llm.Reply("Here you go:\n```json\n" + json.dumps({"crops": crops}) + "\n```", "end_turn",
                     {"input_tokens": 1, "output_tokens": 1})


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(llm, "call", fake_call)
    for v in sum(llm.KEY_VARS.values(), ()):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(llm, "load_dotenv_if_present", lambda: None)


def _dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


# --------------------------------------------------------------------------- #
# Geometry and coordinates                                                     #
# --------------------------------------------------------------------------- #
def test_interpolate_caps_and_blends():
    Z, Y, X = 30, 64, 64
    yy, xx = np.mgrid[:Y, :X]
    disc = lambda r: (yy - 32) ** 2 + (xx - 32) ** 2 <= r * r
    m = geometry.interpolate({5: None, 10: disc(8), 20: disc(16), 25: None}, (Z, Y, X), (2.0, 1.0, 1.0))
    zs = np.nonzero(m.any((1, 2)))[0]
    assert zs.min() > 5 and zs.max() < 25
    assert disc(8).sum() < m[15].sum() < disc(16).sum()


def test_grid_and_pixel_coordinates():
    assert llm.boxes_to_pixels([[100, 200, 300, 400]], [(1000, 500)], grid=True) == [[200.0, 50.0, 400.0, 150.0]]   # box_2d is y first
    assert llm.boxes_to_pixels([[1, 2, 3, 4]], [(10, 10)], grid=False) == [[1, 2, 3, 4]]
    loops = [[{"role": "outer", "points": [[500, 500], [1000, 0], [0, 1000]]}]]
    assert llm.loops_to_pixels(loops, [(200, 100)], grid=True)[0][0]["points"][0] == [100.0, 50.0]


def test_provider_routing(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv_if_present", lambda: None)
    assert llm.infer_provider("claude-sonnet-5-5") == "anthropic"
    assert llm.infer_provider("gemini-3.8-flash") == "gemini"
    assert llm.infer_provider("gpt-6.1-terra") == "openai"
    assert llm.infer_provider("qwen/qwen3.8-27b") == "openrouter"
    assert llm.coord_convention("google/gemini-3.8-flash") == "grid"
    assert llm.coord_convention("qwen/qwen3.5-397b-a17b") == "grid"
    assert llm.coord_convention("claude-haiku-5-5") == "pixel"
    be = llm.Backend("my-vlm", base_url="http://localhost:9999/v1")
    assert be.provider == "local" and be.max_tokens == 16000 and be.coords == "pixel"
    for v in sum(llm.KEY_VARS.values(), ()):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    with pytest.raises(RuntimeError, match="no model provider"):
        llm.Backend()
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert llm.Backend().model == "gemini-3.8-flash"


def test_local_server_request(monkeypatch):
    import httpx
    seen = {}

    class R:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "<think>hmm</think>{\"ok\": 1}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, body=json)
        return R()

    monkeypatch.setattr(httpx, "post", post)
    be = llm.Backend("my-vlm", provider="local", base_url="http://localhost:9999/v1")
    rep = llm.call(be, "hello", [("VIEW 1", Image.new("L", (8, 8)))], effort="xhigh")
    assert rep.text == '{"ok": 1}' and rep.stop_reason == "end_turn"
    assert seen["url"] == "http://localhost:9999/v1/chat/completions"
    body = seen["body"]
    assert body["max_tokens"] == 16000 and "reasoning_effort" not in body
    assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_json_salvage():
    text = '{"crops": [{"crop": 1, "present": true, "loops": [{"points": [[1, 2], [3, 4], [5, "6\\"x"]]}]}, {"crop": 2, "pre'
    objs = llm.json_objects(text)
    assert any(o.get("crop") == 1 for o in objs)


# --------------------------------------------------------------------------- #
# Loaders                                                                      #
# --------------------------------------------------------------------------- #
def write_dicom_series(img: sitk.Image, folder, modality="CT", description="AX ABD"):
    folder.mkdir(parents=True, exist_ok=True)
    arr = sitk.GetArrayFromImage(img).astype(np.int16)
    w = sitk.ImageFileWriter()
    w.KeepOriginalImageUIDOn()
    uid = "1.2.826.0.1.3680043.2.1125." + "1" * 8
    study = "1.2.826.0.1.3680043.2.1125." + "2" * 8
    for k in range(arr.shape[0]):
        sl = sitk.GetImageFromArray(arr[k])
        sl.SetSpacing(img.GetSpacing()[:2])
        pos = img.TransformIndexToPhysicalPoint((0, 0, k))
        tags = {"0008|0060": modality, "0008|103e": description, "0020|000e": uid, "0020|000d": study,
                "0008|0016": "1.2.840.10008.5.1.4.1.1.2", "0008|0018": f"{uid}.{k + 1}",
                "0020|0013": str(k + 1), "0020|0032": "\\".join(map(str, pos)),
                "0020|0037": "1\\0\\0\\0\\1\\0", "0020|0052": study + ".9", "0008|0020": "20260101",
                "0008|0030": "120000", "0010|0040": "O", "0010|0030": "", "0020|0010": "1", "0008|0050": "1",
                "0008|0090": "", "0008|0070": "Test",
                "0018|0050": str(img.GetSpacing()[2]), "0028|1053": "1", "0028|1052": "0",
                "0010|0010": "Test^Phantom", "0010|0020": "0001", "0020|0011": "3"}
        for k_, v in tags.items():
            sl.SetMetaData(k_, v)
        w.SetFileName(str(folder / f"slice{k:03d}.dcm"))
        w.Execute(sl)
    return folder


def test_nifti_and_dicom_loading(tmp_path):
    img, _ = phantom_image()
    sitk.WriteImage(img, str(tmp_path / "ct.nii.gz"))
    scan = loaders.load(tmp_path / "ct.nii.gz", log=lambda s: None)
    assert scan.modality == "CT" and scan.name == "ct" and scan.array.shape == (36, 80, 80)

    d = write_dicom_series(img, tmp_path / "study" / "series1")
    series = loaders.list_series(tmp_path / "study")
    assert len(series) == 1 and series[0]["modality"] == "CT" and series[0]["n_files"] == 36
    s2 = loaders.load(tmp_path / "study", log=lambda s: None)
    assert s2.modality == "CT" and s2.array.shape == (36, 80, 80) and len(s2.dicom_files) == 36
    np.testing.assert_allclose(s2.spacing, SPACING, atol=1e-3)
    np.testing.assert_allclose(s2.array, scan.array, atol=1)            # same voxels, same orientation

    with zipfile.ZipFile(tmp_path / "study.zip", "w") as z:
        for f in d.iterdir():
            z.write(f, f"export/{f.name}")
    s3 = loaders.load(tmp_path / "study.zip", log=lambda s: None)
    assert s3.modality == "CT" and s3.array.shape == (36, 80, 80)


# --------------------------------------------------------------------------- #
# The whole pipeline with the stand-in model                                    #
# --------------------------------------------------------------------------- #
def test_full_pipeline_exports_and_replay(tmp_path, fake_model):
    img, sphere = phantom_image()
    out = tmp_path / "run"
    res = radcontour.segment(img, ["bright sphere"], modality="CT", model="claude-haiku-5-5", out_dir=out,
                             exports="all", log=lambda s: None)
    m = res.masks["bright sphere"]
    assert _dice(m, sphere) > 0.85
    true_ml = 4 / 3 * np.pi * RADIUS ** 3 / 1000
    assert abs(res.volume_ml("bright sphere") - true_ml) / true_ml < 0.2
    row = res.measurements[0]
    assert row["found"] and row["parts"] == 1 and 30 < row["longest_axial_diameter_mm"] < 50
    assert 150 < row["intensity_mean"] <= 200

    for f in ("mask_bright_sphere.nii.gz", "labels.nii.gz", "labels.json", "labels_itksnap.txt",
              "segmentation.seg.nrrd", "mesh_bright_sphere.stl", "surfaces.glb", "measurements.csv", "viewer.html",
              "planes.png", "surface.png", "keyframes_bright_sphere.png", "result.json"):
        assert (out / f).exists(), f
    nii = sitk.ReadImage(str(out / "mask_bright_sphere.nii.gz"))
    assert sitk.GetArrayFromImage(nii).sum() == m.sum()
    r = sitk.ImageFileReader()
    r.SetFileName(str(out / "segmentation.seg.nrrd"))
    r.ReadImageInformation()
    assert r.GetMetaData("Segment0_Name") == "bright sphere"
    glb = (out / "surfaces.glb").read_bytes()
    magic, version, length = struct.unpack("<III", glb[:12])
    assert magic == 0x46546C67 and version == 2 and length == len(glb)
    n_tri = struct.unpack("<I", (out / "mesh_bright_sphere.stl").read_bytes()[80:84])[0]
    assert n_tri > 100
    html = (out / "viewer.html").read_text()
    assert "DecompressionStream" in html and len(html) > 10000
    summary = json.loads((out / "result.json").read_text())
    assert summary["targets"]["bright sphere"]["found"] and summary["calls"] >= 4

    # replay: every reply comes from the stored records, no call is made
    def boom(*a, **k):
        raise AssertionError("a model call was made during replay")
    llm.call = boom
    res2 = radcontour.segment(img, ["bright sphere"], modality="CT", model="claude-haiku-5-5", out_dir=out,
                              offline=True, exports="none", log=lambda s: None)
    assert res2.calls == 0 and res2.replayed == res.calls
    assert (res2.masks["bright sphere"] == m).all()


def test_dicom_in_dicom_seg_out(tmp_path, fake_model):
    pytest.importorskip("highdicom")
    import pydicom
    img, sphere = phantom_image()
    write_dicom_series(img, tmp_path / "study")
    out = tmp_path / "run"
    res = radcontour.segment(tmp_path / "study", ["bright sphere"], model="claude-haiku-5-5", out_dir=out,
                             exports="masks,dicom-seg", log=lambda s: None)
    assert res.scan.modality == "CT"
    ds = pydicom.dcmread(out / "segmentation.dcm")
    assert ds.Modality == "SEG" and ds.SegmentSequence[0].SegmentLabel == "bright sphere"
    assert int(ds.NumberOfFrames) == int(res.masks["bright sphere"].any((1, 2)).sum())


def test_config_presets():
    assert pipeline.make_config().kf_sub == 2
    assert pipeline.make_config("fast").kf_sub == 0
    c = pipeline.make_config(max_images=10)
    assert c.max_views + 2 <= 10 and c.fine_max == 10 and 2 * c.contour_chunk <= 10
    assert pipeline.parse_setting("crop_px=768") == ("crop_px", 768)
    with pytest.raises(ValueError):
        pipeline.make_config(nonsense=1)


def test_glb_writer_two_meshes(tmp_path):
    img, sphere = phantom_image()
    arr = np.zeros_like(sphere)
    arr[5:10, 10:20, 10:20] = True
    meshes = export.build_meshes({"a": sphere, "b": arr}, sitk.DICOMOrient(img, "LPS"))
    export.write_glb(tmp_path / "x.glb", meshes)
    data = (tmp_path / "x.glb").read_bytes()
    jlen = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + jlen])
    assert [m["name"] for m in gltf["meshes"]] == ["a", "b"] and len(gltf["materials"]) == 2
