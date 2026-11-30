"""RadContour web demo (Gradio): upload a scan, type what to segment, look at the result in 3D.

    pip install "radcontour[demo] @ git+https://github.com/ajhamdi/radcontour"     # or, in a clone: pip install -e ".[demo]"
    python demo/app.py                    # then open http://localhost:7860

Runs on your own machine: the scan stays on it, except for the rendered slices sent to the model provider you pick
(choose "Local server" to keep everything on your network). A key typed in the page is used for that run only and is
never stored or logged. The bundled examples replay a stored run when no key is given.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE.parent / "radcontour").is_dir():          # running from a clone without installing
    sys.path.insert(0, str(HERE.parent))

import gradio as gr  # noqa: E402

import radcontour  # noqa: E402
from radcontour import llm  # noqa: E402

PROVIDERS = {
    "Anthropic (Claude)": ("anthropic", llm.DEFAULT_MODELS["anthropic"]),
    "Google (Gemini)": ("gemini", llm.DEFAULT_MODELS["gemini"]),
    "OpenAI": ("openai", llm.DEFAULT_MODELS["openai"]),
    "OpenRouter": ("openrouter", llm.DEFAULT_MODELS["openrouter"]),
    "Local server (OpenAI-compatible: vLLM, Ollama, LM Studio, ...)": ("local", ""),
}
EXAMPLES_DIR = HERE.parent / "examples"
EXAMPLES = [("chest_ct", "CT", "", "lung\ntrachea"), ("sarcoma_mri", "MR", "T1", "soft tissue lesion")]
DISCLAIMER = ("**Research software, not a medical device.** Results are not validated for diagnosis or treatment. "
              "Rendered slices of the scan are sent to the model provider you choose; use de-identified data or a "
              "local server.")


def _prompts(text: str) -> list:
    items = [s.strip() for s in re.split(r"[\n;,]+", text or "") if s.strip()]
    return list(dict.fromkeys(items))


def _stage_input(files, work: Path) -> Path:
    """Uploaded file(s) -> one path the loader understands (a volume file, a .zip, or a folder of DICOM files)."""
    paths = [Path(f if isinstance(f, str) else f.name) for f in (files or [])]
    if not paths:
        raise gr.Error("Upload a scan first (NIfTI / MHA / NRRD file, a .zip of a DICOM folder, or the DICOM files).")
    if len(paths) == 1 and (radcontour.loaders.is_volume_file(paths[0]) or paths[0].suffix.lower() == ".zip"):
        return paths[0]
    folder = work / "dicom"
    folder.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.copy2(p, folder / p.name)
    return folder


def _example_replay(src: Path, prompts: list, work: Path):
    """If the input is a bundled example with its own prompts, copy its stored replies -> (model, True)."""
    for name, *_ in EXAMPLES:
        root = EXAMPLES_DIR / name
        if (root / "image.nii.gz").exists() and src.resolve() == (root / "image.nii.gz").resolve():
            case = json.loads((root / "case.json").read_text())
            if set(prompts) == {t["prompt"] for t in case["targets"]} and (root / "reference" / "records").exists():
                (work / "records").mkdir(parents=True, exist_ok=True)
                for f in (root / "reference" / "records").glob("*.json"):
                    shutil.copy2(f, work / "records" / f.name)
                return json.loads((root / "reference" / "result.json").read_text())["model"], True
    return None, False


def on_provider(choice):
    provider, model = PROVIDERS[choice]
    local = provider == "local"
    return (gr.update(value=model, placeholder="model name served by your server" if local else ""),
            gr.update(visible=local), gr.update(visible=not local))


def run(files, modality, sequence, prompts_text, provider_choice, model, api_key, base_url, preset,
        progress=gr.Progress()):
    prompts = _prompts(prompts_text)
    if not prompts:
        raise gr.Error("Type at least one target, e.g. 'liver' or 'lung tumor' (one per line).")
    work = Path(tempfile.mkdtemp(prefix="radcontour_demo_"))
    src = _stage_input(files, work)
    provider, _ = PROVIDERS[provider_choice]
    replay_model, offline = (None, False)
    if not api_key and provider != "local" and not llm.has_credentials(provider):
        replay_model, offline = _example_replay(src, prompts, work)
        if not offline:
            raise gr.Error(f"Enter an API key for {provider_choice}, or pick the local server. The bundled examples "
                           "run without a key.")
    lines = []

    def log(s):
        lines.append(s)
        progress(None, desc=s[:120])

    try:
        res = radcontour.segment(
            src, prompts, modality=None if modality == "auto" else modality, sequence=sequence or None,
            model=replay_model or model or None, provider="auto" if offline else provider,
            base_url=(base_url or None) if provider == "local" else None, api_key=api_key or None,
            preset=preset, out_dir=work, offline=offline, log=log)
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}")
    rows = [[r["target"], r["volume_ml"] if r["found"] else "not found", r.get("parts", ""),
             r.get("longest_axial_diameter_mm", ""), r.get("extent_head_foot_mm", ""), r.get("intensity_mean", "")]
            for r in res.measurements]
    bundle = work / "radcontour_result.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.iterdir()):
            if f.is_file() and f.name != bundle.name:
                z.write(f, f.name)
    keyframes = [str(p) for p in sorted(work.glob("keyframes_*.png"))]
    glb = work / "surfaces.glb"
    note = ("Replayed the stored example run (no model call). " if offline else "") + \
        f"{res.calls} model calls with {res.model}, {res.seconds:.0f} s. Open viewer.html (in the zip) to scroll " \
        "through every slice."
    return (str(glb) if glb.exists() else None, str(work / "planes.png"), keyframes, rows,
            [str(bundle), str(work / "viewer.html")], note + "\n\n" + "\n".join(lines[-12:]))


def build() -> gr.Blocks:
    with gr.Blocks(title="RadContour") as demo:
        gr.Markdown("# RadContour\nText-prompted 3D segmentation of CT, MRI and PET with a multimodal LLM. "
                    "No training, no segmentation network.\n\n" + DISCLAIMER)
        with gr.Row():
            with gr.Column(scale=1):
                files = gr.File(label="Scan: NIfTI / MHA / NRRD, a .zip of a DICOM folder, or DICOM files",
                                file_count="multiple")
                prompts = gr.Textbox(label="What to segment (one per line)", lines=3, placeholder="liver\nleft kidney")
                with gr.Row():
                    modality = gr.Dropdown(["auto", "CT", "MR", "PET"], value="auto", label="Modality",
                                           info="auto: from the DICOM header, or CT detected from the values")
                    sequence = gr.Textbox(label="MR sequence (optional)", placeholder="T1, T2, FLAIR ...")
                provider = gr.Dropdown(list(PROVIDERS), value=list(PROVIDERS)[0], label="Model provider")
                model = gr.Textbox(value=PROVIDERS[list(PROVIDERS)[0]][1], label="Model")
                api_key = gr.Textbox(label="API key (used for this run only, never stored)", type="password")
                base_url = gr.Textbox(value=llm.LOCAL_URL, label="Local server URL", visible=False)
                preset = gr.Radio(["paper", "fast"], value="paper", label="Configuration",
                                  info="paper: the published setting; fast: about a third fewer calls, slightly less accurate")
                go = gr.Button("Segment", variant="primary")
            with gr.Column(scale=2):
                model3d = gr.Model3D(label="3D surfaces (drag to rotate)", clear_color=(0.06, 0.07, 0.09, 1.0),
                                     height=420)
                planes = gr.Image(label="Axial, coronal and sagittal planes through the targets")
                table = gr.Dataframe(headers=["Target", "Volume (ml)", "Parts", "Longest axial diameter (mm)",
                                              "Head-foot extent (mm)", "Mean intensity"], label="Measurements")
                downloads = gr.File(label="Downloads: all results (NIfTI, Slicer, STL / GLB, CSV) and viewer.html")
                keyframes = gr.Gallery(label="Keyframes as the model traced them", columns=2, height=360)
                status = gr.Markdown()
        provider.change(on_provider, provider, [model, base_url, api_key])
        examples = [[[str(EXAMPLES_DIR / n / "image.nii.gz")], m, s, p] for n, m, s, p in EXAMPLES
                    if (EXAMPLES_DIR / n / "image.nii.gz").exists()]
        if examples:
            gr.Examples(examples, [files, modality, sequence, prompts],
                        label="Examples (they replay a stored run when no key is given)")
        go.click(run, [files, modality, sequence, prompts, provider, model, api_key, base_url, preset],
                 [model3d, planes, keyframes, table, downloads, status])
    return demo


if __name__ == "__main__":
    build().queue().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"))
