<div align="center">

# RadContour: Can Frozen Multimodal LLMs Segment 3D Medical Images?

**[Abdullah Hamdi](https://abdullahamdi.com/) · [Carlos Hinojosa](https://carloshinojosa.me/)**

King Abdullah University of Science and Technology (KAUST)

[![arXiv](https://img.shields.io/badge/arXiv-2611.36109-b31b1b.svg)](https://arxiv.org/abs/2611.36109)
[![Website](https://img.shields.io/badge/website-radcontour-2ea44f.svg)](https://abdullahamdi.com/radcontour)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ajhamdi/radcontour/blob/main/notebooks/quickstart.ipynb)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<img src="assets/spleen_assembly.gif" width="60%">

**Segment any structure you can name in a CT, MRI or PET volume, with a frozen multimodal LLM.**

</div>

The MLLM sees rendered slices and draws outlines on a few of them; geometry turns the outlines into a 3D mask. No
training, no segmentation network. Reads DICOM, NIfTI, MHA and NRRD; writes NIfTI, DICOM-SEG, 3D Slicer segments,
STL / GLB surfaces and a one-file 3D viewer. Works with Claude, Gemini, GPT, OpenRouter or a model on your own GPU.

> Research software, not a medical device. See [Privacy](#privacy-and-intended-use) before using patient scans.

## News

- **[Nov 2026]** Code released. Paper: [arXiv:2611.36109](https://arxiv.org/abs/2611.36109). Project page:
  [abdullahamdi.com/radcontour](https://abdullahamdi.com/radcontour).

## Examples

The input scan scrolling through its axial slices (left), the ground truth (middle) and RadContour with Claude Sonnet
5.5 (right), from text prompts alone.

**Abdomen CT**: 13 organs ("spleen", "liver", "left kidney", "pancreas", "aorta", ...), mean Dice 74.2

<img src="assets/turntable_btcv.gif" width="100%">

**Heart MRI**: "left ventricle", "right atrium", "aorta", "pulmonary artery", ... (8 structures), mean Dice 75.8

<img src="assets/turntable_hvsmr.gif" width="100%">

**Pelvis CT**: "sacrum", "left hipbone", "right hipbone", mean Dice 93.9

<img src="assets/turntable_pengwin.gif" width="100%">

**Chest CT**: "lung" (Dice 97.9), "trachea" (Dice 76.2)

<img src="assets/turntable_lungs.gif" width="100%">

**Thigh MRI (T2)**: "soft tissue lesion", Dice 93.2

<img src="assets/turntable_sarcoma.gif" width="100%">

More cases and interactive 3D scenes are on the [website](https://abdullahamdi.com/radcontour).

## Results at a glance

Zero-shot Dice (x100), mean over benchmarks, from the paper. Our methods use no labels or examples from any benchmark;
the trained models (VoxTell: run by us with its released checkpoint; SAT: published numbers) learned from voxel labels.

| benchmarks | RadContour (Fable 5.2) | RadContour (Sonnet 5.5) | RadContour (Haiku 5.5) | best trained (VoxTell) | SAT |
|---|---:|---:|---:|---:|---:|
| 9 tumor and lesion benchmarks (CT, MRI, PET) | **58.7** | 44.5 | 37.1 | 58.4 | 28.2 |
| soft-tissue sarcoma (MRI) | **76.5** | 74.4 | 65.9 | 39.3 | 10.6 |
| bladder cancer, prompt "carcinoma" (MRI) | **43.0** | 41.8 | 30.8 | 23.3 | 9.6 |
| 5 anatomy benchmarks (heart, lungs, liver vessels, pelvis, pediatric organs) | | 66.5 | 62.6 | **74.0** | 66.8 |

RadContour is strongest where a concept is unusual for trained models; trained segmenters remain better on small
lesions, thin organs and the standard benchmarks they were built for.

## Installation

Python 3.10 or newer. From GitHub (gives you the `radcontour` command and `import radcontour`):

```bash
pip install "radcontour @ git+https://github.com/ajhamdi/radcontour"
pip install "radcontour[dicom] @ git+https://github.com/ajhamdi/radcontour"   # + DICOM-SEG export (highdicom)
pip install "radcontour[demo] @ git+https://github.com/ajhamdi/radcontour"    # + the web demo (Gradio)
pip install "radcontour[all] @ git+https://github.com/ajhamdi/radcontour"     # everything
```

Or from a clone (includes the examples and their stored runs):

```bash
git clone https://github.com/ajhamdi/radcontour.git
cd radcontour
pip install -e ".[all]"
```

New to Python? The [step-by-step guide](docs/clinical_guide.md) starts from a fresh computer.

## Quick start

### Without any API key

The repository ships two de-identified example volumes with expert ground truth, and every model reply of a finished
run on them. Replaying it runs the whole pipeline (rendering, parsing, 3D assembly, exports, scoring) with no network:

```bash
radcontour example sarcoma_mri --offline --open     # MRI, "soft tissue lesion"
radcontour example chest_ct --offline --open        # CT, "lung" and "trachea"
```

`--open` opens the result viewer in your browser. Drop `--offline` (and set a key) to run a model on them yourself.
The stored runs used Claude Sonnet 5.5 with the default configuration:

| example | target | Dice | HD95 (mm) | model calls |
|---|---|---:|---:|---:|
| `sarcoma_mri` (T1 MRI) | soft tissue lesion | 0.765 | 33.1 | 9 |
| `chest_ct` (CT) | lung | 0.969 | 24.1 | 31 (both targets) |
| `chest_ct` (CT) | trachea (airway tree in the reference) | 0.764 | 85.4 | |

### Your own scans

```bash
export ANTHROPIC_API_KEY=...                                   # or put it in a .env file (see .env.example)

radcontour segment ./CT_study/ -p liver spleen "left kidney"     # a DICOM folder: modality read from the header
radcontour segment study.zip -p "lung tumor"                     # a zip of DICOM files
radcontour series ./MR_study/                                    # several series? list them ...
radcontour segment ./MR_study/ --series 4 -p "brain tumor"       # ... and pick one
radcontour segment scan.nii.gz -p "urinary bladder"              # NIfTI / MHA / NRRD (CT is detected)
radcontour segment brain.nii.gz --modality MR --sequence FLAIR -p "white matter lesion"
radcontour segment pet.nii.gz --modality PET -p "fdg-avid tumor"
radcontour segment scans/ -p liver -o results/                   # every scan in a folder, one result folder each
```

Results go to `radcontour_output/<scan name>/` (or `-o`). The run prints, per target, its volume, number of parts
and longest axial diameter, and where to find the files. Useful options:

| option | effect |
|---|---|
| `--model`, `-m` | the vision model (default: the first provider with a key, [below](#models-and-api-keys)) |
| `--base-url URL` | a local OpenAI-compatible server instead of a cloud API ([local models](docs/local_models.md)) |
| `--preset fast` | about a third fewer and cheaper calls, 1 to 3 Dice lower |
| `--reference liver=gt.nii.gz` | score against a reference mask (Dice, HD95) |
| `--export ...` | choose outputs: `masks,labels,meshes,viewer,figures,measurements,dicom-seg`, `all` or `none` |
| `--open` | open the viewer in the browser when done |
| `--offline` | replay stored replies only, never call a model |
| `--max-images N`, `--set key=value` | cap images per call (small local servers); change any setting |

Run `radcontour segment --help` for everything. A run that stops (network error, Ctrl+C) resumes from its stored
calls when you run the same command again.

### Writing good prompts

One target per prompt, in the words a radiologist would use: `"left kidney"`, `"hepatic vessels"`,
`"enhancing tumor"`, `"fdg-avid lymph nodes"`. Name the side when it matters. For MRI, `--sequence` (T1, T2, FLAIR,
T1 post-contrast) helps the model read intensities. The model writes a plan for each prompt first (window,
appearance, location, look-alikes); it is in `result.json` and is the first thing to check when a result is off.

## Visualizing Outputs

<img src="assets/viewer.jpg" width="100%">

`viewer.html` of the chest CT example: linked axial, coronal and sagittal views with window presets, and the 3D
surfaces with the current slice planes.

| file | open it with |
|---|---|
| `viewer.html` | any browser: axial / coronal / sagittal views with the masks, CT window presets, 3D surfaces, measurements; one file you can send |
| `mask_<target>.nii.gz` | 3D Slicer, ITK-SNAP, MITK, nibabel / SimpleITK (one binary mask per target, on the scan's grid) |
| `segmentation.seg.nrrd` | 3D Slicer: drag and drop next to the scan; named, coloured segments |
| `labels.nii.gz` + `labels_itksnap.txt` | ITK-SNAP: load as segmentation, then import the label descriptions |
| `segmentation.dcm` | PACS, OHIF, Slicer (DICOM-SEG referencing the source series; DICOM input with `[dicom]` installed) |
| `mesh_<target>.stl` | 3D Slicer (patient coordinates), MeshLab, 3D printing |
| `surfaces.glb` | Blender, PowerPoint, Windows 3D Viewer, online glTF viewers (all targets, coloured) |
| `measurements.csv` | spreadsheets: volume (ml), parts, extents (mm), longest axial diameter, centroid, intensity statistics |
| `planes.png`, `surface.png`, `keyframes_<target>.png` | quick-look figures; the keyframes as the model saw and traced them |
| `result.json`, `keyframes_<target>.json`, `records/` | the plan, every keyframe outline, every model reply, token counts |

Measurements are geometric descriptions of the predicted mask, not validated clinical measurements.

## Python API

```python
import radcontour

res = radcontour.segment("scan.nii.gz", ["liver", "left kidney"], modality="CT",
                         model="claude-sonnet-5-5", out_dir="results/scan")   # out_dir: also write every file

res.masks["liver"]                 # (z, y, x) bool, LPS orientation, on the scan's grid
res.volume_ml("liver")             # 1534.2
res.measurements                   # list of dicts: volume, parts, extents, centroid, intensity statistics
res.mask_image("liver")            # SimpleITK image with the scan's geometry
res.meshes()                       # surfaces: vertices in patient (LPS) mm, faces
res.plans["liver"]                 # what the model planned: window, appearance, location, size, shape
res.targets["liver"]["keyframes"]  # every traced keyframe with the model's outline points
res.usage, res.calls               # tokens and model calls
res.show()                         # matplotlib figure: three planes with the outlines
res.save("other/folder", exports="masks,meshes,viewer")
```

`image` can be a file, a DICOM folder or zip (`series=` to pick one), a SimpleITK image, or a numpy array with
`spacing=(sz, sy, sx)`. Every command line option is a keyword argument (`provider=`, `base_url=`, `api_key=`,
`preset=`, `settings={"kf_sub": 0}`, `offline=`, `reference={...}`). Lower-level pieces: `radcontour.load` /
`radcontour.list_series` (reading scans), `radcontour.pipeline.run` (the four stages on an array),
`radcontour.export` (all writers), `radcontour.viewer.build` (the HTML viewer).

## Models and API keys

You need **one** key, or a local server. Put it in a `.env` file (copy [`.env.example`](.env.example)) or export it:

| provider | environment variable | default `--model` | other good choices |
|---|---|---|---|
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` | `claude-fable-5-2` (most accurate), `claude-opus-5-5`, `claude-haiku-5-5` (cheapest) |
| Google Gemini | `GEMINI_API_KEY` (or Vertex AI) | `gemini-3.8-flash` | `gemini-4-argon`, `gemini-4-carbon` |
| OpenAI | `OPENAI_API_KEY` | `gpt-6.1-terra` | `gpt-6-luna` (cheap) |
| OpenRouter | `OPENROUTER_API_KEY` | `google/gemini-3.8-flash` | any vision model slug, e.g. `qwen/qwen3.8-27b` |
| your own server | none | the server's model | see [docs/local_models.md](docs/local_models.md) |

The provider follows from the model name (`claude-*`, `gemini-*`, `gpt-*`, a slug with `/` for OpenRouter); set it
with `--provider` if needed. `radcontour models` shows which keys are found. Vertex AI instead of a Gemini key:
`GOOGLE_GENAI_USE_VERTEXAI=true`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` and application default credentials.

**Which model?** Accuracy follows the backbone. From the paper's backbone study (25 MLLMs, the same 10 pelvic CT
volumes, 3 bones each; Dice x100 and API cost per volume at the time):

| model | Dice | $ / volume | | model | Dice | $ / volume |
|---|---:|---:|---|---|---:|---:|
| Claude Fable 5.2 | 89.4 | 12.1 | | Gemini 4 Hydrogen | 85.1 | 4.1 |
| GPT-6.1 Terra | 88.7 | 1.4 | | Claude Haiku 5.5 | 82.5 | 0.20 |
| Claude Opus 5.5 | 88.5 | 4.2 | | Gemini 3.8 Flash | 81.2 | 3.2 |
| Gemini 4 Carbon | 88.3 | 12.3 | | GPT-6 Luna | 73.8 | 0.15 |
| Gemini 4 Argon | 88.1 | 4.3 | | GLM 5.3 Flash (open weights) | 51.7 | 0.14 |
| Claude Sonnet 5.5 | 86.9 | 1.7 | | Qwen3.8 27B (open weights) | 41.9 | 0.28 |

Cost grows with the number of targets and the size of the structures (more keyframes). Across all the paper's
benchmarks the average was about \$0.14 per volume with Haiku 5.5 and \$1.5 with Sonnet 5.5. A typical volume takes a
few minutes; targets run in parallel. Every run logs its calls and tokens (`result.json`, `res.usage`).

**New models.** Models differ in how they write coordinates: in pixels, or on a 0-1000 grid. `radcontour calibrate
--model <name>` draws shapes at known positions, asks for their boxes both ways and tells you which `--coords` to use.

## Run it on your own GPU

Any server that speaks the OpenAI Chat Completions API with image input works (vLLM, SGLang, Ollama, LM Studio,
llama.cpp, TGI). With a local server, **nothing leaves your machine**:

```bash
vllm serve <vision-model> --limit-mm-per-prompt '{"image": 64}' --max-model-len 65536     # any HF vision model
radcontour segment scan.nii.gz -p liver --base-url http://localhost:8000/v1 --max-images 24
```

A call carries up to 50 images (coarse localization), so the server must accept that many, or use `--max-images N`
to split the work into smaller calls. Accuracy follows the model: the open-weight models we tested are well below the
best cloud models (table above), so check results carefully. Details, Ollama / LM Studio recipes and troubleshooting:
[docs/local_models.md](docs/local_models.md).

## Web demo

```bash
pip install "radcontour[demo] @ git+https://github.com/ajhamdi/radcontour"    # or, in a clone: pip install -e ".[demo]"
python demo/app.py                                                           # http://localhost:7860
```

Upload a NIfTI / MHA / NRRD file, a zip of a DICOM folder, or the DICOM files themselves; type the targets; pick a
provider (or a local server) and paste a key (used for that run only, never stored). You get the 3D surfaces, the
three planes, the keyframes as traced, the measurements, and a zip with every file. The two examples run without a key.

## Use it from AI agents

The MCP server gives assistants such as Claude Code, Claude Desktop or Cursor two tools: `list_dicom_series` and
`segment_scan` (masks, surfaces, viewer and measurements for free-text targets).

```bash
pip install "radcontour[mcp] @ git+https://github.com/ajhamdi/radcontour"
claude mcp add radcontour -e ANTHROPIC_API_KEY=your-key -- python -m radcontour.mcp_server
claude mcp add radcontour-local -- python -m radcontour.mcp_server --base-url http://localhost:8000/v1
# then ask: "segment the liver and spleen in ~/scans/case12 and tell me their volumes"
```

## Privacy and intended use

- **What is sent.** Rendered slice images (PNG) and the text prompt go to the model provider you choose. RadContour
  sends no DICOM header data except the modality and, for MRI, the series description. Pixels can still identify a
  person (burned-in text, face reconstruction from head scans): use de-identified scans, a provider agreement that
  covers your data, or a [local model](docs/local_models.md).
- **What is stored.** Everything stays in the output folder on your machine: masks, figures and `records/` (the
  model's replies). `records/` holds no images.
- **Not for clinical use.** RadContour is research software. It can miss targets, outline the wrong structure, or
  include neighbouring tissue; always review the result (the viewer shows every slice) before using it in any
  analysis. Model behaviour can change when a provider updates a model.

## Testing and development

```bash
pip install -e ".[dev,dicom]"
python -m pytest          # offline: a scripted stand-in model, synthetic CT and DICOM; no key, no network
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the layout of the code and how to add a provider or an export.

## Citation

```bibtex
@misc{hamdi2026radcontourfrozenmultimodalllms,
      title={RadContour: Can Frozen Multimodal LLMs Segment 3D Medical Images?}, 
      author={Abdullah Hamdi and Carlos Hinojosa},
      year={2026},
      eprint={2611.36109},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.36109}, 
}
```

RadContour builds on [LLMSeg](https://github.com/ajhamdi/llmseg-code) (2D text-prompted segmentation with MLLMs and
B-splines).

## Acknowledgements

The example volumes come from AeroPath (Støverud et al., CC BY 4.0) and the Soft-tissue-Sarcoma collection of The
Cancer Imaging Archive (Vallières et al., CC BY 3.0); see [examples/README.md](examples/README.md). We thank the
creators of every benchmark used in the paper for making their data available.

## License

Code: [MIT](LICENSE). The example data keep their own licenses (above).
