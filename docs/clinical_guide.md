# Step-by-step guide (no programming needed)

This guide takes you from a fresh computer to a 3D segmentation of your own scan that you can review slice by slice
and open in 3D Slicer, ITK-SNAP or your PACS. It takes about 15 minutes the first time.

> RadContour is research software, not a medical device. Review every result before using it, and read
> [Privacy](#5-privacy-checklist) before sending any patient scan to a cloud model.

## 1. Install (once)

1. Install Python 3.10 or newer. The simplest way on Windows, macOS and Linux is
   [Miniconda](https://docs.conda.io/en/latest/miniconda.html). After installing, open the **Anaconda Prompt**
   (Windows) or a **Terminal** (macOS / Linux).
2. Install RadContour with everything (DICOM export and the web demo):

   ```bash
   pip install "radcontour[all] @ git+https://github.com/ajhamdi/radcontour"
   ```

   If `git` is missing, install it from [git-scm.com](https://git-scm.com/downloads) (or `conda install git`) and
   run the line again.
3. Check that it works, without any account or key:

   ```bash
   radcontour example sarcoma_mri --offline --open
   ```

   Your browser opens a page with a sarcoma outlined on an MRI. This replays a stored run; no data is sent anywhere.

## 2. Get access to a model (once)

RadContour needs a multimodal AI model. Pick one:

| option | what you need | notes |
|---|---|---|
| Anthropic Claude (recommended) | an API key from [console.anthropic.com](https://console.anthropic.com) | `claude-sonnet-5-5` (default, good value), `claude-fable-5-2` (most accurate, about 10x the cost), `claude-haiku-5-5` (cheapest) |
| Google Gemini | a key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `--model gemini-4-argon` or `gemini-3.8-flash` |
| OpenAI | a key from [platform.openai.com](https://platform.openai.com/api-keys) | `--model gpt-6.1-terra` |
| A model on your own computer or hospital server | a GPU and a model server | nothing leaves your network; see [local_models.md](local_models.md) (ask your IT or research computing team) |

Save the key in a text file named `.env` in the folder you work in (one line, no quotes):

```
ANTHROPIC_API_KEY=sk-ant-...
```

`radcontour models` shows which keys RadContour can see.

**Cost.** You pay the provider per use. In the paper, a volume cost about $0.14 with Claude Haiku 5.5 and about $1.5
with Claude Sonnet 5.5 on average; scans with many targets or large structures cost more. Every run reports how many
calls and tokens it used (in `result.json`).

## 3. Export your scan

From your PACS or workstation, export the series as **DICOM** to a folder (or a zip file). Prefer a de-identified
(anonymized) export. NIfTI (`.nii.gz`), MHA and NRRD files work too.

If the folder holds several series (for example several MRI sequences), list them:

```bash
radcontour series path/to/exported_folder
```

```
  #  modality  slices  description
  1  MR            24  AX T1
  2  MR            24  AX T2 FLAIR
  3  MR           176  SAG T1 MPRAGE POST
```

RadContour uses the largest CT / MR / PET series unless you choose one with `--series`.

## 4. Segment

```bash
radcontour segment path/to/exported_folder -p "liver" "spleen" --open
radcontour segment path/to/exported_folder --series 3 -p "enhancing brain tumor" --open
radcontour segment path/to/pet_ct_export --series 2 -p "fdg-avid tumor" --open
```

- `-p` lists what to segment, one quoted phrase per target. Use the words you would use in a report: "left kidney",
  "hepatic vessels", "soft tissue mass of the thigh", "pancreatic tumor". Name the side when it matters.
- For MRI the series description (for example "AX T2 FLAIR") is passed to the model. If it is cryptic, add
  `--sequence FLAIR` (or T1, T2, "T1 post-contrast", DWI).
- For a NIfTI file of an MRI or PET scan, add `--modality MR` or `--modality PET` (CT is detected by itself).

The run takes a few minutes. It prints each step, then for every target its volume, number of parts and longest axial
diameter. With `--open`, the viewer opens in your browser at the end.

If the run stops (network problem, closed laptop), run the same command again: finished steps are reused.

## 5. Review the result

The results are in `radcontour_output/<scan name>/`.

**In the browser:** open `viewer.html`. Three linked views (axial, coronal, sagittal) show the scan with the masks;
click to move the crosshair, scroll to change the slice, pick a window preset (soft tissue, lung, bone, ...), switch
targets on and off, or show outlines only. The 3D panel shows the surfaces. The table lists the measurements. The file
contains everything, so you can send it to a colleague.

**In 3D Slicer** ([slicer.org](https://www.slicer.org)): drag the DICOM folder (or the NIfTI scan) into Slicer, then
drag `segmentation.seg.nrrd` in. The targets appear as named, coloured segments in the Segment Editor, where you can
correct them by hand, and in the Segment Statistics module.

**In ITK-SNAP** ([itksnap.org](http://www.itksnap.org)): open the scan, then *Segmentation > Open Segmentation* with
`labels.nii.gz`, then *Segmentation > Import Label Descriptions* with `labels_itksnap.txt`.

**In your PACS / OHIF:** with DICOM input and the `[dicom]` extra installed, `segmentation.dcm` is a DICOM-SEG object
that references the original series; import it like any other DICOM file.

**3D printing or presentations:** `mesh_<target>.stl` (one per target, patient coordinates) or `surfaces.glb` (all
targets, coloured; opens in PowerPoint, Blender and the Windows 3D Viewer).

**Numbers:** `measurements.csv` opens in Excel. Volumes are in ml; extents and diameters in mm; intensity is in HU for
CT. These describe the predicted mask; they are not validated clinical measurements.

**When a result looks wrong:**

1. Look at `keyframes_<target>.png`: the zoomed slices the model traced, with its points. A good outline on the wrong
   structure means the model misrecognized it; a rough outline on the right one means the target is hard to see.
2. Read the plan in `result.json` (`"plans"`): where the model expected the target and what it thought it looks like.
3. Rephrase the prompt (more specific, with the side or the organ it belongs to), give `--sequence`, or try a stronger
   model (`--model claude-fable-5-2`).

## 6. Privacy checklist

- Rendered slice images (not the DICOM files, and no header data except the modality and MR series description) are
  sent to the model provider you chose. Check that your institution allows this for the data you use, for example
  under a data processing agreement with the provider.
- Use de-identified exports. Images can still contain identifying details (burned-in text, a face in head scans).
- For data that must not leave your network, use a [local model](local_models.md).
- Everything RadContour writes stays in the output folder on your computer.

## 7. The web demo instead of the command line

```bash
python -m pip install "radcontour[demo] @ git+https://github.com/ajhamdi/radcontour"
git clone https://github.com/ajhamdi/radcontour.git && cd radcontour
python demo/app.py
```

Then open http://localhost:7860, upload the scan (a NIfTI file, a zip of the DICOM folder, or the DICOM files), type
the targets one per line, choose the provider, paste the key and press *Segment*. The demo runs on your computer.
