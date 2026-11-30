# Evaluation, reproducibility and configuration

This page is for researchers: how to score RadContour on your own labelled data, how runs are recorded and replayed,
the default configuration, the coordinate conventions, and the paper's main numbers. The benchmark harness, the
baselines and the ablation code of the paper are not part of this release; the pipeline and its defaults are.

## Scoring on your own labelled data

Give reference masks per prompt:

```bash
radcontour segment scan.nii.gz -p liver spleen --reference liver=liver_gt.nii.gz spleen=spleen_gt.nii.gz
```

or describe a case in a `case.json` (this is how the bundled examples are stored):

```json
{"image": "image.nii.gz", "modality": "MR", "sequence": "T1",
 "targets": [{"prompt": "soft tissue lesion", "gt": "gt_soft_tissue_lesion.nii.gz"}]}
```

```bash
radcontour segment --case path/to/case.json -o results/case
```

Reference masks are resampled onto the scan's grid (nearest neighbour) when needed. Dice and HD95 (95th percentile of
the symmetric surface distances, mm) are printed, written to `result.json` and `measurements.csv`, and drawn as
dashed white outlines in `planes.png` / `surface.png`. In Python: `radcontour.segment(..., reference={...})` and
`res.metrics`.

For a dataset, loop in Python and collect `res.metrics` per case; every case's calls are stored in its own output
folder, so an interrupted sweep resumes where it stopped.

## Records and exact replay

Every model call is stored as `records/<stage>.json`:

```json
{"signature": "a3f1...", "model": "claude-sonnet-5-5", "effort_used": "xhigh", "stop_reason": "end_turn",
 "usage": {"input_tokens": 41233, "output_tokens": 5120}, "seconds": 38.2, "n_images": 16, "reply": "..."}
```

The signature hashes the model name, the coordinate convention, the effort, the prompt text and the exact pixels of
every image. Before a call, RadContour looks for a record with the same name and signature and reuses its reply. Hence:

- **`--offline`** replays a finished run exactly (no key, no network) and fails loudly if any input differs.
- **Resume**: a stopped run continues from its last stored call.
- **Changing only deterministic steps** (assembly, snapping, exports) costs no calls: re-run with the same model.
- Stage names: `plan`, `localize_<window>`, `fine<k>__<target>`, `contour<k>__<target>`, `grow<r>_<k>__<target>`,
  `subcontour<k>__<target>`, `recontour<k>__<target>`.

`keyframes_<target>.json` holds every traced keyframe: slice index, crop, the loops as returned (pixels of the CROP
image) and in slice coordinates, and whether the model answered present / absent.

Model replies are stochastic; two live runs differ slightly. Compare variants on many cases, or offline on stored
records.

## Default configuration

The defaults (`radcontour.Config`) are the configuration behind the paper's main results. s = the plan's typical size
of the target (50 mm for non-solid shapes, at least 10 mm).

| setting | value |
|---|---|
| plan | one call; overview views: axial, coronal, sagittal through the body centre, 512 px (maximum-intensity projections on PET) |
| coarse localization | 16 to 48 axial views over the body, at most s / 2 apart, 768 px, + one coronal and one sagittal context view; one call per display window |
| fine localization | slices at most min(8 mm, s / 2) apart over the coarse extent +/- one coarse view spacing (whole body for multi-part targets), 768 px, <= 24 per call |
| parts | boxes linked across slices into tracks (IoU >= 0.05 or centre distance <= 0.6 x diagonal); at most 40 parts, 6 keyframes each, 64 in all |
| keyframes | at most min(8 mm, s / 2) apart, 3 to 16 per structure, + one probe slice beyond each end; then 2 extra keyframes in every gap next to a present keyframe |
| crops | box + 30 % margin (at least 8 mm), at least 24 mm; CROP 1024 px, FULL 448 px |
| contour calls | <= 8 keyframes per call (balanced), 8 to 40 points per loop, effort `xhigh` (the highest below `max` on Claude 5.x) |
| growth | while an end keyframe is present, one more probe beyond it, at most 3 rounds |
| re-crop | a loop within 2 % of the crop border is traced again on a crop enlarged by 50 % toward that side |
| assembly | signed-distance blending per part; next to an absent keyframe the shape shrinks to nothing halfway |
| snapping | band b = clip(0.08 x median cross-section diameter, 1, 8) mm, 6 mm outside shell, robust (median / MAD) intensity models, applied when separability >= 0.5 |

Change any field with `--set key=value` (command line) or `settings={...}` / `config=radcontour.make_config(...)`
(Python). Presets: `paper` (default) and `fast` (`kf_sub=0`, contour effort `high`: about a third fewer calls; in
the paper's ablation with Haiku 5.5 these cost about 1 and 2 Dice points on anatomy). `--max-images N` caps the
images per call for small servers (it changes how many views go into each call, not the views themselves).

## Conventions

- **Orientation.** Volumes are reoriented to LPS; arrays are (z, y, x) with x toward the patient's left, y toward
  posterior, z toward superior. Axial views are shown in radiological convention (patient right on the image left,
  anterior at the top); coronal and sagittal views with superior at the top. The prompts state these conventions.
- **Coordinates.** Everything stored or passed between stages is in slice coordinates (col, row). What goes to and
  from the model is in the pixels of the image it was shown, or on its 0-1000 grid; each rendered view's `ViewGeom`
  converts. Grid replies are rescaled all-or-nothing per reply (a reply with any value above 1000 was written in pixels).
- **Malformed replies** are parsed tolerantly (code fences, surrounding prose); a reply that is cut off keeps every
  entry that arrived complete. An unanswered keyframe is left out of the assembly, not counted as absent.
- **Outputs** are written on the LPS-reoriented grid with the correct world geometry, so they overlay the original
  scan in any viewer; DICOM-SEG is resampled back onto the source series' own grid and slice order.
- **Scope.** Single-channel volumes (one CT, one MR sequence, or one PET). The paper's choice between several MR
  sequences of a study and its optional variants are not part of this release.

## The paper's main numbers

Zero-shot Dice x100 on identical cases. RadContour uses no label, example or tuning from any benchmark; the backbones'
own training data is not public. VoxTell was run by us with its released checkpoint; the other baselines are the
numbers published in the VoxTell paper. ‡: our case set differs from VoxTell's (ACRIN, HCC, QIN).

**Tumors and lesions**

| method | bladder cancer (MRI) | esophageal tumor (CT) | breast cancer‡ (PET) | sarcoma (MRI) | lung tumor‡ (PET) | MS (MRI) | adrenal tumor (CT) | liver lesions‡ (CT) | brain mets (MRI) | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAT | 9.6 | 0.0 | 58.3 | 10.6 | 77.1 | 13.7 | 0.1 | 62.3 | 22.2 | 28.2 |
| VoxTell | 23.3 | 69.1 | 69.7 | 39.3 | 62.3 | 72.4 | 76.7 | 66.3 | 46.7 | 58.4 |
| RadContour (Haiku 5.5) | 30.8 | 0.0 | 42.1 | 65.9 | 24.2 | 50.8 | 58.0 | 38.2 | 23.5 | 37.1 |
| RadContour (Sonnet 5.5) | 41.8 | 0.0 | 54.2 | 74.4 | 34.7 | 54.7 | 65.9 | 51.7 | 23.5 | 44.5 |
| RadContour (Fable 5.2) | 43.0 | 82.2 | 60.9 | 76.5 | 56.0 | 60.8 | 58.3 | 59.3 | 31.6 | 58.7 |

Datasets: FedBCa (Center 2), MedSeg Esophageal (one volume), QIN-Breast, Soft-Tissue-Sarcoma, ACRIN-NSCLC-FDG-PET,
ISBI 2015 MS, Adrenal-ACC-Ki67-Seg, HCC-TACE-Seg, BrainMetShare.

**Anatomy**

| method | organs, pediatric (CT) | lung & airway (CT) | liver & vessels (CT) | heart (MRI) | pelvic bones (CT) | mean |
|---|---:|---:|---:|---:|---:|---:|
| SAT | 68.8 | 88.0 | 37.7 | 43.4 | 96.1 | 66.8 |
| VoxTell | 72.8 | 89.7 | 57.2 | 52.7 | 97.6 | 74.0 |
| RadContour (Haiku 5.5) | 56.2 | 84.6 | 44.7 | 40.4 | 87.0 | 62.6 |
| RadContour (Sonnet 5.5) | 62.3 | 84.1 | 47.5 | 49.0 | 89.8 | 66.5 |

Datasets: Pediatric-CT-SEG, AeroPath, VEELA, HVSMR-2.0, PENGWIN.

**Standard 3D semantic segmentation benchmarks** (the trained models learned these structures from voxel labels):
BTCV / AMOS (MRI) / BraTS: RadContour (Sonnet 5.5) 76.7 / 69.9 / 73.9, (Haiku 5.5) 71.8 / 62.7 / 62.2; Swin-BOB
88.2 / 84.0 / 89.4; VoxTell 88.2 / 86.4 / 88.4. With Fable 5.2, BraTS reaches 77.1.

None of the benchmark datasets is redistributed here; they are available from their creators (TCIA, Zenodo, Grand
Challenge and the respective project pages).
