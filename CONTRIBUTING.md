# Contributing to RadContour

Bug reports, examples of wrong segmentations, support for new models and new export formats are all welcome.

## Setup

```bash
git clone https://github.com/ajhamdi/radcontour.git
cd radcontour
pip install -e ".[dev,dicom]"
python -m pytest            # offline: no API key, no network
```

## Where things live

| file | what |
|---|---|
| `radcontour/pipeline.py` | the four stages end to end, `Config` (the paper's defaults), presets |
| `radcontour/stages.py` | plan, coarse / fine localization, contouring: rendering views, filling prompts, parsing replies |
| `radcontour/prompts.py` | every prompt the model sees, and their rewrite for models that answer on a 0-1000 grid |
| `radcontour/geometry.py` | boxes, closed splines, keyframes, part tracks, signed-distance assembly, snapping |
| `radcontour/volume.py` | display windows, rendering of views, pixel <-> slice mapping (`ViewGeom`) |
| `radcontour/llm.py` | providers, keys, coordinate conventions, stored records and replay, tolerant JSON parsing |
| `radcontour/loaders.py` | DICOM / NIfTI / MHA / NRRD reading, series selection, modality detection |
| `radcontour/export.py`, `viewer.py`, `viz.py` | NIfTI / Slicer / DICOM-SEG / STL / GLB / CSV writers, the HTML viewer, figures |
| `radcontour/api.py`, `cli.py`, `mcp_server.py` | Python API, command line, MCP server |
| `demo/app.py` | Gradio web demo |
| `tests/test_offline.py` | offline tests with a scripted stand-in model |

## Guidelines

- **Geometry, parsing, loader and export changes need an offline test.** `fake_call` in `tests/test_offline.py`
  answers every stage from the pixels it is shown, so the whole pipeline runs without a provider.
- **Prompt or configuration changes need evidence on many volumes.** Replies are stochastic: report numbers on a set
  of labelled cases (`--reference` / `case.json`, see EVALUATION.md), the model used, and the cost, not one scan.
- **New model families:** run `radcontour calibrate --model <name>`; if the model answers on a 0-1000 grid, add it to
  `COORDS` in `radcontour/llm.py` with a test.
- Keep every coordinate stored or passed between stages in slice coordinates; convert to and from the model's image
  only through `ViewGeom`.
- Never commit API keys or patient data. `.env` is git-ignored; examples must be public, de-identified and licensed
  for redistribution.

## Reporting a wrong segmentation

Open an issue with the prompt, modality, model, and the `planes.png` and `keyframes_<target>.png` of the run (only if
the scan may be shared publicly), and `result.json` (it holds the plan and token counts, no images).
