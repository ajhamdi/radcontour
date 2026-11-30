# Changelog

## 1.0.0 (2026-11-30)

First public release.

- The four-stage pipeline of the paper (plan, coarse-to-fine localization, keyframe contouring, 3D assembly with
  intensity snapping) with the paper's default configuration, plus a `fast` preset.
- Input: DICOM folders and zips (series listing and selection, modality and MR series description from the header),
  NIfTI, MHA, NRRD and any other 3D format SimpleITK reads.
- Output: NIfTI masks, a label image with ITK-SNAP label descriptions, a 3D Slicer segmentation (`.seg.nrrd`),
  DICOM-SEG (with `highdicom`), STL and GLB surfaces, measurements, figures, and a self-contained HTML viewer with
  linked slice views and a 3D view.
- Models: Anthropic, Google Gemini (API key or Vertex AI), OpenAI, OpenRouter, and any local OpenAI-compatible server;
  coordinate calibration for new models.
- Every model call recorded as JSON: exact offline replay and resume.
- Python API (`radcontour.segment`), command line (`radcontour`), Gradio web demo, MCP server, Colab notebook,
  offline test suite, and two example volumes with expert ground truth and a stored run.
