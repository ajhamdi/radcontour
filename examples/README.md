# Example volumes

Two public, de-identified volumes, each with its expert ground truth. Both were re-saved from arrays (LPS
orientation, origin 0, no header metadata from the source files).

| folder | modality | prompts | source | license |
|---|---|---|---|---|
| `chest_ct/` | CT, resampled to 1.25 x 1.25 x 2.0 mm (from 0.68 x 0.68 x 0.5 mm) to keep the file small | `lung` (both lungs), `trachea` (airway tree) | AeroPath, case 1 (Støverud et al., arXiv:2311.01138; data on Zenodo, DOI 10.5281/zenodo.10069289) | CC BY 4.0 |
| `sarcoma_mri/` | MRI, T1, native grid (0.89 x 0.89 x 7.0 mm) | `soft tissue lesion` | Soft-tissue-Sarcoma collection of The Cancer Imaging Archive, patient STS_002, T1 series, contour `GTV_Mass` (Vallières et al., *Phys. Med. Biol.* 2015) | CC BY 3.0 |

`case.json` lists the image, the modality (and MR sequence) and the targets with their ground-truth files. Any 3D
image readable by SimpleITK can be used the same way, or directly with `--image ... --modality ... --prompts ...`.

## Stored runs

`<example>/reference/` holds a finished run with Claude Sonnet 5.5 at the default configuration: every model reply
(`records/`), the plan and scores (`result.json`), the masks, measurements and figures. Replay it with no key and no
network (this re-runs rendering, parsing, assembly, snapping, scoring and every export):

```bash
radcontour example sarcoma_mri --offline --open
radcontour example chest_ct --offline --open
```

Run a model on them yourself by dropping `--offline` (add `--model ...` to pick one). Replies are stochastic, so a new
run differs slightly from the stored one.
