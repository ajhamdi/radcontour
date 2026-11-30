"""Command line.

    radcontour segment scan.nii.gz -p liver "left kidney"            # NIfTI / MHA / NRRD (modality guessed for CT)
    radcontour segment ./dicom_folder -p "lung tumor"                # DICOM folder or .zip: modality from the header
    radcontour segment brain.nii.gz --modality MR --sequence FLAIR -p "white matter lesion"
    radcontour segment scans/*.nii.gz -p liver -o results/           # several scans, one folder each
    radcontour segment scan.nii.gz -p liver --model gemini-3.8-flash # any provider, see `radcontour models`
    radcontour segment scan.nii.gz -p liver --base-url http://localhost:8000/v1   # your own GPU server
    radcontour series ./dicom_folder                                 # list the series of a study
    radcontour example chest_ct --offline                            # bundled example, no API key needed
    radcontour calibrate --model <model>                             # how a new model writes coordinates
    radcontour models                                                # providers, keys found, default models
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import webbrowser
from pathlib import Path

from . import __version__, llm, loaders, pipeline
from .api import EXPORTS

EXAMPLES = ("chest_ct", "sarcoma_mri")
REPO = "https://github.com/ajhamdi/radcontour"


def _log(s: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def _model_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("model")
    g.add_argument("--model", "-m", help="vision model (default: the first provider with a key; see `radcontour models`)")
    g.add_argument("--provider", default="auto", choices=("auto", *llm.PROVIDERS))
    g.add_argument("--base-url", help="OpenAI-compatible server, e.g. http://localhost:8000/v1 (vLLM, Ollama, ...)")
    g.add_argument("--coords", default="auto", choices=("auto", "pixel", "grid"),
                   help="how the model writes coordinates (auto: from its name; see `radcontour calibrate`)")
    g.add_argument("--max-tokens", type=int, help="output tokens per call incl. thinking (default 32000; local 16000)")
    g.add_argument("--send-effort", default="auto", choices=("auto", "yes", "no"),
                   help="send the reasoning effort to OpenAI-compatible servers (auto: OpenAI and OpenRouter only)")


def _seg_args(ap: argparse.ArgumentParser, inputs: bool = True) -> None:
    if inputs:
        ap.add_argument("inputs", nargs="*", help="scan file(s), DICOM folder(s) or .zip(s) of DICOM files")
        ap.add_argument("--prompts", "-p", nargs="+", help="what to segment, in free text (one or more)")
        ap.add_argument("--case", help="case.json: image, modality, sequence, targets [{prompt, gt}] (scores the result)")
        ap.add_argument("--modality", choices=("CT", "MR", "MRI", "PET", "ct", "mr", "mri", "pet"),
                        help="CT, MR or PET (DICOM: read from the header; files: CT is detected, MR / PET must be given)")
        ap.add_argument("--sequence", help="MR sequence shown to the model, e.g. T1, T2, FLAIR, T1 post-contrast")
        ap.add_argument("--series", help="DICOM: which series to use (number from `radcontour series`, UID, or text)")
        ap.add_argument("--reference", nargs="+", default=[], metavar="PROMPT=MASK",
                        help="score against reference masks, e.g. liver=liver_gt.nii.gz")
    ap.add_argument("--out-dir", "-o", help="output folder (default: radcontour_output/<scan name>)")
    _model_args(ap)
    g = ap.add_argument_group("method")
    g.add_argument("--preset", default="paper", choices=sorted(pipeline.PRESETS),
                   help="paper = the paper's configuration (default); fast = fewer, cheaper calls (~1-3 Dice lower)")
    g.add_argument("--effort", help="effort of the plan / localization calls (default: the model's own)")
    g.add_argument("--contour-effort", help="effort of the contour calls (default xhigh; Claude: low .. max)")
    g.add_argument("--max-images", type=int, help="at most N images per call (for local servers with an image limit)")
    g.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="any Config field, e.g. kf_sub=0 crop_px=768")
    g = ap.add_argument_group("output")
    g.add_argument("--export", default="default",
                   help="comma list of " + ",".join(EXPORTS) + "; or default / all / none (default: all but "
                   "dicom-seg, which is added for DICOM input when highdicom is installed)")
    g.add_argument("--offline", action="store_true", help="replay stored replies only; never call a model")
    g.add_argument("--open", action="store_true", help="open viewer.html in the browser when done")


def _expand(inputs: list) -> list:
    """A folder without DICOM files but with volume files is expanded into those files (batch)."""
    out = []
    for s in inputs:
        p = Path(s).expanduser()
        if p.is_dir() and not loaders._dicom_dirs(p):
            vols = sorted(f for f in p.iterdir() if f.is_file() and loaders.is_volume_file(f))
            out += vols or [p]
        else:
            out.append(p)
    return out


def _scan_name(src) -> str:
    n = Path(src).name
    for suf in sorted(loaders.VOLUME_SUFFIXES + (".zip", ".dcm"), key=len, reverse=True):
        if n.lower().endswith(suf):
            return n[: -len(suf)] or "scan"
    return n or "scan"


def _run_one(src, prompts, args, out: Path, reference: dict, modality=None, sequence=None, name=None) -> dict:
    from .api import segment
    settings = dict(pipeline.parse_setting(s) for s in args.set)
    res = segment(src, prompts, modality=modality or args.modality, sequence=sequence or args.sequence,
                  series=args.series, model=args.model, provider=args.provider, base_url=args.base_url,
                  coords=args.coords, max_tokens=args.max_tokens, send_effort=args.send_effort, effort=args.effort,
                  contour_effort=args.contour_effort, preset=args.preset, max_images=args.max_images,
                  settings=settings, out_dir=out, offline=args.offline, reference=reference, exports=args.export,
                  name=name, log=_log)
    for row in res.measurements:
        if row["found"]:
            _log(f"  {row['target']!r}: {row['volume_ml']} ml, {row['parts']} part(s), longest axial diameter "
                 f"{row['longest_axial_diameter_mm']} mm" + (f", Dice {row['dice']:.3f}" if "dice" in row else ""))
        else:
            _log(f"  {row['target']!r}: not found")
    _log(f"results in {out}/ (open viewer.html in a browser; masks as NIfTI, Slicer and DICOM-SEG files)")
    if args.open and (out / "viewer.html").exists():
        webbrowser.open((out / "viewer.html").resolve().as_uri())
    return res.summary()


def cmd_segment(args) -> int:
    reference = {}
    for r in args.reference:
        if "=" not in r:
            raise SystemExit(f"--reference expects PROMPT=MASK, got {r!r}")
        k, v = r.split("=", 1)
        reference[k.strip()] = v.strip()
    if args.case:
        cj = Path(args.case)
        case = json.loads(cj.read_text())
        prompts = args.prompts or [t["prompt"] for t in case["targets"]]
        reference.update({t["prompt"]: str(cj.parent / t["gt"]) for t in case["targets"] if t.get("gt")})
        out = Path(args.out_dir or f"radcontour_output/{cj.parent.name}")
        _run_one(cj.parent / case["image"], prompts, args, out, reference, case.get("modality"), case.get("sequence"),
                 name=cj.parent.name)
        return 0
    if not args.inputs:
        raise SystemExit("give a scan (file, DICOM folder or .zip), or --case case.json")
    if not args.prompts:
        raise SystemExit('say what to segment with --prompts, e.g. -p liver "left kidney"')
    inputs = _expand(args.inputs)
    failed = []
    for src in inputs:
        scan_name = _scan_name(src)
        out = Path(args.out_dir) / scan_name if (args.out_dir and len(inputs) > 1) else \
            Path(args.out_dir or f"radcontour_output/{scan_name}")
        try:
            _run_one(src, args.prompts, args, out, reference)
        except Exception as e:                       # one bad scan must not stop a batch
            if len(inputs) == 1:
                raise
            failed.append(str(src))
            _log(f"FAILED {src}: {e}")
    if failed:
        _log(f"{len(failed)} of {len(inputs)} scans failed: {failed}; run again to resume (finished calls are reused)")
    return 1 if failed else 0


def cmd_series(args) -> int:
    series = loaders.list_series(args.input)
    if not series:
        print(f"no DICOM series found in {args.input}")
        return 1
    print(loaders.format_series(series))
    return 0


def examples_root() -> Path:
    """The examples of a clone, or a cached download of them from GitHub (pip installs do not ship them)."""
    here = Path(__file__).resolve().parents[1] / "examples"
    if (here / "chest_ct" / "case.json").exists():
        return here
    cache = Path.home() / ".cache" / "radcontour" / "examples"
    if (cache / "chest_ct" / "case.json").exists():
        return cache
    import io
    import zipfile
    import httpx
    _log(f"downloading the examples from {REPO} (about 25 MB) ...")
    r = httpx.get(f"{REPO}/archive/refs/heads/main.zip", follow_redirects=True, timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for m in z.namelist():
            parts = m.split("/", 1)
            if len(parts) == 2 and parts[1].startswith("examples/") and not m.endswith("/"):
                dst = cache.parent / parts[1]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(m))
    return cache


def cmd_example(args) -> int:
    root = examples_root() / args.name
    ref = root / "reference"
    out = Path(args.out_dir or f"radcontour_output/examples/{args.name}")
    if args.offline:
        if not (ref / "records").exists():
            raise SystemExit(f"no stored run in {ref}")
        rec_model = json.loads((ref / "result.json").read_text())["model"]
        if args.model and args.model != rec_model:
            raise SystemExit(f"the stored run used {rec_model}; drop --model or run without --offline")
        args.model = rec_model
        (out / "records").mkdir(parents=True, exist_ok=True)
        if (out / "records").resolve() != (ref / "records").resolve():
            for f in (ref / "records").glob("*.json"):
                shutil.copy2(f, out / "records" / f.name)
        _log(f"replaying the stored replies of {rec_model} (no model call, no key needed)")
    args.case, args.inputs, args.prompts, args.reference = str(root / "case.json"), [], None, []
    args.out_dir = str(out)
    for k in ("modality", "sequence", "series"):
        setattr(args, k, None)
    return cmd_segment(args)


def cmd_calibrate(args) -> int:
    from .calibrate import calibrate
    be = llm.Backend(args.model, provider=args.provider, base_url=args.base_url, max_tokens=args.max_tokens or 8000,
                     send_effort=args.send_effort)
    best = calibrate(be, log=print)
    print(f"\n-> use --coords {best} for {be.model}" + ("" if best == be.coords else
                                                       f" (the default for this name is {be.coords})"))
    return 0


def cmd_models(args) -> int:
    llm.load_dotenv_if_present()
    print("provider     key variable(s)                 key set  default model")
    for p in llm.PROVIDERS:
        keys = " / ".join(llm.KEY_VARS[p])
        has = "yes" if llm.has_credentials(p) else ("n/a" if p == "local" else "no")
        print(f"{p:12s} {keys:31s} {has:8s} {llm.DEFAULT_MODELS[p] or '(the server first model)'}")
    print("\nlocal = any OpenAI-compatible server (vLLM, SGLang, Ollama, LM Studio, llama.cpp): --base-url URL")
    print("Recommended (paper, PENGWIN backbone study): claude-sonnet-5-5 (good value), claude-fable-5-2 (best, ~10x the "
          "cost), claude-haiku-5-5 (cheapest), gemini-4-argon, gpt-6.1-terra.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="radcontour", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"radcontour {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("segment", help="segment text prompts in one or more scans")
    _seg_args(s)
    s.set_defaults(fn=cmd_segment)
    s = sub.add_parser("series", help="list the image series of a DICOM folder or zip")
    s.add_argument("input")
    s.set_defaults(fn=cmd_series)
    s = sub.add_parser("example", help="run a bundled example (with --offline: replay the stored run, no key)")
    s.add_argument("name", choices=EXAMPLES)
    _seg_args(s, inputs=False)
    s.set_defaults(fn=cmd_example)
    s = sub.add_parser("calibrate", help="check whether a model answers in pixels or on a 0-1000 grid")
    _model_args(s)
    s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("models", help="providers, API keys found and default models")
    s.set_defaults(fn=cmd_models)
    args = ap.parse_args(argv)
    if not getattr(args, "fn", None):
        ap.print_help()
        return 0
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        print("\ninterrupted; run the same command again to resume (finished model calls are reused)")
        return 130
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        if "--debug" in sys.argv or __import__("os").environ.get("RADCONTOUR_DEBUG"):
            raise
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
