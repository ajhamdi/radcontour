"""MCP server: RadContour as tools for AI assistants (Claude Code, Claude Desktop, Cursor, ...).

    pip install "radcontour[mcp] @ git+https://github.com/ajhamdi/radcontour"
    claude mcp add radcontour -e ANTHROPIC_API_KEY=... -- python -m radcontour.mcp_server
    claude mcp add radcontour-local -- python -m radcontour.mcp_server --base-url http://localhost:8000/v1

Tools: ``list_dicom_series`` (what is in a DICOM folder) and ``segment_scan`` (segment free-text targets in a scan and
write masks, surfaces, the HTML viewer and measurements). The server speaks stdio; the model it calls is chosen as on
the command line (--model, --provider, --base-url, or the first API key set).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import llm, loaders
from .api import segment

SERVER_DEFAULTS: dict = {}


def list_dicom_series(path: str) -> dict:
    """List the image series in a DICOM folder or .zip (modality, number of slices, description).

    Args:
        path: absolute path of a DICOM folder or a .zip of DICOM files.
    """
    series = loaders.list_series(Path(path).expanduser())
    return {"series": [{k: s.get(k) for k in ("index", "modality", "description", "n_files", "usable")} for s in series]}


def segment_scan(path: str, prompts: list[str], modality: str = "", sequence: str = "", series: str = "",
                 out_dir: str = "", model: str = "", preset: str = "paper") -> dict:
    """Segment free-text targets in a 3D CT, MRI or PET scan and save masks, 3D surfaces and a viewer.

    Args:
        path: absolute path of a scan file (NIfTI, MHA, NRRD), a DICOM folder, or a .zip of DICOM files.
        prompts: what to segment, one entry per target, e.g. ["liver", "left kidney"] or ["lung tumor"].
        modality: CT, MR or PET; leave empty for DICOM (read from the header) and CT files (detected).
        sequence: MR sequence (T1, T2, FLAIR, ...); optional.
        series: DICOM series number from list_dicom_series when a study holds several.
        out_dir: output folder (default: <scan folder>/radcontour_<scan name>).
        model: vision model override (default: the server's model).
        preset: "paper" (default) or "fast" (fewer, cheaper calls).

    Returns per target the volume (ml), parts, extent and centroid, plus the paths of the masks (NIfTI), the
    surfaces (STL / GLB), viewer.html and measurements.csv.
    """
    src = Path(path).expanduser()
    name = src.name.split(".")[0]
    out = Path(out_dir).expanduser() if out_dir else src.parent / f"radcontour_{name}"
    res = segment(src, prompts, modality=modality or None, sequence=sequence or None, series=series or None,
                  model=model or SERVER_DEFAULTS.get("model"), provider=SERVER_DEFAULTS.get("provider", "auto"),
                  base_url=SERVER_DEFAULTS.get("base_url"), preset=preset, out_dir=out, log=lambda s: None)
    files = {p.name: str(p) for p in sorted(out.iterdir()) if p.is_file()}
    return {"model": res.model, "modality": res.scan.modality, "out_dir": str(out), "measurements": res.measurements,
            "files": files, "calls": res.calls, "usage": res.usage,
            "note": "Research use only; not for diagnosis. Open viewer.html in a browser to review the masks."}


def build_server():
    try:
        from mcp.server.mcpserver import MCPServer as Server   # mcp >= 2
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server   # mcp 1.x
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("the MCP server needs the mcp package: pip install mcp") from exc
    server = Server("radcontour")
    server.tool()(list_dicom_series)
    server.tool()(segment_scan)
    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RadContour MCP server (stdio)")
    ap.add_argument("--model", default=None, help="default vision model for the tool")
    ap.add_argument("--provider", default="auto", choices=("auto", *llm.PROVIDERS))
    ap.add_argument("--base-url", default=None, help="local OpenAI-compatible server (implies --provider local)")
    args = ap.parse_args(argv)
    SERVER_DEFAULTS.update(model=args.model, provider=args.provider, base_url=args.base_url)
    build_server().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
