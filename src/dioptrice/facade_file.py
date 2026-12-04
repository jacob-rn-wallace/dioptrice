"""Read, solve and export Dioptrice Studio project files (``.facade``) without a browser.

A ``.facade`` file (``format: "FacadeProject-2026"``) holds the Studio's symbols, blocks and
cameras with their marked edges and horizons. This module adds three things around it:

- ``solve_facade``: solve the project with the Python bundle solver (via ``studio_bridge``),
  returning the report with standard deviations.
- ``apply_result``: write the solved symbol values and cameras back into a ``.facade`` copy.
- ``export_library_files``: write ``model.json`` and per-photograph mark files that the
  library's own tools (``dioptrice solve --model ...``) read.

The Studio saves no 3D edge coordinates, so they are rebuilt here from the Studio's own
block templates (``studio_local_geometry``); a test compares them with the page's output.

Honest limits: a file that stores no photograph size is assumed to be 768 x 512 (the Studio's
demo size; newer files store it); the 1996-style ``images`` layout is not read; twirl, free
rotations, camera locks and distortion are as unsupported as in ``studio_bridge``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from dioptrice import marks, model, studio_bridge as sb

FORMAT = "FacadeProject-2026"
DEFAULT_SIZE = (768, 512)


class FacadeFileError(ValueError):
    """Raised when a file is not a readable Studio project."""


def load_facade(path: str | Path) -> dict[str, Any]:
    """Read and validate a ``.facade`` project file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FacadeFileError(f"Cannot read {path}: {exc}") from exc
    if data.get("format") != FORMAT:
        raise FacadeFileError(
            f"{path}: expected format {FORMAT!r}, got {data.get('format')!r} "
            "(older Facade 1996 files are not supported)"
        )
    for key in ("symbols", "blocks", "cameras"):
        if key not in data:
            raise FacadeFileError(f"{path}: missing {key!r}")
    return data


def studio_local_geometry(block_type: str, p: Mapping[str, float]) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
    """Vertices, edge index pairs and bounding-box centre of a Studio block, in its own frame.

    The Studio frame has the base at ``y = 0`` and is centred in x and z (a bay starts at
    ``z = 0``). These tables mirror ``BlockTemplates`` in ``js/03-blocks.js`` including its
    clamping of tiny values.
    """
    if block_type == "ground_plane":
        v = [[-12, 0, -12], [12, 0, -12], [12, 0, 12], [-12, 0, 12]]
        return np.array(v, float), [(0, 1), (1, 2), (2, 3), (3, 0)], np.array([0.0, 0.0, 0.0])
    if block_type in ("box", "wedge", "pyramid"):
        x, y, z = (max(0.02, p[k]) for k in ("x", "y", "z"))
        if block_type == "box":
            v = [[-x, 0, -z], [x, 0, -z], [x, 0, z], [-x, 0, z], [-x, y, -z], [x, y, -z], [x, y, z], [-x, y, z]]
            e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        elif block_type == "wedge":
            v = [[-x, 0, -z], [x, 0, -z], [x, 0, z], [-x, 0, z], [-x, y, 0], [x, y, 0]]
            e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (0, 4), (3, 4), (1, 5), (2, 5)]
        else:
            v = [[-x, 0, -z], [x, 0, -z], [x, 0, z], [-x, 0, z], [0, y, 0]]
            e = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)]
        return np.array(v, float), e, np.array([0.0, y / 2.0, 0.0])
    if block_type == "bay":
        z0, z1 = max(0.01, p["z0"]), max(0.01, p["z1"])
        x0 = max(0.02, p["x0"])
        x1 = max(0.01, min(x0, p["x1"]))
        y, zf = max(0.02, p["y"]), z0 + z1
        plan = [(-x0, 0), (x0, 0), (x0, z0), (x1, zf), (-x1, zf), (-x0, z0)]
        v = [[a, 0, b] for a, b in plan] + [[a, y, b] for a, b in plan]
        e = [(i, (i + 1) % 6) for i in range(6)] + [(6 + i, 6 + (i + 1) % 6) for i in range(6)] + [(i, 6 + i) for i in range(6)]
        return np.array(v, float), e, np.array([0.0, y / 2.0, zf / 2.0])
    if block_type in ("dome", "cylinder", "cone"):
        return np.zeros((0, 3)), [], np.zeros(3)  # curved solids have no pickable edges
    raise FacadeFileError(f"Unknown block type {block_type!r}")


def world_edges(project: Mapping[str, Any]) -> dict[str, list[list[list[float]]]]:
    """Studio world coordinates of every block edge, indexed by the Studio's edge index."""
    symbols, blocks = project["symbols"], project["blocks"]
    spec = sb.build_spec(symbols, blocks, [], 1.0)
    dims = spec.initial_dims()
    frames = model.primitive_frames(spec, dims)
    out: dict[str, list[list[list[float]]]] = {}
    for bid, b in blocks.items():
        pv = {k: float(symbols[s]["value"]) for k, s in b.get("params", {}).items()}
        verts, edges, centre = studio_local_geometry(b["type"], pv)
        R, t = frames[bid]
        # library local frame = Studio local frame shifted to the bounding-box centre
        world = (verts - centre) @ R.T + t if len(verts) else verts
        out[bid] = [[world[i].tolist(), world[j].tolist()] for i, j in edges]
    return out


def to_payload(
    project: Mapping[str, Any], *, seed_cameras: bool | str = "auto",
    distortion: str = "none", distortion_prior: float = 0.1, distortion_min_marks: int = 15,
) -> dict[str, Any]:
    """Build the ``studio_bridge`` payload from a project (sizes default to 768 x 512)."""
    cams = []
    for c in project["cameras"]:
        cams.append({**c, "width": int(c.get("width", DEFAULT_SIZE[0])), "height": int(c.get("height", DEFAULT_SIZE[1]))})
    return {
        "symbols": project["symbols"],
        "blocks": project["blocks"],
        "cameras": cams,
        "world_edges": world_edges(project),
        "seed_cameras": seed_cameras,
        "distortion": distortion,
        "distortion_prior": distortion_prior,
        "distortion_min_marks": distortion_min_marks,
    }


def solve_facade(
    project: Mapping[str, Any], *, seed_cameras: bool | str = "auto",
    distortion: str = "none", distortion_prior: float = 0.1, distortion_min_marks: int = 15,
) -> dict[str, Any]:
    """Solve a project with the Python solver; returns the ``studio_bridge`` report.

    ``distortion`` is ``none`` (default; the cameras' k1/k2 are ignored), ``k1`` or ``k1k2``.
    """
    return sb.solve_studio_project(
        to_payload(
            project, seed_cameras=seed_cameras, distortion=distortion, distortion_prior=distortion_prior,
            distortion_min_marks=distortion_min_marks,
        )
    )


def apply_result(project: Mapping[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``project`` with the solved dimensions and cameras written back.

    Symbols that the data cannot determine keep their value; locked symbols never change.
    The report summary is stored under ``backendSolve``.
    """
    out = copy.deepcopy(dict(project))
    for name, s in report["symbols"].items():
        sym = out["symbols"].get(name)
        if sym and not sym.get("isConst") and s["status"] in ("determined", "weak"):
            sym["value"] = s["value"]
    for bid, a in (report.get("angles") or {}).items():  # twirl angles (degrees)
        tw = out["blocks"].get(bid, {}).get("relation", {}).get("twirl")
        if tw is not None and a["status"] in ("determined", "weak"):
            tw["angle"] = a["value"]
    for cam in out["cameras"]:
        c = report["cameras"].get(cam["id"])
        if c:
            cam["ext"] = dict(c["ext"])
            solved = {k: c["intr"][k] for k in ("f", "u0", "v0", "k1", "k2") if k in c["intr"]}
            cam["intr"] = {**cam["intr"], **solved}
    out["backendSolve"] = {
        "overall_rms_px2000": report["overall_rms_px2000"],
        "horizon_rms_px2000": report.get("horizon_rms_px2000"),
        "symbols": {n: {"sd": s["sd"], "status": s["status"]} for n, s in report["symbols"].items()},
        "angles": {b: {"value": a["value"], "sd": a["sd"], "status": a["status"]} for b, a in (report.get("angles") or {}).items()},
        "warnings": report["warnings"],
        "notes": report["notes"],
    }
    return out


def export_library_files(project: Mapping[str, Any], out_dir: str | Path) -> dict[str, Any]:
    """Write ``model.json``, ``studio-marks/`` and ``studio-export.json`` for the library's tools.

    Lengths are written in working units (the Studio's units times ``working_scale``), which is
    the range the solver expects; ``studio-export.json`` records the factor and the symbol that
    is locked to fix the scale. Returns a summary.
    """
    from dioptrice.ui.server import _spec_to_dict

    prob = sb.prepare_problem(to_payload(project))
    out = Path(out_dir)
    (out / "studio-marks").mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(_spec_to_dict(prob["spec"]), indent=1) + "\n", encoding="utf-8")
    for mf in prob["mfs"]:
        marks.save_mark_file(mf, out / "studio-marks" / f"studio-marks-{mf.photo_id}.json")
    summary = {
        "working_scale": prob["k"],
        "units": "Studio units times working_scale",
        "locked_symbols": [n for n, v in prob["spec"].dims.items() if v is not None],
        "photographs": [mf.photo_id for mf in prob["mfs"]],
        "notes": prob["notes"],
    }
    (out / "studio-export.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary
