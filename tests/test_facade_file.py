"""Studio project files (.facade) read, solved and exported without a browser."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from dioptrice import cli, facade_file, marks, model  # noqa: E402
import test_studio_bridge as tsb  # noqa: E402

_CACHE: dict = {}


def _extract():
    """One real Studio page run: a perturbed project, the page's own world edges and the truth."""
    if "d" not in _CACHE:
        _CACHE["d"] = tsb._studio_eval("""
          const truth = JSON.parse(JSON.stringify(State.symbols));
          const truthCams = State.cameras.map(c => ({ id: c.id, ext: { ...c.ext }, f: c.intr.f }));
          Object.values(State.symbols).forEach(s => { if (!s.isConst) s.value *= 1.15; });
          let seed = 777; const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296 - 0.5; };
          State.cameras.forEach(c => { ['X','Y','Z'].forEach(k => c.ext[k] += 0.3 * rnd()); ['RX','RY','RZ'].forEach(k => c.ext[k] += 3 * rnd()); });
          out.project = buildFacadeProject();
          out.world = buildBackendPayload().world_edges;
          out.truth = truth; out.truthCams = truthCams;
        """, budget_ms=30000)
    return _CACHE["d"]


def test_python_rebuilds_the_studios_3d_edges_exactly():
    d = _extract()
    if d is None:
        return  # no browser available: skipped
    assert "exception" not in d, d
    mine = facade_file.world_edges(d["project"])
    assert set(mine) == set(d["world"])
    n = 0
    for bid, edges in d["world"].items():
        assert len(mine[bid]) == len(edges), bid
        if edges:
            assert np.allclose(np.array(mine[bid]), np.array(edges), atol=1e-9), f"edges of {bid} differ"
            n += len(edges)
    assert n > 60  # box, wedge, bay, pyramid and ground all took part


def test_cli_solves_a_facade_file_and_writes_the_solved_project():
    d = _extract()
    if d is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        src, dst, rep = Path(tmp) / "in.facade", Path(tmp) / "solved.facade", Path(tmp) / "report.json"
        src.write_text(json.dumps(d["project"]), encoding="utf-8")
        assert cli.main(["facade", "solve", str(src), "-o", str(dst), "--report", str(rep)]) == 0
        solved = facade_file.load_facade(dst)
        report = json.loads(rep.read_text(encoding="utf-8"))
    # the demo now marks only the visible part of each edge (152 links, was 298 with hidden edges)
    assert report["n_links"] > 120 and report["symbols"]["dome_r"]["status"] == "determined"
    for name, s in solved["symbols"].items():
        t = d["truth"][name]["value"]
        if s.get("isConst"):
            assert s["value"] == t, name  # locked symbols never change
        else:
            assert abs(s["value"] - t) < 0.01 * t + 0.005, (name, s["value"], t)
    tc = {c["id"]: c for c in d["truthCams"]}
    for cam in solved["cameras"]:
        e, t = cam["ext"], tc[cam["id"]]["ext"]
        assert np.linalg.norm([e[k] - t[k] for k in "XYZ"]) < 0.03, cam["id"]
        assert abs(cam["intr"]["f"] - tc[cam["id"]]["f"]) < 0.03 * tc[cam["id"]]["f"]
    assert solved["backendSolve"]["symbols"]["main_y"]["status"] == "locked"
    assert [c["id"] for c in solved["cameras"]] == [c["id"] for c in d["project"]["cameras"]]


def test_cli_exports_files_the_library_tools_can_read():
    d = _extract()
    if d is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "in.facade", Path(tmp) / "lib"
        src.write_text(json.dumps(d["project"]), encoding="utf-8")
        assert cli.main(["facade", "export", str(src), str(out)]) == 0
        spec = model.load_model_spec(out / "model.json")
        mfs = list(marks.load_mark_directory(out / "studio-marks", feature_set="studio").values())
        info = json.loads((out / "studio-export.json").read_text(encoding="utf-8"))
    assert len(mfs) == len(d["project"]["cameras"]) and info["locked_symbols"] == ["main_y"]
    assert info["working_scale"] == 100.0
    edge_ids = {model.feature_id("STUDIO", pn, ek) for (pn, ek) in model.model_edges(spec, spec.initial_dims())}
    limb_ids = {model.feature_id("STUDIO", pn, "limb") for (pn, _) in model.model_limbs(spec, spec.initial_dims())}
    seen = {k for m in mfs for k in m.edges}
    assert seen and seen <= edge_ids | limb_ids and any(k in limb_ids for k in seen)


def test_files_of_the_wrong_kind_are_refused_with_a_reason():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "old.facade"
        p.write_text(json.dumps({"format": "FacadeProject-1996", "images": []}), encoding="utf-8")
        try:
            facade_file.load_facade(p)
        except facade_file.FacadeFileError as exc:
            assert "1996" in str(exc)
        else:
            raise AssertionError("expected FacadeFileError")
