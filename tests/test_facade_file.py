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


def test_distortion_options_pass_through_and_k_is_written_back():
    from dioptrice import studio_bridge as sb

    project = {
        "symbols": {}, "blocks": {}, "world_edges": {},
        "cameras": [{"id": "c1", "width": 768, "height": 512, "intr": {"f": 700.0, "u0": 384.0, "v0": 256.0, "k1": 0.0, "k2": 0.0}, "ext": {}}],
    }
    real, facade_file.world_edges = facade_file.world_edges, lambda p: {}  # geometry is not what is tested here
    try:
        pl = facade_file.to_payload(project, distortion="k1", distortion_prior=0.2)
        assert pl["distortion"] == "k1" and pl["distortion_prior"] == 0.2
        assert facade_file.to_payload(project)["distortion"] == "none"
    finally:
        facade_file.world_edges = real
    report = {"symbols": {}, "overall_rms_px2000": 1.0, "warnings": [], "notes": [],
              "cameras": {"c1": {"ext": {}, "intr": {"f": 710.0, "u0": 380.0, "v0": 250.0, "k1": 0.03, "k2": 0.0}}}}
    out = facade_file.apply_result(project, report)
    assert out["cameras"][0]["intr"]["k1"] == 0.03 and out["cameras"][0]["intr"]["f"] == 710.0
    # Studio normalises the radius by 768 px, the library by half the image diagonal
    s = sb.studio_k_scale(768, 512)
    assert abs(s - (0.5 * np.hypot(768, 512) / 768.0) ** 2) < 1e-12 and 0.2 < s < 0.4


def test_twirl_placement_matches_the_studios_own_geometry():
    """Rotated box/wedge/pyramid/round blocks: Python edges, origins and axes equal the page's (1e-9)."""
    d = tsb._studio_eval("""
      const types = ['box', 'wedge', 'pyramid', 'cylinder', 'cone'];
      const onTop = () => makeRel({ tx: { blockBound: 'CTR', parentBound: 'CTR' }, ty: { blockBound: 'MIN', parentBound: 'MAX' }, tz: { blockBound: 'CTR', parentBound: 'CTR' } });
      State.symbols.cyl_r = { name: 'cyl_r', value: 0.3, isConst: false }; State.symbols.cyl_h = { name: 'cyl_h', value: 0.9, isConst: false };
      State.symbols.con_r = { name: 'con_r', value: 0.25, isConst: false }; State.symbols.con_h = { name: 'con_h', value: 0.7, isConst: false };
      State.symbols.con_t = { name: 'con_t', value: 0.1, isConst: false };
      State.blocks.cyl = { id: 'cyl', name: 'cyl', type: 'cylinder', parentId: 'west_wing', visible: true, params: { radius: 'cyl_r', height: 'cyl_h' }, relation: onTop() };
      State.blocks.con = { id: 'con', name: 'con', type: 'cone', parentId: 'tower', visible: true, params: { radius: 'con_r', top_radius: 'con_t', height: 'con_h' }, relation: onTop() };
      const axes = ['Z', 'X', 'Y'], angles = [25, -40, 70, 15, -55];
      let n = 0;
      Object.values(State.blocks).forEach(b => {
        if (b.parentId && types.includes(b.type)) {
          b.relation.twirl = { enabled: true, axis: axes[n % 3], angle: angles[n % 5], isConst: false }; n++;
        }
      });
      // a round solid and a wedge on top of a box, so a twirled parent carries a twirled child
      solveModelHierarchy();
      out.n = n;
      out.project = buildFacadeProject();
      out.world = buildBackendPayload().world_edges;
      out.frames = {};
      Object.entries(SolvedBlocks).forEach(([id, sb]) => {
        const m = sb.worldMat;
        out.frames[id] = { o: Mat4.transformPoint(m, [0, 0, 0]), y: [m[4], m[5], m[6]], x: [m[0], m[1], m[2]] };
      });
    """, budget_ms=30000)
    if d is None:
        return  # no browser available: skipped
    assert "exception" not in d, d
    assert d["n"] >= 3, d["n"]
    project = d["project"]
    mine = facade_file.world_edges(project)
    n_edges = 0
    for bid, edges in d["world"].items():
        if edges:
            assert np.allclose(np.array(mine[bid]), np.array(edges), atol=1e-9), f"edges of {bid} differ"
            n_edges += len(edges)
    assert n_edges > 20
    spec = facade_file.sb.build_spec(project["symbols"], project["blocks"], [], 1.0)
    frames = model.primitive_frames(spec, spec.initial_dims())
    sizes = {bid: model.primitive_size(spec, spec.initial_dims(), bid) for bid in frames}
    checked, kinds = 0, set()
    for bid, f in d["frames"].items():
        if bid not in frames or spec.primitives[bid].rotate is None:
            continue
        R, t = frames[bid]
        origin = t + R @ np.array([0.0, -0.5 * sizes[bid][1], 0.0])  # the Studio origin: base-face centre
        # a round solid is a 32-gon in the Studio and a true circle here: bounds differ by up to 0.5 percent of r
        tol = 1e-9 if spec.primitives[bid].kind in ("box", "wedge", "pyramid") else 0.006 * max(
            model.primitive_params(spec, spec.initial_dims(), bid)["radius"], 1e-9)
        assert np.allclose(origin, f["o"], atol=tol), (bid, origin, f["o"])
        assert np.allclose(R @ [0.0, 1.0, 0.0], f["y"], atol=1e-9) and np.allclose(R @ [1.0, 0.0, 0.0], f["x"], atol=1e-9), bid
        kinds.add(spec.primitives[bid].kind)
        checked += 1
    assert checked >= 5 and {"box", "wedge", "pyramid", "cylinder", "cone"} <= kinds, (checked, kinds)


_TWIRL_SOLVE_JS = """
  State.blocks.west_wing.relation.twirl = { enabled: true, axis: 'Y', angle: 20, isConst: false };
  solveModelHierarchy(); populateDefaultCorrespondences(); populateDefaultHorizons();  // marks from the twirled truth
  out.truthSyms = JSON.parse(JSON.stringify(State.symbols));
  State.blocks.west_wing.relation.twirl.angle = %ANG%;
  State.blocks.west_wing.relation.twirl.isConst = %LOCK%;
  Object.values(State.symbols).forEach(s => { if (!s.isConst) s.value *= 1.15; });
  let seed = 12345; const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296 - 0.5; };
  State.cameras.forEach(c => { ['X','Y','Z'].forEach(k => c.ext[k] += 0.4 * rnd()); ['RX','RY','RZ'].forEach(k => c.ext[k] += 4 * rnd()); });
  out.payload = buildBackendPayload(); out.project = buildFacadeProject();
"""


def test_twirl_angle_is_solved_reported_written_back_and_a_locked_twirl_stays():
    d = tsb._studio_eval(_TWIRL_SOLVE_JS.replace("%ANG%", "5").replace("%LOCK%", "false"), budget_ms=40000)
    if d is None:
        return  # no browser available: skipped
    assert "exception" not in d, d
    rep = tsb.sb.solve_studio_project(d["payload"])
    a = rep["angles"]["west_wing"]
    # started 15 degrees off with every free size 15 percent off and the cameras moved
    assert a["status"] == "determined" and abs(a["value"] - 20.0) < 0.5 and a["sd"] is not None and a["sd"] < 0.5, a
    assert rep["overall_rms_px2000"] < 0.5, rep["overall_rms_px2000"]
    truth = d["truthSyms"]
    bad = [n for n, s in rep["symbols"].items() if s["status"] == "determined" and abs(s["value"] - truth[n]["value"]) > 0.03 * truth[n]["value"]]
    assert not bad, bad
    solved = facade_file.apply_result(d["project"], rep)
    assert abs(solved["blocks"]["west_wing"]["relation"]["twirl"]["angle"] - 20.0) < 0.5
    assert solved["backendSolve"]["angles"]["west_wing"]["status"] == "determined"
    # a locked twirl is not solved and not changed
    d2 = tsb._studio_eval(_TWIRL_SOLVE_JS.replace("%ANG%", "20").replace("%LOCK%", "true"), budget_ms=40000)
    rep2 = tsb.sb.solve_studio_project(d2["payload"])
    a2 = rep2["angles"]["west_wing"]
    assert a2["status"] == "locked" and a2["value"] == 20.0 and a2["sd"] is None, a2
    assert facade_file.apply_result(d2["project"], rep2)["blocks"]["west_wing"]["relation"]["twirl"]["angle"] == 20.0
