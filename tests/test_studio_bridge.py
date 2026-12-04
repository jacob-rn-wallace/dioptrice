"""Tests for the Studio <-> Python solver bridge.

The end-to-end test takes a project out of the real Studio page (headless Chrome, skipped
when no browser is installed), perturbs the model there, solves it on the Python side and
compares with the Studio's own ground truth.
"""

from __future__ import annotations

import html
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "tests"))
import synthetic  # noqa: E402
from dioptrice import model, studio_bridge as sb  # noqa: E402
from dioptrice.ui import create_workbench_server  # noqa: E402
from dioptrice.ui.server import STUDIO_DIR  # noqa: E402


def test_camera_conversion_round_trips_and_matches_studio_view_matrix():
    rng = np.random.default_rng(3)
    for _ in range(20):
        ext = {
            "X": rng.uniform(-6, 6), "Y": rng.uniform(0.2, 4), "Z": rng.uniform(-6, 6),
            "RX": rng.uniform(-60, 60), "RY": rng.uniform(-179, 179), "RZ": rng.uniform(-30, 30),
        }
        rvec, t = sb.studio_to_camera(ext)
        back = sb.camera_to_studio(rvec, t)
        for k in ext:
            d = abs(back[k] - ext[k])
            assert (d if k in "XYZ" else min(d, 360 - d)) < 1e-6, (k, ext[k], back[k])
    # a world point in front of a Studio camera (z_c < 0) has positive depth in the library camera
    ext = {"X": 0.0, "Y": 1.0, "Z": 5.0, "RX": 0.0, "RY": 0.0, "RZ": 0.0}  # looks down -Z
    rvec, t = sb.studio_to_camera(ext)
    import cv2

    R = cv2.Rodrigues(rvec)[0]
    Xc = R @ np.array([0.0, 1.0, 0.0]) + t  # origin-ish point 5 units ahead
    assert abs(Xc[2] - 5.0) < 1e-9 and abs(Xc[0]) < 1e-9 and abs(Xc[1]) < 1e-9


def test_scaled_sizes_and_unsupported_projects_are_reported():
    spec = model.load_model_spec(
        {"dims": {"x": 1.5, "y": 1.2}, "primitives": {"b": {"type": "box", "size": ["2*x", "y", "2*x"]}}}
    )
    assert np.allclose(model.primitive_size(spec, spec.initial_dims(), "b"), [3.0, 1.2, 3.0])

    def block(bid, typ, parent, params, twirl=False):
        ax = {"constrained": True, "blockBound": "CTR", "parentBound": "CTR", "value": 0}
        return {
            "id": bid, "type": typ, "parentId": parent, "params": params,
            "relation": {"axisAligned": True, "twirl": {"enabled": twirl}, "tx": ax, "ty": ax, "tz": ax},
        }

    symbols = {"a": {"value": 1.0, "isConst": True}}
    base = {"ground_plane": block("ground_plane", "ground_plane", None, {})}
    cases = {
        "Twirl is supported": {**base, "m": block("m", "bay", "ground_plane", {}, twirl=True)},
        "Free rotations": {**base, "m": {**block("m", "box", "ground_plane", {"x": "a", "y": "a", "z": "a"}),
                                         "relation": {**block("m", "box", "ground_plane", {})["relation"], "axisAligned": False}}},
        "type": {**base, "m": block("m", "torus", "ground_plane", {})},
        "unknown symbol": {**base, "m": block("m", "box", "ground_plane", {"x": "a", "y": "a", "z": "nope"})},
    }
    for needle, blocks in cases.items():
        try:
            sb.build_spec(symbols, blocks, [])
        except sb.BridgeError as exc:
            assert needle.lower() in str(exc).lower(), str(exc)
        else:
            raise AssertionError(f"{needle}: expected BridgeError")
    # a single-axis twirl on a box is accepted: an angle symbol and a rotated-bbox placement
    ok = {**base, "m": block("m", "box", "ground_plane", {"x": "a", "y": "a", "z": "a"}, twirl=True)}
    ok["m"]["relation"]["twirl"].update({"axis": "Z", "angle": 20.0, "isConst": False})
    spec2 = sb.build_spec(symbols, ok, [])
    assert spec2.free_angles() == ["m_twirl"] and spec2.primitives["m"].rotate.axis == "z"
    assert spec2.primitives["m"].place.rotated_bbox and spec2.angles["m_twirl"].guess == 20.0


def test_endpoint_rejects_bad_payloads_with_a_reason():
    with tempfile.TemporaryDirectory() as tmp:
        srv, _ = create_workbench_server(project_root=tmp, port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            req = Request(
                f"http://127.0.0.1:{srv.server_address[1]}/api/studio/solve",
                data=json.dumps({"symbols": {}}).encode(), headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                urlopen(req)
            except HTTPError as err:
                body = json.loads(err.read())
                assert err.code == 400 and "blocks" in body["error"]
            else:
                raise AssertionError("expected HTTP 400")
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


_EXTRACT = """
<pre id="hzout">PENDING</pre>
<script>
(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  try {
    while (!(typeof State !== 'undefined' && State.cameras.length && typeof buildBackendPayload === 'function')) await sleep(50);
    await sleep(300);
    const truthSyms = JSON.parse(JSON.stringify(State.symbols));
    const truthCams = JSON.parse(JSON.stringify(State.cameras.map(c => ({ id: c.id, ext: c.ext, f: c.intr.f }))));
    Object.values(State.symbols).forEach(s => { if (!s.isConst) s.value *= 1.15; });  // perturb the model
    let seed = 12345;  // deterministic perturbation of the camera poses: +-0.2 units, +-2 degrees
    const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296 - 0.5; };
    State.cameras.forEach(c => { ['X', 'Y', 'Z'].forEach(k => c.ext[k] += 0.4 * rnd()); ['RX', 'RY', 'RZ'].forEach(k => c.ext[k] += 4 * rnd()); });
    const payload = buildBackendPayload();
    document.getElementById('hzout').textContent = 'JSON' + JSON.stringify({ truthSyms, truthCams, payload });
  } catch (e) { document.getElementById('hzout').textContent = 'ERR ' + e; }
})();
</script>
"""


def _studio_payload():
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "studio"
        shutil.copytree(STUDIO_DIR, site)
        idx = site / "index.html"
        idx.write_text(idx.read_text(encoding="utf-8").replace("</body>", _EXTRACT + "</body>"), encoding="utf-8")
        out = subprocess.run(
            [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp}/prof",
             "--virtual-time-budget=20000", "--dump-dom", idx.as_uri()],
            capture_output=True, text=True, timeout=120,
        ).stdout
    marker = '<pre id="hzout">JSON'
    start = out.index(marker) + len(marker)
    return json.loads(html.unescape(out[start : out.index("</pre>", start)]))


def test_studio_project_round_trips_through_the_backend_solver():
    data = _studio_payload()
    if data is None:
        return  # no browser available: skipped
    truth, truth_cams = data["truthSyms"], {c["id"]: c for c in data["truthCams"]}
    assert data["payload"]["distortion"] == "none"  # the Solver tab's lens-distortion control defaults to off
    rep = sb.solve_studio_project(data["payload"])

    assert rep["overall_rms_px2000"] < 0.5  # the marks are exact, so the fit must be nearly perfect
    bad = []
    for name, s in rep["symbols"].items():
        if s["status"] in ("locked", "unused", "not determined"):
            continue
        t = truth[name]["value"]
        if abs(s["value"] - t) > 0.01 * t + 0.005:
            bad.append((name, s["value"], t))
    assert not bad, f"dimensions off truth by more than 1 percent: {bad}"

    # the dome is observed through its horizon points (the demo marks them in every view that shows it)
    # marks are the visible parts only: about 150 links and 5 horizons (hidden edges and clicks are no longer included)
    assert rep["n_horizons"] >= 4 and rep["symbols"]["dome_r"]["status"] == "determined"
    assert abs(rep["symbols"]["dome_r"]["value"] - truth["dome_r"]["value"]) < 0.02 * truth["dome_r"]["value"]
    assert rep["symbols"]["main_y"]["status"] == "locked"

    for cid, c in rep["cameras"].items():
        tc = truth_cams[cid]
        d_pos = math.dist([c["ext"][k] for k in "XYZ"], [tc["ext"][k] for k in "XYZ"])
        assert d_pos < 0.03, f"{cid}: camera position off by {d_pos:.3f}"
        R1 = sb.studio_rotation(c["ext"]["RX"], c["ext"]["RY"], c["ext"]["RZ"])
        R2 = sb.studio_rotation(tc["ext"]["RX"], tc["ext"]["RY"], tc["ext"]["RZ"])
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R1.T @ R2) - 1.0) / 2.0))))
        # Exact marks, but the solver stops at about 0.1 px rms (it does not iterate to zero), which
        # leaves up to 0.34 degrees on the worst camera; 0.5 degrees is the stated tolerance.
        assert ang < 0.5, f"{cid}: camera rotation off by {ang:.2f} deg"
        assert abs(c["intr"]["f"] - tc["f"]) < 0.03 * tc["f"], f"{cid}: f {c['intr']['f']:.0f} vs {tc['f']:.0f}"
    assert len(rep["cameras"]) == len(truth_cams)


_BUTTON_TEST = """<pre id="hzout">PENDING</pre><script>
(async () => { const sleep = ms => new Promise(r => setTimeout(r, ms)); const out = {};
 try {
  while (!(typeof State !== 'undefined' && State.cameras.length && typeof solveOnBackend === 'function')) await sleep(50);
  await sleep(300);
  const truth = JSON.parse(JSON.stringify(State.symbols));
  Object.values(State.symbols).forEach(s => { if (!s.isConst) s.value *= 1.15; });
  document.querySelector('[data-tab="solver"]').click();
  document.getElementById('btn-solve-backend').click();
  for (let i = 0; i < 600 && !State.backendReport; i++) await sleep(100);
  const rep = State.backendReport; out.got = !!rep;
  if (rep) {
    out.undetermined = document.querySelectorAll('.be-chip.be-not-determined').length;
    out.maxErrPct = Math.max(...Object.keys(truth).filter(n => !truth[n].isConst && rep.symbols[n].status === 'determined')
      .map(n => Math.abs(State.symbols[n].value - truth[n].value) / truth[n].value * 100));
    out.domeKept = State.symbols.dome_r.value / truth.dome_r.value;
    out.undo = State.undoStack.length;
    out.btnText = document.getElementById('btn-solve-backend').textContent;
  }
 } catch (e) { out.exception = String(e); }
 document.getElementById('hzout').textContent = 'JSON' + JSON.stringify(out);
})();</script>"""


def _run_button_page(script):
    """Serve the Studio with ``script`` injected, run it in headless Chrome and return its JSON (None: no browser)."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        return None  # no browser available: skipped
    import dioptrice.ui.server as ui_server

    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "studio"
        shutil.copytree(STUDIO_DIR, site)
        idx = site / "index.html"
        idx.write_text(idx.read_text(encoding="utf-8").replace("</body>", script + "</body>"), encoding="utf-8")
        original = ui_server.STUDIO_DIR
        ui_server.STUDIO_DIR = site  # serve the instrumented copy
        srv, _ = create_workbench_server(project_root=tmp, port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            out = subprocess.run(
                [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp}/prof",
                 "--virtual-time-budget=90000", "--dump-dom", f"http://127.0.0.1:{srv.server_address[1]}/studio/"],
                capture_output=True, text=True, timeout=170,
            ).stdout
        finally:
            ui_server.STUDIO_DIR = original
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)
    marker = '<pre id="hzout">JSON'
    start = out.index(marker) + len(marker)
    res = json.loads(html.unescape(out[start : out.index("</pre>", start)]))
    return res


def test_studio_backend_button_calls_the_server_and_renders_the_report():
    res = _run_button_page(_BUTTON_TEST)
    if res is None:
        return  # no browser available: skipped
    assert res.get("got") and "exception" not in res, res
    assert res["undetermined"] == 0  # the dome is determined through its horizon marks
    assert res["maxErrPct"] < 0.5, res  # determined dimensions recovered from the perturbed start
    assert abs(res["domeKept"] - 1.0) < 0.02  # the dome radius is recovered (it started 15 percent off)
    assert res["undo"] == 1 and res["btnText"] == "Solve with uncertainties"


_DIST_TEST = _BUTTON_TEST.replace(
    "document.getElementById('btn-solve-backend').click();",
    "document.getElementById('be-distortion').value = 'k1'; document.getElementById('be-dist-min').value = '4';"
    " window.__payload = buildBackendPayload(); document.getElementById('btn-solve-backend').click();",
).replace(
    "out.undo = State.undoStack.length;",
    "out.undo = State.undoStack.length; out.payloadDist = window.__payload.distortion; out.payloadMin = window.__payload.distortion_min_marks;"
    " out.k1s = State.cameras.map(c => c.intr.k1); out.tableHasK1 = document.getElementById('backend-report').textContent.includes('k1 ');",
)


def test_studio_distortion_selector_sends_the_mode_and_applies_k1():
    res = _run_button_page(_DIST_TEST)
    if res is None:
        return  # no browser available: skipped
    assert res.get("got") and "exception" not in res, res
    assert res["payloadDist"] == "k1" and res["payloadMin"] == 4, res
    assert all(isinstance(k, (int, float)) for k in res["k1s"]), res  # solved k1 written to every posed camera
    assert res["tableHasK1"], "the camera table shows k1"


_TWIRL_UI_TEST = _BUTTON_TEST.replace(
    "const truth = JSON.parse(JSON.stringify(State.symbols));",
    "const truth = JSON.parse(JSON.stringify(State.symbols));"
    " State.blocks.west_wing.relation.twirl = { enabled: true, axis: 'Y', angle: 20, isConst: false };"
    " solveModelHierarchy(); populateDefaultCorrespondences(); populateDefaultHorizons();"
    " State.blocks.west_wing.relation.twirl.angle = 5;",
).replace(
    "out.undo = State.undoStack.length;",
    "out.undo = State.undoStack.length; out.twirl = State.blocks.west_wing.relation.twirl.angle;"
    " out.angRow = document.getElementById('backend-report').textContent.includes('west_wing twirl Y');"
    " out.angStatus = rep.angles && rep.angles.west_wing && rep.angles.west_wing.status;",
)


def test_studio_applies_and_shows_the_solved_twirl_angle():
    res = _run_button_page(_TWIRL_UI_TEST)
    if res is None:
        return  # no browser available: skipped
    assert res.get("got") and "exception" not in res, res
    assert abs(res["twirl"] - 20.0) < 0.5 and res["angStatus"] == "determined", res  # written to the block
    assert res["angRow"], "the report lists the twirl angle"


def test_backend_solves_from_scratch_without_the_studio_camera_poses():
    """Regression: yaw-only starting rotations used to trap the initial estimate in local minima."""
    data = _studio_payload()
    if data is None:
        return  # no browser available: skipped
    payload = dict(data["payload"], seed_cameras=False)  # ignore the Studio's (perturbed) poses
    rep = sb.solve_studio_project(payload)
    assert rep["overall_rms_px2000"] < 0.5
    truth = data["truthSyms"]
    for name, s in rep["symbols"].items():
        if s["status"] in ("determined", "weak"):
            assert abs(s["value"] - truth[name]["value"]) < 0.01 * truth[name]["value"] + 0.005, name
    tc = {c["id"]: c for c in data["truthCams"]}
    assert all(abs(c["intr"]["f"] - tc[cid]["f"]) < 0.03 * tc[cid]["f"] for cid, c in rep["cameras"].items())
    assert any("from scratch" in n for n in rep["notes"])


def _studio_silo_payload(noise_px: float = 0.5, seed: int = 5):
    """A Studio-format project built here, independently of the library's own projection code.

    Base box (half extents x, z; height y locked), a cylinder tank on it and a cone roof on that.
    The box is observed through its edges; the cylinder and cone only through outline points.
    """
    from scipy.spatial import ConvexHull

    truth = {"base_x": 1.3, "base_y": 0.9, "base_z": 1.0, "tank_r": 0.55, "tank_h": 1.4, "roof_top": 0.0, "roof_h": 0.75}
    guess = {k: (v if k in ("base_y", "roof_top") else 1.2 * v) for k, v in truth.items()}
    symbols = {k: {"name": k, "value": guess[k], "isConst": k in ("base_y", "roof_top")} for k in truth}
    ax = {"constrained": True, "blockBound": "CTR", "parentBound": "CTR", "value": 0}
    on_top = {**ax, "blockBound": "MIN", "parentBound": "MAX"}

    def rel():
        return {"axisAligned": True, "twirl": {"enabled": False}, "tx": ax, "ty": on_top, "tz": ax}

    def blk(i, t, parent, params):
        return {"id": i, "type": t, "parentId": parent, "params": params, "relation": rel()}

    blocks = {
        "ground_plane": {**blk("ground_plane", "ground_plane", None, {}), "relation": rel()},
        "base": blk("base", "box", "ground_plane", {"x": "base_x", "y": "base_y", "z": "base_z"}),
        "tank": blk("tank", "cylinder", "base", {"radius": "tank_r", "height": "tank_h"}),
        "roof": blk("roof", "cone", "tank", {"radius": "tank_r", "top_radius": "roof_top", "height": "roof_h"}),
    }
    # world geometry at the TRUTH values (the marks come from the truth); the payload's symbols are 20% off
    def box_edges(x, y, z):
        c = [(sx * x, sy * y, sz * z) for sy in (0, 1) for sz in (-1, 1) for sx in (-1, 1)]
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        return [[list(c[i]), list(c[j])] for i, j in pairs]

    def world_edges(v):
        return {"ground_plane": [], "base": box_edges(v["base_x"], v["base_y"], v["base_z"]), "tank": [], "roof": []}

    def ring(cy, r, n=96):
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.column_stack([r * np.cos(th), np.full(n, cy), r * np.sin(th)])

    def project(ext, f, w, h, P):
        Rcw = sb.studio_rotation(ext["RX"], ext["RY"], ext["RZ"])
        Pc = (np.asarray(P) - [ext["X"], ext["Y"], ext["Z"]]) @ Rcw  # camera-to-world transpose
        return np.column_stack([w / 2 + f * Pc[:, 0] / -Pc[:, 2], h / 2 - f * Pc[:, 1] / -Pc[:, 2]]), -Pc[:, 2]

    rng = np.random.default_rng(seed)
    t = truth
    # occluders: the true solids' faces (in Studio units, y up), used only to decide what is visible
    truth_spec = sb.build_spec({k: dict(v, value=truth[k], isConst=True) for k, v in symbols.items()}, blocks, [], 1.0)
    tris = synthetic.scene_triangles(truth_spec, truth_spec.initial_dims())
    tris_excl = {b: synthetic.scene_triangles(truth_spec, truth_spec.initial_dims(), exclude=(b,)) for b in ("tank", "roof")}
    y_tank0, y_roof0 = t["base_y"], t["base_y"] + t["tank_h"]
    solids = {
        "tank": np.vstack([ring(y_tank0, t["tank_r"]), ring(y_roof0, t["tank_r"])]),
        "roof": np.vstack([ring(y_roof0, t["tank_r"]), [[0.0, y_roof0 + t["roof_h"], 0.0]]]),
    }
    cams = []
    for i, (az, el, dist) in enumerate([(30, 12, 6.0), (95, 18, 6.5), (160, 10, 6.0), (215, 25, 7.0), (275, 14, 6.5), (330, 20, 6.0)]):
        a, e = np.radians(az), np.radians(el)
        target = np.array([0.0, 1.5, 0.0])
        eye = target + dist * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        z = (eye - target) / np.linalg.norm(eye - target)
        ext = {"X": eye[0], "Y": eye[1], "Z": eye[2], "RX": float(np.degrees(-np.arcsin(z[1]))),
               "RY": float(np.degrees(np.arctan2(z[0], z[2]))), "RZ": 0.0}
        f, w, h = 800.0, 768, 512
        feats, limbs = [], []
        cam_syn = synthetic.SyntheticCamera(
            name="c", width=w, height=h, f_px=f, pp_offset=(0.0, 0.0),
            rvec=sb.studio_to_camera(ext)[0], t=sb.studio_to_camera(ext)[1],
        )
        for j, (p0, p1) in enumerate(world_edges(truth)["base"]):
            run = synthetic.visible_run(cam_syn, np.array(p0, float), np.array([*p1], float), tris, margin_px=8.0)  # visible part only
            if run is not None and np.linalg.norm(run[1] - run[0]) > 30:
                n = rng.normal(0, noise_px, (2, 2))
                feats.append({"id": 1000 * i + j, "x1": run[0][0] + n[0, 0], "y1": run[0][1] + n[0, 1], "x2": run[1][0] + n[1, 0],
                              "y2": run[1][1] + n[1, 1], "corr": {"blockId": "base", "edgeIndex": j}})
        for bid, P in solids.items():
            uv, dz = project(ext, f, w, h, P)
            hv = uv[ConvexHull(uv).vertices]
            pick, zp = synthetic.outline_clicks(hv, 10, dz[ConvexHull(uv).vertices])
            pick = pick[synthetic.visible_clicks(cam_syn, pick, tris_excl[bid], zp)]  # not hidden behind another solid
            if len(pick) < 5:
                continue
            pick = pick + rng.normal(0, noise_px, pick.shape)
            if np.all(dz > 0.2) and np.all((pick[:, 0] > 0) & (pick[:, 0] < w) & (pick[:, 1] > 0) & (pick[:, 1] < h)):
                limbs.append({"blockId": bid, "points": [{"x": float(a), "y": float(b)} for a, b in pick]})
        cams.append({"id": f"S{i}.png", "width": w, "height": h, "ext": ext, "intr": {"f": f, "u0": w / 2, "v0": h / 2},
                     "locks": {}, "features": feats, "limbs": limbs})
    return truth, {"symbols": symbols, "blocks": blocks, "cameras": cams, "world_edges": world_edges(guess)}


def test_bridge_recovers_cylinder_and_cone_from_outline_points():
    truth, payload = _studio_silo_payload()
    assert sum(len(c["limbs"]) for c in payload["cameras"]) >= 8
    # the marks come from the truth, but the payload's geometry is 20 percent off: fix the matching
    # by building the Studio edges from the payload's own (guess) symbols, as the page would
    rep = sb.solve_studio_project(dict(payload, seed_cameras=False))
    assert rep["n_horizons"] >= 6 and rep["horizon_rms_px2000"] < 3.0
    for name in ("base_x", "base_z", "tank_r", "tank_h", "roof_h"):
        s = rep["symbols"][name]
        err = abs(s["value"] - truth[name])
        flagged = s["status"] not in ("determined",)
        assert flagged or (err < 0.05 * truth[name] + 0.02 and err < 4 * s["sd"]), (name, s, truth[name])
    for name in ("tank_r", "tank_h", "roof_h"):  # the outline-only solids should be determined, not just flagged
        assert rep["symbols"][name]["status"] == "determined", (name, rep["symbols"][name])
    assert rep["symbols"]["base_y"]["status"] == "locked"


def _studio_eval(js_body: str, budget_ms: int = 25000):
    """Run ``js_body`` (an async function body that fills ``out``) inside the real Studio page."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        return None
    script = (
        '<pre id="hzout">PENDING</pre><script>(async () => { const sleep = ms => new Promise(r => setTimeout(r, ms)); const out = {};'
        " try { while (!(typeof State !== 'undefined' && State.cameras.length && typeof horizonClick === 'function')) await sleep(50);"
        " await sleep(300);\n" + js_body + "\n } catch (e) { out.exception = String(e && e.stack || e); }"
        " document.getElementById('hzout').textContent = 'JSON' + JSON.stringify(out); })();</script>"
    )
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "studio"
        shutil.copytree(STUDIO_DIR, site)
        idx = site / "index.html"
        idx.write_text(idx.read_text(encoding="utf-8").replace("</body>", script + "</body>"), encoding="utf-8")
        dom = subprocess.run(
            [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp}/prof",
             f"--virtual-time-budget={budget_ms}", "--dump-dom", idx.as_uri()],
            capture_output=True, text=True, timeout=120,
        ).stdout
    marker = '<pre id="hzout">JSON'
    start = dom.index(marker) + len(marker)
    return json.loads(html.unescape(dom[start : dom.index("</pre>", start)]))


def test_horizon_tool_marks_replaces_cancels_and_undoes():
    out = _studio_eval("""
      const cam = State.cameras[0];
      State.selectedCameraId = cam.id; State.selectedBlockId = 'dome';
      out.initial = cam.limbs.filter(l => l.blockId === 'dome').length;
      setActiveTool('horizon');
      const pts = syntheticHorizon(cam, 'dome', 7);
      pts.forEach(p => horizonClick(cam, { ix: p.x, iy: p.y }));
      out.pending = State.pendingHorizon.points.length;
      cancelHorizon(true); out.afterBackspace = State.pendingHorizon.points.length;
      horizonClick(cam, { ix: pts[6].x, iy: pts[6].y }); finishHorizon();
      const mine = cam.limbs.filter(l => l.blockId === 'dome');
      out.afterFinish = mine.length; out.points = mine[0].points.length; out.err = limbError(cam, mine[0]).max;
      State.selectedBlockId = 'main'; horizonClick(cam, { ix: 5, iy: 5 }); out.refusedOnBox = State.pendingHorizon === null;
      State.selectedBlockId = 'dome'; horizonClick(cam, { ix: 5, iy: 5 }); horizonClick(cam, { ix: 9, iy: 9 }); finishHorizon();
      out.tooFewKept = !!State.pendingHorizon; cancelHorizon(false);
      performUndo(); out.afterUndo = cam.limbs.filter(l => l.blockId === 'dome').length;
      out.edgesOnDome = SolvedBlocks.dome.localGeom.edges.length;
    """)
    if out is None:
        return  # no browser available: skipped
    assert "exception" not in out, out
    assert out["initial"] == 1  # the demo project already carries horizon marks
    assert out["pending"] == 7 and out["afterBackspace"] == 6
    assert out["afterFinish"] == 1 and out["points"] == 7  # replaced, not duplicated
    assert out["err"] < 1e-6  # clicks lie on the predicted horizon
    assert out["refusedOnBox"] and out["tooFewKept"]
    assert out["afterUndo"] == 1 and out["edgesOnDome"] == 0  # a dome has no pickable edges


def test_cylinder_and_cone_added_in_the_studio_are_solved_from_their_outlines():
    out = _studio_eval("""
      const truth = {};
      State.selectedBlockId = 'roof';
      addChildBlock('cylinder'); const cyl = State.selectedBlockId;
      State.symbols[cyl + '_radius'].value = 0.2; State.symbols[cyl + '_height'].value = 0.5;
      addChildBlock('cone'); const cone = State.selectedBlockId;
      State.symbols[cone + '_radius'].value = 0.2; State.symbols[cone + '_height'].value = 0.4;
      out.coneTopLocked = State.symbols[cone + '_top_radius'].isConst && State.symbols[cone + '_top_radius'].value === 0;
      solveModelHierarchy();
      State.cameras.forEach(c => { c.limbs = []; });
      populateDefaultHorizons();
      out.horizons = State.cameras.map(c => c.limbs.map(l => l.blockId));
      out.outlines = [cyl, cone].map(id => predictedOutline(State.cameras[0], id).length);
      Object.keys(State.symbols).forEach(n => { truth[n] = State.symbols[n].value; });
      Object.values(State.symbols).forEach(s => { if (!s.isConst) s.value *= 1.15; });
      out.names = { cyl, cone }; out.truth = truth;
      out.payload = buildBackendPayload();
    """, budget_ms=40000)
    if out is None:
        return  # no browser available: skipped
    assert "exception" not in out, out
    assert out["coneTopLocked"] and all(n == 1 for n in out["outlines"])
    cyl, cone = out["names"]["cyl"], out["names"]["cone"]
    assert sum(cyl in h and cone in h for h in out["horizons"]) >= 3, out["horizons"]
    rep = sb.solve_studio_project(dict(out["payload"], seed_cameras=False))
    assert rep["n_horizons"] >= 9
    truth = out["truth"]
    for name in (f"{cyl}_radius", f"{cyl}_height", f"{cone}_height", "dome_r", "main_x", "tower_y"):
        s = rep["symbols"][name]
        assert s["status"] in ("determined", "weak"), (name, s)
        assert abs(s["value"] - truth[name]) < 0.03 * truth[name] + 0.005, (name, s["value"], truth[name])


def test_backend_reports_and_survives_wrongly_linked_studio_edges():
    """Three Studio edge links re-assigned to another edge of the same box (a mark-identity mistake)."""
    truth, payload = _studio_silo_payload()
    rng = np.random.default_rng(4)
    cams = payload["cameras"]
    wrong = set()
    for ci in rng.permutation(len(cams))[:3]:
        f = cams[ci]["features"][int(rng.integers(len(cams[ci]["features"])))]
        used = {g["corr"]["edgeIndex"] for g in cams[ci]["features"]}
        f["corr"] = {"blockId": "base", "edgeIndex": int(rng.choice([j for j in range(12) if j not in used]))}
        wrong.add((cams[ci]["id"], f["id"]))
    names = ("base_x", "base_z", "tank_r", "tank_h", "roof_h")
    err = lambda rep: max(abs(rep["symbols"][n]["value"] - truth[n]) for n in names)  # noqa: E731
    # default start (both, keep the better): the Studio's own camera poses carry the solve. Forcing a start
    # from scratch is NOT robust to wrong links: its initial rotation estimate uses every mark.
    plain = sb.solve_studio_project(dict(payload, audit_links=False))
    audited = sb.solve_studio_project(payload)
    flagged = {(l["camera"], l["feature_id"]) for l in audited["audit"]["excluded"] + audited["audit"]["suspect"]}
    assert plain["audit"]["enabled"] is False
    assert plain["overall_rms_px2000"] > 20.0  # the unaudited fit visibly does not fit (73 px when measured)
    assert wrong <= flagged, (flagged, wrong)  # every wrong link is named to the user (measured: exactly these 3)
    assert audited["overall_rms_px2000"] < 5.0 and err(audited) < 0.05, (audited["overall_rms_px2000"], err(audited))
    assert any("suspect link" in n for n in audited["notes"])
    row = audited["audit"]["excluded"][0]
    assert row["block"] == "base" and row["rms_px2000"] > 8.0 and {"camera", "feature_id", "edge_index"} <= set(row)


def test_backend_from_scratch_start_survives_wrongly_linked_studio_edges():
    """Same three wrong links, but with the start forced from scratch (the Studio's poses ignored).

    Before the initial estimate was made robust this fitted at 91 px with no recovery.
    """
    truth, payload = _studio_silo_payload()
    rng = np.random.default_rng(4)
    cams = payload["cameras"]
    wrong = set()
    for ci in rng.permutation(len(cams))[:3]:
        f = cams[ci]["features"][int(rng.integers(len(cams[ci]["features"])))]
        used = {g["corr"]["edgeIndex"] for g in cams[ci]["features"]}
        f["corr"] = {"blockId": "base", "edgeIndex": int(rng.choice([j for j in range(12) if j not in used]))}
        wrong.add((cams[ci]["id"], f["id"]))
    rep = sb.solve_studio_project(dict(payload, seed_cameras=False))
    flagged = {(l["camera"], l["feature_id"]) for l in rep["audit"]["excluded"] + rep["audit"]["suspect"]}
    assert wrong <= flagged, (flagged, wrong)
    assert rep["overall_rms_px2000"] < 5.0
    for name in ("base_x", "base_z", "tank_r", "tank_h", "roof_h"):
        assert abs(rep["symbols"][name]["value"] - truth[name]) < 0.05, name
