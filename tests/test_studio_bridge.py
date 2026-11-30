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
        "Twirl": {**base, "m": block("m", "box", "ground_plane", {"x": "a", "y": "a", "z": "a"}, twirl=True)},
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

    # the dome mesh edges cannot be observed by the backend: radius honestly not determined
    assert rep["symbols"]["dome_r"]["status"] == "not determined"
    assert any("dome" in n for n in rep["notes"])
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


def test_studio_backend_button_calls_the_server_and_renders_the_report():
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        return  # no browser available: skipped
    import dioptrice.ui.server as ui_server

    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "studio"
        shutil.copytree(STUDIO_DIR, site)
        idx = site / "index.html"
        idx.write_text(idx.read_text(encoding="utf-8").replace("</body>", _BUTTON_TEST + "</body>"), encoding="utf-8")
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
    assert res.get("got") and "exception" not in res, res
    assert res["undetermined"] == 1  # only the dome radius (the Studio has no horizon tool yet)
    assert res["maxErrPct"] < 0.5, res  # determined dimensions recovered from the perturbed start
    assert abs(res["domeKept"] - 1.15) < 1e-9  # an undetermined symbol keeps the user's value
    assert res["undo"] == 1 and res["btnText"] == "Solve with uncertainties"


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
