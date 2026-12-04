"""End-to-end tests for the Facade-inspired Dioptrice Workbench HTTP server."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import synthetic
from dioptrice import cli, marks, model, refobj
from dioptrice.ui import create_workbench_server


def _get_json(url: str) -> dict:
    return json.loads(urlopen(url).read().decode("utf-8"))


def _post_json(url: str, payload: dict) -> dict:
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return json.loads(urlopen(req).read().decode("utf-8"))


def test_workbench_project_marks_solve_and_reproject():
    spec_dict = {
        "name": "benchbox",
        "dims": {"w": None, "d": None, "h": None, "cw": None, "ch": None},
        "guess": {"w": 180.0, "d": 130.0, "h": 95.0, "cw": 60.0, "ch": 80.0},
        "primitives": {
            "base": {"type": "box", "size": ["w", "d", "h"]},
            "col": {
                "type": "cylinder",
                "size": ["cw", "ch"],
                "attach": {"to": "base", "parent_face": "f+z", "self_face": "f-z"},
            },
        },
        "instances": ["OBJ"],
        "features": [
            ["base", "c---"],
            ["base", "c+--"],
            ["base", "c-+-"],
            ["base", "c++-"],
            ["base", "c--+"],
            ["base", "c+-+"],
            ["base", "c-++"],
            ["base", "c+++"],
            ["col", "r+x+z"],
            ["col", "r-x+z"],
            ["col", "r+y+z"],
            ["col", "f+z"],
        ],
    }
    spec = model.load_model_spec(spec_dict)
    truth_dims = {"w": 210.0, "d": 150.0, "h": 110.0, "cw": 72.0, "ch": 90.0}
    pose_true = (cv2.Rodrigues(np.array([0.08, -0.1, 0.15]))[0], np.array([10.0, -15.0, 220.0]))

    plate = synthetic.make_planar_reference_plate(nx=4, ny=3, pitch_x=140.0, pitch_y=120.0)
    ref = refobj.ReferenceObject(
        name="plate",
        features={
            k: refobj.ReferenceFeature(id=k, xyz=np.asarray(v, dtype=float))
            for k, v in plate.items()
        },
    )
    pt_3d = {
        model.feature_id("OBJ", pn, ft): xyz
        for (pn, ft), xyz in model.model_points(spec, truth_dims, pose=pose_true).items()
    }
    ed_3d = {
        model.feature_id("OBJ", pn, ek): seg
        for (pn, ek), seg in model.model_edges(spec, truth_dims, pose=pose_true).items()
    }
    all_pts = {**plate, **pt_3d}
    target_cloud = np.vstack(
        [np.array(list(all_pts.values())), np.array([seg[0] for seg in ed_3d.values()])]
    )
    cams = synthetic.make_random_cameras(
        target_cloud, n_cameras=7, seed=105, focal_range=(1100.0, 3200.0), pp_frac=0.02
    )
    obs = synthetic.observe_scene(cams, all_pts, ed_3d, noise_px=0.6, seed=106)

    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        proj = d / "proj"
        other_cwd = d / "elsewhere"
        proj.mkdir()
        other_cwd.mkdir()

        model_path = proj / "model.json"
        ref_path = proj / "ref.json"
        solve_out = proj / "solve.json"
        photos_dir = proj / "photos"
        thumbs_dir = photos_dir / "thumbs"
        photos_dir.mkdir()
        thumbs_dir.mkdir()

        model_path.write_text(json.dumps(spec_dict, indent=1), encoding="utf-8")
        refobj.save_reference_object(ref, ref_path)

        marks_dir = proj / "benchbox-marks"
        dummy_img = np.full((60, 80, 3), 90, dtype=np.uint8)
        for idx, c in enumerate(cams):
            mf = marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="benchbox")
            marks.save_mark_file(mf, marks_dir / f"benchbox-marks-{c.name}.json")
            cv2.imwrite(str(photos_dir / f"{c.name}.png"), dummy_img)
            if idx == 0:
                cv2.imwrite(str(thumbs_dir / f"{c.name}.png"), dummy_img)

        old_cwd = os.getcwd()
        os.chdir(other_cwd)
        try:
            srv, cfg = create_workbench_server(
                project_root=proj,
                image_dir=photos_dir,
                model_path=model_path,
                ref_path=ref_path,
                solve_out=solve_out,
                port=0,
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html_doc = urlopen(base + "/").read().decode("utf-8")
                assert "World Viewer" in html_doc
                assert "Camera Parameters" in html_doc

                project = _get_json(base + "/api/project")
                assert len(project["photos"]) == len(cams)
                assert all(p["has_image"] for p in project["photos"])
                assert project["model"]["edges"]
                assert project["model"]["faces"]
                assert cfg.image_paths["cam_000"].parent.name == "photos"

                img_bytes = urlopen(base + "/api/image?photo=cam_000").read()
                assert img_bytes.startswith(b"\x89PNG")

                missing_code = None
                try:
                    urlopen(base + "/api/image?photo=does_not_exist")
                except HTTPError as err:
                    missing_code = err.code
                assert missing_code == 404

                # Verify marks GET and POST write inside project_root even from another CWD
                orig_m = _get_json(base + "/api/marks?photo=cam_000&set=benchbox")
                orig_m.setdefault("tool", "dioptrice_marker v1")
                save_resp = _post_json(
                    base + "/api/marks",
                    {"photo": "cam_000", "set": "benchbox", "data": orig_m},
                )
                assert save_resp["saved"] == os.path.join(
                    "benchbox-marks", "benchbox-marks-cam_000.json"
                )
                assert not (other_cwd / "benchbox-marks").exists()

                # Run Facade two-step initial estimate mode
                init_proj = _post_json(base + "/api/solve", {"mode": "facade_init"})
                assert init_proj["solve"]["mode"] == "facade_init"
                assert len(init_proj["solve"]["cameras"]) >= 5

                # Run full model bundle solve
                solved_proj = _post_json(base + "/api/solve", {"mode": "model"})
                solve_data = solved_proj["solve"]
                assert solve_data["mode"] == "model"
                assert solve_data["edge_rms_px2000"] < 2.0
                for sym, tv in truth_dims.items():
                    cmp_res = synthetic.compare_scalar(
                        solve_data["dims"][sym],
                        tv,
                        abs_tol=3.0,
                        sd=solve_data["sd"].get(sym),
                        max_sigmas=4.0,
                    )
                    assert cmp_res["ok"], f"{sym} mismatch: {cmp_res}"
                assert solve_out.is_file()

                # Verify 2D wireframe reprojection for cam_000
                reproj = _get_json(base + "/api/reproject?photo=cam_000")
                assert reproj["posed"] is True
                assert len(reproj["edges"]) == len(ed_3d)
                assert any(p["kind"] == "ref" for p in reproj["points"])
                assert any(p["kind"] == "model" for p in reproj["points"])
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)
        finally:
            os.chdir(old_cwd)


def test_cli_ui_subcommand_parses():
    args = cli.build_parser().parse_args(
        ["ui", "--project-root", ".", "--port", "8779", "--no-browser"]
    )
    assert args.command == "ui"
    assert args.port == 8779
    assert args.no_browser is True


def test_demo_ui_prepare_and_solve():
    sys.path.insert(0, str(ROOT / "examples"))
    import demo_ui

    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir) / "demo"
        paths = demo_ui.prepare_demo_project(d, image_size=(800, 600))
        assert (paths["photos_dir"] / "shot_00.png").is_file()
        assert paths["model_path"].is_file()
        assert paths["ref_path"].is_file()
        assert paths["checks_path"].is_file()

        chk_specs = cli._load_checks_json(paths["checks_path"])
        srv, _ = create_workbench_server(
            project_root=paths["project_root"],
            image_dir=paths["photos_dir"],
            marks_paths=[paths["marks_dir"]],
            model_path=paths["model_path"],
            ref_path=paths["ref_path"],
            check_specs=chk_specs,
            port=0,
        )
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            proj = _get_json(base + "/api/project")
            assert len(proj["photos"]) == 8
            fids = {f[0] for f in proj["feature_sets"]["box_cylinder"]}
            assert model.feature_id("ASSY", "base", "c---") in fids
            assert model.feature_id("ASSY", "base", "ex_--") in fids

            solved_m = _post_json(base + "/api/solve", {"mode": "model"})
            assert solved_m["solve"]["edge_rms_px2000"] < 2.0

            solved_p = _post_json(base + "/api/solve", {"mode": "point"})
            assert solved_p["solve"]["overall_rms_px2000"] < 2.0
            assert all(c["passed"] is True for c in solved_p["solve"]["checks"])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


def test_demo_ui_photos_only_and_freeform_marks():
    sys.path.insert(0, str(ROOT / "examples"))
    import demo_ui

    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        # First verify --no-marks leaves marks empty while preserving model/ref
        nm = demo_ui.prepare_demo_project(d / "no_marks", image_size=(640, 480), include_marks=False)
        assert nm["model_path"] is not None and nm["model_path"].is_file()
        assert list(nm["marks_dir"].glob("*.json")) == []  # type: ignore[union-attr]

        # Now verify --photos-only creates ONLY photos and supports manual freeform points/edges
        po = demo_ui.prepare_demo_project(d / "photos_only", image_size=(640, 480), photos_only=True)
        assert po["model_path"] is None and po["ref_path"] is None and po["marks_dir"] is None
        assert (po["photos_dir"] / "shot_00.png").is_file()  # type: ignore[operator]

        srv, _ = create_workbench_server(
            project_root=po["project_root"],  # type: ignore[arg-type]
            image_dir=po["photos_dir"],
            port=0,
        )
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            proj0 = _get_json(base + "/api/project")
            assert len(proj0["photos"]) == 8
            assert proj0["model"] is None and proj0["reference"] is None
            assert proj0["feature_sets"]["default"] == []

            # Save manual freeform point P1 and edge E1 on shot_00
            _post_json(
                base + "/api/marks",
                {
                    "photo": "shot_00",
                    "set": "default",
                    "data": {
                        "tool": "dioptrice_marker v1",
                        "set": "default",
                        "photo": "shot_00",
                        "width": 640,
                        "height": 480,
                        "points": {"P1": {"group": "default", "x": 100.0, "y": 120.0, "visible": True}},
                        "edges": {
                            "E1": {
                                "group": "default",
                                "visible": True,
                                "points": [{"x": 10.0, "y": 20.0}, {"x": 80.0, "y": 90.0}],
                            }
                        },
                    },
                },
            )
            proj1 = _get_json(base + "/api/project")
            assert "E1" in proj1["edge_ids"]
            assert {f[0] for f in proj1["feature_sets"]["default"]} == {"P1", "E1"}
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


def test_block_builder_equate_lock_and_link_correspondence():
    with tempfile.TemporaryDirectory() as tmpdir:
        proj_root = Path(tmpdir) / "proj"
        photos_dir = proj_root / "photos"
        photos_dir.mkdir(parents=True)
        cv2.imwrite(str(photos_dir / "shot_a.png"), np.zeros((480, 640, 3), dtype=np.uint8))

        srv, _ = create_workbench_server(
            project_root=proj_root,
            image_dir=photos_dir,
            port=0,
        )
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # 1. Add root box, child box, and grandchild cylinder directly from UI API
            p1 = _post_json(base + "/api/model/add_block", {"name": "main", "kind": "box"})
            assert "main" in p1["model"]["primitives"]
            assert (proj_root / "model.json").is_file()

            p2 = _post_json(
                base + "/api/model/add_block",
                {"name": "porch", "kind": "box", "parent": "main"},
            )
            assert p2["model"]["primitives"]["porch"]["attach"]["to"] == "main"

            p3 = _post_json(
                base + "/api/model/add_block",
                {"name": "post", "kind": "cylinder", "parent": "porch"},
            )
            assert p3["model"]["primitives"]["post"]["attach"]["to"] == "porch"

            # 2. Equate porch depth (slot 1) -> main_w and lock main_w as constant 185.0 mm
            p_upd = _post_json(
                base + "/api/model/update",
                {
                    "name": "porch",
                    "slot_updates": [
                        {"slot_index": 1, "symbol": "main_w", "value": 185.0, "locked": True}
                    ],
                },
            )
            assert p_upd["model"]["symbol_refs"]["main_w"] == 2
            assert p_upd["model"]["spec_dims"]["main_w"] == 185.0
            assert "porch_d" not in p_upd["model"]["spec_dims"]

            # 3. Delete middle block 'porch' -> child 'post' must re-parent to 'main'
            p_del = _post_json(base + "/api/model/delete_block", {"name": "porch"})
            assert "porch" not in p_del["model"]["primitives"]
            assert p_del["model"]["primitives"]["post"]["attach"]["to"] == "main"

            # 4. Save an uncorresponded edge mark E1 and link it to model edge OBJ_MAIN_ex_mm
            _post_json(
                base + "/api/marks",
                {
                    "photo": "shot_a",
                    "set": "default",
                    "data": {
                        "tool": "dioptrice_marker v1",
                        "set": "default",
                        "photo": "shot_a",
                        "width": 640,
                        "height": 480,
                        "points": {},
                        "edges": {
                            "E1": {
                                "group": "default",
                                "visible": True,
                                "points": [{"x": 100.0, "y": 100.0}, {"x": 200.0, "y": 100.0}],
                            }
                        },
                    },
                },
            )
            linked = _post_json(
                base + "/api/marks/link",
                {
                    "photo": "shot_a",
                    "set": "default",
                    "from_id": "E1",
                    "to_id": "OBJ_MAIN_ex_mm",
                },
            )
            assert linked["linked"] == ["E1", "OBJ_MAIN_ex_mm"]
            reloaded = _get_json(base + "/api/marks?photo=shot_a&set=default")
            assert "OBJ_MAIN_ex_mm" in reloaded["edges"]
            assert "E1" not in reloaded["edges"]
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


def test_workbench_dome_horizon_marks_solve_and_overlay():
    """The horizon of a dome flows through the workbench: listing, marks, solve and the overlay."""
    import test_pavilion as pav

    spec, truth, mfs, n_limb = pav._build(seed=21, n_cameras=6, noise_px=0.8, with_limbs=True)
    assert n_limb >= 3
    spec_dict = pav._spec_dict()
    lid = model.feature_id("PAV", "dome", model.LIMB_FEATURE)

    with tempfile.TemporaryDirectory() as tmpdir:
        proj = Path(tmpdir) / "proj"
        photos_dir = proj / "photos"
        photos_dir.mkdir(parents=True)
        (proj / "model.json").write_text(json.dumps(spec_dict), encoding="utf-8")
        marks_dir = proj / "pavilion-marks"
        dummy = np.full((60, 80, 3), 90, dtype=np.uint8)
        for mf in mfs:
            marks.save_mark_file(mf, marks_dir / f"pavilion-marks-{mf.photo_id}.json")
            cv2.imwrite(str(photos_dir / f"{mf.photo_id}.png"), dummy)
        srv, _cfg = create_workbench_server(
            project_root=proj,
            image_dir=photos_dir,
            model_path=proj / "model.json",
            ref_path=None,
            solve_out=proj / "solve.json",
            port=0,
        )
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            project = _get_json(base + "/api/project")
            assert [lb["id"] for lb in project["model"]["limbs"]] == [lid]
            assert lid in project["edge_ids"]
            assert any(f[0] == lid and "HORIZON" in f[2] for f in project["feature_sets"]["pavilion"])
            # a dome has no edges of its own
            assert not any(e["primitive"] == "dome" for e in project["model"]["edges"])
            assert project["model"]["faces"]

            solved = _post_json(base + "/api/solve", {"mode": "model"})["solve"]
            assert solved["limb_rms_px2000"] is not None and solved["limb_rms_px2000"] < 3.0
            tol = 0.04 * truth["dome_r"] + 2.0
            assert abs(solved["dims"]["dome_r"] - truth["dome_r"]) < tol

            # The predicted horizon drawn on a photograph lies on the clicks that were marked
            pid = next(m.photo_id for m in mfs if lid in m.edges)
            rep = _get_json(base + f"/api/reproject?photo={pid}")
            runs = [np.asarray(r, dtype=float) for lb in rep["limbs"] for r in lb["runs"]]
            assert runs and all(len(r) >= 2 for r in runs)
            dense = np.vstack(
                [
                    np.column_stack(
                        [np.interp(np.linspace(0, len(r) - 1, 20 * len(r)), np.arange(len(r)), r[:, k]) for k in (0, 1)]
                    )
                    for r in runs
                ]
            )
            clicks = np.asarray(next(m for m in mfs if m.photo_id == pid).edges[lid].points, dtype=float)
            gaps = [float(np.min(np.linalg.norm(dense - c, axis=1))) for c in clicks]
            assert max(gaps) < 4.0, f"predicted horizon misses marked clicks by up to {max(gaps):.1f} px"
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


def _serve_project(tmpdir, set_name, spec_dict, mfs):
    proj = Path(tmpdir) / "proj"
    photos_dir = proj / "photos"
    photos_dir.mkdir(parents=True)
    (proj / "model.json").write_text(json.dumps(spec_dict), encoding="utf-8")
    dummy = np.full((60, 80, 3), 90, dtype=np.uint8)
    for mf in mfs:
        marks.save_mark_file(mf, proj / f"{set_name}-marks" / f"{set_name}-marks-{mf.photo_id}.json")
        cv2.imwrite(str(photos_dir / f"{mf.photo_id}.png"), dummy)
    srv, _cfg = create_workbench_server(
        project_root=proj, image_dir=photos_dir, model_path=proj / "model.json", ref_path=None,
        solve_out=proj / "solve.json", port=0,
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{srv.server_address[1]}"


def _clicks_vs_overlay(rep, lid, mf):
    """Largest exact distance from a marked click to the predicted outline drawn for ``lid``."""
    runs = [np.asarray(r, dtype=float) for lb in rep["limbs"] if lb["id"] == lid for r in lb["runs"]]
    assert runs and all(len(r) >= 3 for r in runs)
    A = np.vstack([r[:-1] for r in runs])
    B = np.vstack([r[1:] for r in runs])
    E = B - A

    def dist(p):
        t = np.clip(((p - A) * E).sum(axis=1) / np.maximum((E * E).sum(axis=1), 1e-12), 0.0, 1.0)
        return float(np.min(np.linalg.norm(p - (A + t[:, None] * E), axis=1)))

    return max(dist(c) for c in np.asarray(mf.edges[lid].points, dtype=float))


def test_workbench_lists_marks_solves_and_overlays_round_solid_outlines():
    """Cylinders and cones flow through the workbench like domes: listing, marks, solve and overlay."""
    import test_round as rnd
    import test_tilt as tilt

    # --- upright cylinder (tank) and cone (roof) of one silo
    spec, truth, mfs, n_limb = rnd._build(31)
    assert n_limb >= 8
    lids = {pn: model.feature_id("S", pn, model.LIMB_FEATURE) for pn in ("tank", "roof")}
    with tempfile.TemporaryDirectory() as tmpdir:
        srv, t, base = _serve_project(tmpdir, "silo", rnd._spec_dict(), mfs)
        try:
            project = _get_json(base + "/api/project")
            limbs = {lb["id"]: lb for lb in project["model"]["limbs"]}
            assert set(limbs) == set(lids.values())
            tank, roof = limbs[lids["tank"]], limbs[lids["roof"]]
            assert tank["kind"] == "round" and roof["kind"] == "round"
            assert len(tank["centre"]) == 3 and abs(np.linalg.norm(tank["up"]) - 1.0) < 1e-5
            assert tank["height"] > 0 and tank["r0"] > 0 and tank["r1"] == tank["r0"]  # a cylinder
            assert roof["r0"] > 0 and roof["r1"] == 0.0  # a full cone
            for lid in lids.values():
                assert lid in project["edge_ids"]
                assert any(f[0] == lid and "OUTLINE" in f[2] for f in project["feature_sets"]["silo"]), lid
            solved = _post_json(base + "/api/solve", {"mode": "model"})["solve"]
            assert solved["limb_rms_px2000"] is not None and solved["limb_rms_px2000"] < 3.0
            for lid in lids.values():
                pid = next(m.photo_id for m in mfs if lid in m.edges)
                rep = _get_json(base + f"/api/reproject?photo={pid}")
                mf = next(m for m in mfs if m.photo_id == pid)
                gap = _clicks_vs_overlay(rep, lid, mf)
                assert gap < 3.0, f"predicted outline of {lid} misses marked clicks by {gap:.1f} px"
                assert all(lb.get("closed") for lb in rep["limbs"] if lb["id"] == lid)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    # --- a tilted cylinder: the axis in the payload follows the rotation
    spec_t, truth_t, mfs_t, n_t = tilt._build(41, 25.0)
    d = tilt._spec_dict()
    d["angles"]["tilt"]["guess"] = 25.0
    lid_t = model.feature_id("A", "arm", model.LIMB_FEATURE)
    with tempfile.TemporaryDirectory() as tmpdir:
        srv, t, base = _serve_project(tmpdir, "arm", d, mfs_t)
        try:
            project = _get_json(base + "/api/project")
            arm = next(lb for lb in project["model"]["limbs"] if lb["id"] == lid_t)
            up = np.asarray(arm["up"])
            assert abs(math.degrees(math.acos(up[1])) - 25.0) < 0.01, up  # tilted 25 degrees off vertical
            # marks saved through the endpoint load again, with the outline kept as an edge-kind entry
            pid = next(m.photo_id for m in mfs_t if lid_t in m.edges)
            mf = next(m for m in mfs_t if m.photo_id == pid)
            path = Path(tmpdir) / "proj" / "arm-marks" / f"arm-marks-{pid}.json"
            out = _post_json(base + "/api/marks", {"photo": pid, "set": "arm", "data": {**json.loads(path.read_text()), "tool": "dioptrice_marker v1"}})
            reloaded = marks.load_mark_file(
                json.loads((Path(tmpdir) / "proj" / out["saved"]).read_text()), photo_id=pid, feature_set="arm"
            )
            assert lid_t in reloaded.edges and len(reloaded.edges[lid_t].points) >= 5
            solved = _post_json(base + "/api/solve", {"mode": "model"})["solve"]
            assert solved["limb_rms_px2000"] is not None and solved["limb_rms_px2000"] < 3.0
            assert abs(solved["dims"]["tilt"] - 25.0) < 1.5, solved["dims"]["tilt"]
            rep = _get_json(base + f"/api/reproject?photo={pid}")
            assert _clicks_vs_overlay(rep, lid_t, mf) < 3.0
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


_LIMB_TOOL_JS = """<pre id="hzout">PENDING</pre><script>
(async () => { const sleep = ms => new Promise(r => setTimeout(r, ms)); const out = {};
 try {
  for (let i = 0; i < 200 && !(window.APP && APP.project && APP.viewers && APP.viewers[0].photo && APP.project.model); i++) await sleep(50);
  await sleep(300);
  out.kinds = (APP.project.model.limbs || []).map(l => l.kind + ':' + l.id);
  document.getElementById('t-limb').click();
  out.tool = APP.tool;
  for (let k = 0; k < 6; k++) handleLimbClick(0, 8 + k * 9, 14 + k * 4);
  out.pending = APP.viewers[0].pendingLimb && APP.viewers[0].pendingLimb.fid;
  out.nPending = APP.viewers[0].pendingLimb && APP.viewers[0].pendingLimb.points.length;
  cancelLimb(0, true); out.afterBackspace = APP.viewers[0].pendingLimb.points.length;  // Backspace removes the last click
  handleLimbClick(0, 60, 40);
  await finishLimb(0);                                                                   // Enter finishes and saves
  const m = getMarksObj(APP.viewers[0].photo, APP.activeSet);
  out.saved = Object.fromEntries(Object.entries(m.edges).map(([k, e]) => [k, e.points.length]));
  out.photo = APP.viewers[0].photo; out.set = APP.activeSet;
  out.listed = (APP.project.feature_sets[APP.activeSet] || []).filter(f => f[0].endsWith('_limb')).map(f => f[0]);
 } catch (e) { out.exception = String(e && e.stack || e); }
 document.getElementById('hzout').textContent = 'JSON' + JSON.stringify(out);
})();</script>"""


def test_workbench_outline_tool_accepts_round_solids_in_a_real_browser():
    import html as _html
    import shutil
    import subprocess

    import test_round as rnd
    import dioptrice.ui.server as ui_server

    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        return  # no browser available: skipped
    spec, truth, mfs, _ = rnd._build(31, with_limbs=False)  # no outline marks yet: the tool starts from none
    original = ui_server._render_workbench_html
    ui_server._render_workbench_html = lambda cfg: original(cfg).replace(b"</body>", _LIMB_TOOL_JS.encode() + b"</body>")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            srv, t, base = _serve_project(tmpdir, "silo", rnd._spec_dict(), mfs)
            try:
                dom = subprocess.run(
                    [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmpdir}/prof",
                     "--virtual-time-budget=20000", "--dump-dom", base + "/"],
                    capture_output=True, text=True, timeout=120,
                ).stdout
                marker = '<pre id="hzout">JSON'
                start = dom.index(marker) + len(marker)
                res = json.loads(_html.unescape(dom[start : dom.index("</pre>", start)]))
                assert "exception" not in res, res
                lids = {model.feature_id("S", pn, model.LIMB_FEATURE) for pn in ("tank", "roof")}
                assert {k.split(":", 1)[1] for k in res["kinds"] if k.startswith("round:")} == lids, res["kinds"]
                assert res["tool"] == "limb" and res["pending"] in lids, res
                assert res["nPending"] == 6 and res["afterBackspace"] == 5, res
                # Enter saved the outline as an edge-kind entry with 6 points, and the file loads again
                fid = res["pending"]
                assert res["saved"][fid] == 6, res
                assert res["listed"] and set(res["listed"]) == lids, res
                f = Path(tmpdir) / "proj" / "silo-marks" / f"silo-marks-{res['photo']}.json"
                again = marks.load_mark_file(json.loads(f.read_text()), photo_id=res["photo"], feature_set="silo")
                assert len(again.edges[fid].points) == 6
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)
    finally:
        ui_server._render_workbench_html = original
