"""End-to-end tests for marker server, CLI subcommands, and worked golden example."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tests"))

import box_and_cylinder
import synthetic
from dioptrice import cli, marks, refobj
from dioptrice.marker import create_marker_server


def test_marker_server_saves_relative_to_project_root():
    with tempfile.TemporaryDirectory() as tmpdir:
        project_root = Path(tmpdir) / "proj"
        project_root.mkdir()
        other_cwd = Path(tmpdir) / "elsewhere"
        other_cwd.mkdir()

        fset = {
            "name": "demo",
            "title": "Demo Marker",
            "features": [["P1", "Body", "First point", [50, 60]]],
        }
        old_cwd = os.getcwd()
        os.chdir(other_cwd)
        try:
            srv, cfg = create_marker_server(
                fset, project_root=project_root, set_name="demo", port=0
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                html_page = urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
                assert "Demo Marker" in html_page

                payload = {
                    "file": "shot_01.jpg",
                    "data": {
                        "tool": "dioptrice_marker v1",
                        "set": "demo",
                        "photo": "shot_01.jpg",
                        "width": 1200,
                        "height": 900,
                        "points": {"P1": {"x": 100.0, "y": 200.0, "visible": True}},
                    },
                }
                req = Request(
                    f"http://127.0.0.1:{port}/save",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                resp = json.loads(urlopen(req).read().decode("utf-8"))
                assert resp["saved"] == os.path.join("demo-marks", "demo-marks-shot_01.json")
                expected_file = project_root / "demo-marks" / "demo-marks-shot_01.json"
                assert expected_file.is_file()
                assert not (other_cwd / "demo-marks").exists()

                reloaded = json.loads(
                    urlopen(f"http://127.0.0.1:{port}/marks?photo=shot_01.jpg").read().decode("utf-8")
                )
                assert reloaded["points"]["P1"]["x"] == 100.0
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)
        finally:
            os.chdir(old_cwd)


def test_cli_pipeline_end_to_end():
    scene = synthetic.make_synthetic_scene(
        seed=88, n_cameras=7, n_boxes=1, noise_px=0.5, focal_range=(1100.0, 3200.0)
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        ref_path = d / "ref.json"
        ref = refobj.ReferenceObject(
            name="plate",
            features={
                k: refobj.ReferenceFeature(id=k, xyz=np.asarray(v, dtype=float))
                for k, v in scene.reference_points.items()
            },
        )
        refobj.save_reference_object(ref, ref_path)

        marks_dir = d / "all-marks"
        for cam in scene.cameras:
            mf = marks.load_mark_file(
                scene.observations[cam.name], photo_id=cam.name, feature_set="all"
            )
            marks.save_mark_file(mf, marks_dir / f"all-marks-{cam.name}.json")

        cov_md = d / "cov.md"
        cov_html = d / "cov.html"
        dupes_json = d / "dupes.json"
        bundle_json = d / "bundle.json"

        assert cli.main(["dedupe", str(marks_dir), "--no-images", "--out", str(dupes_json)]) == 0
        assert (
            cli.main(
                [
                    "coverage",
                    str(marks_dir),
                    "--ref",
                    str(ref_path),
                    "--md-out",
                    str(cov_md),
                    "--html-out",
                    str(cov_html),
                ]
            )
            == 0
        )
        assert cov_md.is_file() and cov_html.is_file()

        assert (
            cli.main(
                [
                    "solve",
                    str(marks_dir),
                    "--ref",
                    str(ref_path),
                    "--dupes",
                    str(dupes_json),
                    "--out",
                    str(bundle_json),
                ]
            )
            == 0
        )
        solved = json.loads(bundle_json.read_text(encoding="utf-8"))
        assert len(solved["cameras"]) == 7
        assert solved["overall_rms_px2000"] < 1.5


def test_golden_example_box_and_cylinder():
    summary = box_and_cylinder.run_example(seed=2026, noise_px=0.8)
    pt_b = summary["point_bundle"]
    mb = summary["model_bundle"]
    truth = summary["truth_dims"]

    assert len(pt_b.cameras) == 10
    assert pt_b.overall_rms_px2000 < 2.0
    assert mb.edge_rms_px2000 is not None and mb.edge_rms_px2000 < 2.0

    for cr in summary["check_results"]:
        assert cr.passed is True, f"Golden check failed: {cr}"

    for sym, true_v in truth.items():
        cmp_res = synthetic.compare_scalar(
            mb.dims[sym], true_v, abs_tol=3.0, sd=mb.sd.get(sym), max_sigmas=4.0
        )
        assert cmp_res["ok"], f"Golden box-and-cylinder mismatch for {sym}: {cmp_res}"


def test_cli_multiset_filters_and_downrank_path():
    import cv2

    scene = synthetic.make_synthetic_scene(
        seed=89, n_cameras=7, n_boxes=1, noise_px=0.4, focal_range=(1200.0, 3000.0)
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        ref_path = d / "ref.json"
        ref = refobj.ReferenceObject(
            name="plate",
            features={
                f"refset:{k.replace(':', '_')}": refobj.ReferenceFeature(
                    id=f"refset:{k.replace(':', '_')}", xyz=np.asarray(v, dtype=float)
                )
                for k, v in scene.reference_points.items()
            },
        )
        refobj.save_reference_object(ref, ref_path)

        ref_dir = d / "refset-marks"
        obj_dir = d / "objset-marks"
        img_real = d / "photos" / "real"
        img_down = d / "photos" / "reposts"
        img_renders = d / "photos" / "renders"
        img_thumbs = d / "photos" / "thumbs"
        img_real.mkdir(parents=True)
        img_down.mkdir(parents=True)
        img_renders.mkdir(parents=True)
        img_thumbs.mkdir(parents=True)

        # Build two identical textured images with different paths to test --downrank-path
        rng = np.random.default_rng(7)
        tex = np.full((600, 800, 3), 30, dtype=np.uint8)
        for _ in range(180):
            x, y = int(rng.integers(25, 775)), int(rng.integers(25, 575))
            r = int(rng.integers(8, 25))
            col = tuple(int(c) for c in rng.integers(80, 255, size=3))
            cv2.circle(tex, (x, y), r, col, -1)
            cv2.rectangle(tex, (x - r, y - r), (x + r, y + r), col, 2)
            cv2.putText(
                tex,
                str(int(rng.integers(0, 99))),
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
        cv2.imwrite(str(img_real / "real_shot.png"), tex)
        cv2.imwrite(str(img_down / "repost_shot.png"), tex)
        cv2.imwrite(str(img_renders / "repost_shot.png"), tex)  # derived dir skipped by _find_images
        cv2.imwrite(str(img_thumbs / "real_shot.jpg"), tex)  # thumb dir skipped by _find_images

        for idx, cam in enumerate(scene.cameras):
            raw_pts = scene.observations[cam.name]["points"]
            ref_pts = {
                k.replace(":", "_"): v
                for k, v in raw_pts.items()
                if k in scene.reference_points
            }
            obj_pts = {
                k.replace(":", "_"): v
                for k, v in raw_pts.items()
                if k not in scene.reference_points
            }
            # Add a bogus poisoned point prefixed DROP_ to objset when hardware == fm2
            obj_pts["DROP_BAD"] = {"x": 10.0, "y": 10.0, "visible": True}

            mf_ref = marks.load_mark_file(
                {"width": cam.width, "height": cam.height, "camera": "CAM_A", "points": ref_pts},
                photo_id=cam.name,
                feature_set="refset",
            )
            marks.save_mark_file(mf_ref, ref_dir / f"refset-marks-{cam.name}.json")

            mf_obj = marks.load_mark_file(
                {"width": cam.width, "height": cam.height, "hardware": "fm2", "points": obj_pts},
                photo_id=cam.name,
                feature_set="objset",
            )
            marks.save_mark_file(mf_obj, obj_dir / f"objset-marks-{cam.name}.json")

        # Mark files referencing real_shot and repost_shot so default allowed_stems includes them
        for pid in ("real_shot", "repost_shot"):
            mf_dup = marks.load_mark_file(
                {"width": 800, "height": 600, "points": {}},
                photo_id=pid,
                feature_set="dupset",
            )
            marks.save_mark_file(mf_dup, d / "dupset-marks" / f"dupset-marks-{pid}.json")

        found = cli._find_images(d / "photos", allowed_stems={"real_shot", "repost_shot"})
        assert found["real_shot"].parent.name == "real"
        assert found["repost_shot"].parent.name == "reposts"

        dupes_out = d / "dupes.json"
        assert (
            cli.main(
                [
                    "dedupe",
                    str(d / "dupset-marks"),
                    "--images",
                    str(d / "photos"),
                    "--downrank-path",
                    "/reposts/",
                    "--min-inliers",
                    "25",
                    "--out",
                    str(dupes_out),
                ]
            )
            == 0
        )
        dup_groups = json.loads(dupes_out.read_text(encoding="utf-8"))
        assert len(dup_groups) == 1
        assert dup_groups[0]["canonical"] == "real_shot"

        solve_out = d / "solve.json"
        assert (
            cli.main(
                [
                    "solve",
                    str(ref_dir),
                    str(obj_dir),
                    "--ref",
                    str(ref_path),
                    "--camera",
                    "CAM_A",
                    "--filter-set",
                    "objset:hardware=fm2",
                    "--keep-prefixes-if",
                    "objset:hardware=fm2:OBJ_",
                    "--qualify-ids",
                    "--out",
                    str(solve_out),
                ]
            )
            == 0
        )
        solved = json.loads(solve_out.read_text(encoding="utf-8"))
        assert len(solved["cameras"]) == 7
        assert "overall_component_rms_px2000" in solved
        assert solved["points"] and all(k.startswith("objset:OBJ_") for k in solved["points"])
        assert "objset:DROP_BAD" not in solved["points"]


def test_marker_outlines_and_feature_types():
    from dioptrice.marker import server as ms
    feats = [["P1", "Outline", "corner 1", [40, 20]], ["P2", "Outline", "corner 2", [90, 20]],
             ["KEY_E", "Keys", "key", [10, 10], "point"], ["X_E", "Keys", "edge", [10, 50, 30, 50]]]
    name, title, f, o = ms._load_feature_set({"name": "s", "features": feats}, None)
    assert o == []
    spec = {"name": "s", "features": feats,
            "outlines": [{"name": "plate", "points": ["P1", "P2"], "closed": True}]}
    _, _, _, o = ms._load_feature_set(spec, None)
    assert o == [{"name": "plate", "points": ["P1", "P2"], "closed": True}]
    try:
        ms._load_feature_set({**spec, "outlines": [{"points": ["NOPE"]}]}, None)
        raise AssertionError("unknown outline id accepted")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as d:
        srv, cfg = create_marker_server(spec, project_root=d)
        html = ms._render_html(cfg).decode()
        srv.server_close()
    assert '"closed": true' in html and "/*OUTLINES*/" not in html
    assert '["KEY_E", "Keys", "key", [10, 10], "point"]' in html
