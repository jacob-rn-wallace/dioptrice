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
