"""Tests for dioptrice.checks (independent checks, outliers, LOO, reporting)."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic
from dioptrice import bundle, checks, marks, refobj


def test_checks_from_reference_and_outlier_hunting():
    scene = synthetic.make_synthetic_scene(
        seed=61, n_cameras=8, n_boxes=1, noise_px=0.6, focal_range=(1000.0, 4000.0)
    )
    # Hold out two object points inside a ReferenceObject as checks
    held_keys = ["OBJ:B0_c---", "OBJ:B0_c+--"]
    features = {
        k: refobj.ReferenceFeature(id=k, xyz=np.asarray(v, dtype=float))
        for k, v in scene.reference_points.items()
    }
    for hk in held_keys:
        features[hk] = refobj.ReferenceFeature(
            id=hk, xyz=np.asarray(scene.object_points[hk], dtype=float), held_out=True
        )
    ref = refobj.ReferenceObject(name="ref_with_checks", features=features)

    # Inject one 45-px bad click on cam_002 for OBJ:B0_c+++
    mfs = []
    for idx, cam in enumerate(scene.cameras):
        raw = dict(scene.observations[cam.name])
        pts = {k: dict(v) for k, v in raw["points"].items()}
        if idx == 2 and "OBJ:B0_c+++" in pts and pts["OBJ:B0_c+++"].get("visible"):
            pts["OBJ:B0_c+++"]["x"] += 45.0
        raw["points"] = pts
        mfs.append(marks.load_mark_file(raw, photo_id=cam.name, feature_set="all"))

    res = bundle.solve_point_bundle(mfs, reference=ref)
    chk_specs = checks.checks_from_reference(
        ref, pairs=[("B0_sx", held_keys[0], held_keys[1])]
    )
    assert len(chk_specs) == 1
    chk_results = checks.evaluate_checks(res, chk_specs, max_sigmas=4.0)
    assert len(chk_results) == 1
    cr = chk_results[0]
    assert cr.passed is True
    assert cr.error_mm is not None and abs(cr.error_mm) < 3.0

    # Outlier detector must rank cam_002 / OBJ:B0_c+++ at the top
    worst = checks.observation_outliers(res, mfs, reference=ref, top_k=5, threshold_px2000=10.0)
    assert worst, "Expected the injected 45-px outlier click to be flagged"
    assert worst[0].photo_id == "cam_002"
    assert worst[0].feature_id == "OBJ:B0_c+++"

    cam_rep = checks.camera_residual_report(res)
    assert cam_rep[0].photo_id == "cam_002"
    assert cam_rep[0].is_outlier is True

    report_md = checks.format_report(res, chk_results, cam_rep, worst)
    assert "Independent checks" in report_md
    assert "cam_002" in report_md


def test_leave_one_out_checks():
    scene = synthetic.make_synthetic_scene(
        seed=63, n_cameras=6, n_boxes=1, noise_px=0.5, focal_range=(1000.0, 3200.0)
    )
    ref = refobj.ReferenceObject(
        name="plate",
        features={
            k: refobj.ReferenceFeature(id=k, xyz=np.asarray(v, dtype=float))
            for k, v in scene.reference_points.items()
        },
    )
    mfs = [
        marks.load_mark_file(scene.observations[c.name], photo_id=c.name, feature_set="all")
        for c in scene.cameras
    ]
    chk_name, (k0, k1, expected) = next(iter(scene.heldout_checks.items()))
    spec = [checks.CheckSpec(name=chk_name, point_a=k0, point_b=k1, expected_mm=expected)]
    loo = checks.leave_one_out_checks(
        mfs, spec, reference=ref, photo_ids=[scene.cameras[0].name, scene.cameras[1].name]
    )
    assert len(loo) == 2
    for row in loo:
        assert abs(row.check_deltas_mm[chk_name]) < 3.0


def test_check_result_carries_tolerance_mm_and_qualify_ids():
    scene = synthetic.make_synthetic_scene(
        seed=64, n_cameras=7, n_boxes=1, noise_px=0.5, focal_range=(1100.0, 3000.0)
    )
    ref = refobj.ReferenceObject(
        name="plate",
        features={
            f"setref:{k.replace(':', '_')}": refobj.ReferenceFeature(
                id=f"setref:{k.replace(':', '_')}", xyz=np.asarray(v, dtype=float)
            )
            for k, v in scene.reference_points.items()
        },
    )
    mfs = []
    for idx, c in enumerate(scene.cameras):
        obs_c = scene.observations[c.name]
        ref_pts = {
            k.replace(":", "_"): v
            for k, v in obs_c["points"].items()
            if k in scene.reference_points
        }
        obj_pts = {
            k.replace(":", "_"): dict(v)
            for k, v in obs_c["points"].items()
            if k not in scene.reference_points
        }
        if idx == 1 and "OBJ_B0_c+++" in obj_pts and obj_pts["OBJ_B0_c+++"].get("visible"):
            obj_pts["OBJ_B0_c+++"]["x"] += 35.0
        mfs.append(
            marks.load_mark_file(
                {"width": c.width, "height": c.height, "points": ref_pts},
                photo_id=c.name,
                feature_set="setref",
            )
        )
        mfs.append(
            marks.load_mark_file(
                {"width": c.width, "height": c.height, "points": obj_pts},
                photo_id=c.name,
                feature_set="setobj",
            )
        )

    res = bundle.solve_point_bundle(
        mfs, reference=ref, options=bundle.BundleOptions(qualify_ids=True)
    )
    chk_name, (k0, k1, expected) = next(iter(scene.heldout_checks.items()))
    specs = [
        checks.CheckSpec(
            name=chk_name,
            point_a=f"setobj:{k0.replace(':', '_')}",
            point_b=f"setobj:{k1.replace(':', '_')}",
            expected_mm=expected,
            tolerance_mm=3.5,
        ),
        checks.CheckSpec(
            name="missing",
            point_a="setobj:NO_SUCH_A",
            point_b="setobj:NO_SUCH_B",
            expected_mm=100.0,
            tolerance_mm=1.25,
        ),
    ]
    out = checks.evaluate_checks(res, specs, max_sigmas=4.0)
    assert out[0].tolerance_mm == 3.5
    assert out[0].passed is True
    assert out[1].tolerance_mm == 1.25
    assert out[1].passed is None

    outliers = checks.observation_outliers(
        res, mfs, reference=ref, qualify_ids=True, threshold_px2000=10.0
    )
    assert outliers and outliers[0].feature_id == "setobj:OBJ_B0_c+++"
