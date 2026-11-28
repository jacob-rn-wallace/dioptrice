"""Tests for the synthetic-scene generator and truth comparison helpers."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic


def test_zero_noise_projection_matches_opencv():
    scene = synthetic.make_synthetic_scene(seed=7, n_cameras=8, n_boxes=2, noise_px=0.0)
    all_pts = {**scene.reference_points, **scene.object_points}
    keys = sorted(all_pts)
    X = np.array([all_pts[k] for k in keys], dtype=float)

    for cam in scene.cameras:
        assert 700.0 <= cam.f_px <= 15000.0
        assert abs(cam.pp_offset[0]) > 0.0 and abs(cam.pp_offset[1]) > 0.0
        uv, z = synthetic.project_points(cam, X)
        assert np.all(z > 100.0)

        cv_uv, _ = cv2.projectPoints(X, cam.rvec, cam.t, cam.K, None)
        cv_uv = cv_uv.reshape(-1, 2)
        assert np.max(np.abs(uv - cv_uv)) < 1e-9

        obs = scene.observations[cam.name]["points"]
        for idx, k in enumerate(keys):
            assert obs[k]["visible"] is True
            assert abs(obs[k]["x"] - uv[idx, 0]) < 1e-9
            assert abs(obs[k]["y"] - uv[idx, 1]) < 1e-9


def test_focal_length_range_and_noise_level():
    scene = synthetic.make_synthetic_scene(
        seed=19, n_cameras=24, n_boxes=2, noise_px=1.25, focal_range=(700.0, 15000.0)
    )
    focals = [c.f_px for c in scene.cameras]
    assert min(focals) < 1500.0
    assert max(focals) > 7000.0

    all_pts = {**scene.reference_points, **scene.object_points}
    keys = sorted(all_pts)
    X = np.array([all_pts[k] for k in keys], dtype=float)
    sq_errs = []
    for cam in scene.cameras:
        uv, _ = synthetic.project_points(cam, X)
        obs = scene.observations[cam.name]["points"]
        for idx, k in enumerate(keys):
            assert obs[k]["visible"] is True
            dx = obs[k]["x"] - uv[idx, 0]
            dy = obs[k]["y"] - uv[idx, 1]
            sq_errs.extend([dx * dx, dy * dy])

    emp_sigma = float(np.sqrt(np.mean(sq_errs)))
    assert 1.05 <= emp_sigma <= 1.45, f"unexpected empirical sigma: {emp_sigma}"


def test_box_geometry_and_heldout_checks():
    scene = synthetic.make_synthetic_scene(seed=3, n_cameras=4, n_boxes=2, noise_px=0.5)
    assert len(scene.boxes) == 2
    for box in scene.boxes:
        corners = box.corners()
        edges = box.edges()
        assert len(corners) == 8
        assert len(edges) == 12
        for ename, (p0, p1) in edges.items():
            axis = {"ex": 0, "ey": 1, "ez": 2}[ename[:2]]
            assert abs(np.linalg.norm(p1 - p0) - box.size[axis]) < 1e-9

    for _, (k0, k1, expected) in scene.heldout_checks.items():
        actual = float(np.linalg.norm(scene.object_points[k1] - scene.object_points[k0]))
        assert abs(actual - expected) < 1e-9


def test_comparison_helpers():
    res_ok = synthetic.compare_scalar(150.4, 150.0, abs_tol=1.0, sd=0.5, max_sigmas=2.0)
    assert res_ok["ok"] is True
    assert abs(res_ok["z_score"] - 0.8) < 1e-9

    res_bad = synthetic.compare_scalar(153.0, 150.0, abs_tol=5.0, sd=0.5, max_sigmas=3.0)
    assert res_bad["ok"] is False

    scene = synthetic.make_synthetic_scene(seed=11, n_cameras=4, n_boxes=1, noise_px=0.0)
    pts_cmp = synthetic.compare_points_3d(scene.object_points, scene.object_points, max_rms_mm=1e-6)
    assert pts_cmp["ok"] is True and pts_cmp["rms_mm"] == 0.0

    cam_map = {c.name: c for c in scene.cameras}
    cam_cmp = synthetic.compare_cameras(cam_map, scene.cameras)
    assert cam_cmp["ok"] is True and cam_cmp["max_rot_deg"] < 1e-6
