"""Tests for dioptrice.model (primitive specs, attach hierarchy, marker gen, point fit)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic
from dioptrice import model


def _tmast_spec() -> dict:
    return {
        "name": "tpost",
        "dims": {"bar_len": None, "bar_side": None, "stem_len": None, "stem_side": None},
        "guess": {"bar_len": 120.0, "bar_side": 12.0, "stem_len": 90.0, "stem_side": 10.0},
        "primitives": {
            "bar": {
                "type": "box",
                "size": ["bar_len", "bar_side", "bar_side"],
                "words": {
                    "x": ["REAR end", "FRONT end"],
                    "y": ["right side", "left side"],
                    "z": ["bottom", "top"],
                },
            },
            "stem": {
                "type": "box",
                "size": ["stem_side", "stem_side", "stem_len"],
                "words": {
                    "x": ["rear face", "front face"],
                    "y": ["right face", "left face"],
                    "z": ["foot end", "top end"],
                },
                "attach": {
                    "to": "bar",
                    "parent_face": "f-z",
                    "self_face": "f+z",
                    "twist_deg": 0.0,
                },
            },
        },
        "instances": ["INST1", "INST2"],
        "features": [
            ["bar", "c---"],
            ["bar", "c+--"],
            ["bar", "c-+-"],
            ["bar", "c++-"],
            ["bar", "c--+"],
            ["bar", "c+-+"],
            ["bar", "c-++"],
            ["bar", "c+++"],
            ["stem", "c---"],
            ["stem", "c+--"],
            ["stem", "c-+-"],
            ["stem", "c++-"],
        ],
    }


def test_attach_relation_and_edges():
    spec = model.load_model_spec(_tmast_spec())
    dims = {"bar_len": 140.0, "bar_side": 16.0, "stem_len": 100.0, "stem_side": 12.0}
    frames = model.primitive_frames(spec, dims)
    R_stem, t_stem = frames["stem"]
    # Bar bottom face is at z = -8; stem height is 100 so stem top (+z) meets z = -8,
    # placing stem centre at z = -8 - 50 = -58, with stem +z still pointing along bar +z.
    assert np.allclose(t_stem, [0.0, 0.0, -58.0], atol=1e-9)
    assert np.allclose(R_stem @ np.array([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0], atol=1e-9)

    edges = model.model_edges(spec, dims)
    assert len(edges) == 24  # 12 edges per box x 2 boxes
    p0, p1 = edges[("bar", "ex_--")]
    assert abs(np.linalg.norm(p1 - p0) - 140.0) < 1e-9


def test_marker_feature_set_generator():
    spec = model.load_model_spec(_tmast_spec())
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "tpost.json"
        payload = model.generate_marker_set(spec, out_path=out)
        assert out.exists()
        assert len(payload["features"]) == len(spec.instances) * len(spec.features)
        first = payload["features"][0]
        assert first[0] == "INST1_BAR_cmmm"
        assert "REAR end" in first[2] and "right side" in first[2] and "bottom" in first[2]
        assert 0 <= first[3][0] <= 260 and 0 <= first[3][1] <= 130


def test_fit_model_to_noisy_3d_points():
    spec = model.load_model_spec(_tmast_spec())
    truth = {"bar_len": 156.0, "bar_side": 18.0, "stem_len": 112.0, "stem_side": 14.0}
    rng = np.random.default_rng(17)
    pts_model = model.model_points(spec, truth)

    P3: dict[str, np.ndarray] = {}
    for ins in spec.instances:
        R = cv2.Rodrigues(rng.normal(0.0, 0.9, size=3))[0]
        t = rng.normal(0.0, 350.0, size=3)
        for (pn, ft), X in pts_model.items():
            if rng.random() < 0.9:
                P3[model.feature_id(ins, pn, ft)] = R @ X + t + rng.normal(0.0, 0.8, size=3)

    res = model.fit_model_to_points(spec, P3, n_starts=12)
    assert res.rms_mm < 2.5
    for sym, true_val in truth.items():
        cmp_res = synthetic.compare_scalar(
            res.dims[sym],
            true_val,
            abs_tol=3.0,
            sd=res.sd[sym],
            max_sigmas=3.5,
        )
        assert cmp_res["ok"], f"{sym} fit mismatch: {cmp_res}"


def test_underconstrained_dimension_reports_warning():
    # Single box with only top corners observed -> height sz is NOT determined
    spec_dict = {
        "name": "one_box",
        "dims": {"sx": None, "sy": None, "sz": None},
        "guess": {"sx": 100.0, "sy": 80.0, "sz": 50.0},
        "primitives": {"b": {"type": "box", "size": ["sx", "sy", "sz"]}},
        "instances": ["A"],
        "features": [["b", "c--+"], ["b", "c+-+"], ["b", "c-++"], ["b", "c+++"]],
    }
    spec = model.load_model_spec(spec_dict)
    truth = {"sx": 140.0, "sy": 90.0, "sz": 60.0}
    pts_m = model.model_points(spec, truth)
    P3 = {model.feature_id("A", pn, ft): X for (pn, ft), X in pts_m.items()}

    res = model.fit_model_to_points(spec, P3, n_starts=4)
    assert res.warnings, "Expected warning when sz is unconstrained"
    assert not np.isfinite(res.sd["sz"]) or res.sd["sz"] > 10.0
    assert abs(res.dims["sx"] - 140.0) < 0.5
    assert abs(res.dims["sy"] - 90.0) < 0.5


def test_cylinder_primitive_attach_and_edges():
    spec = model.load_model_spec(
        {
            "name": "box_and_cyl",
            "dims": {"w": None, "d": None, "h": None, "cyl_d": None, "cyl_h": None},
            "guess": {"w": 180.0, "d": 120.0, "h": 90.0, "cyl_d": 60.0, "cyl_h": 110.0},
            "primitives": {
                "base": {"type": "box", "size": ["w", "d", "h"]},
                "col": {
                    "type": "cylinder",
                    "size": ["cyl_d", "cyl_h"],
                    "attach": {"to": "base", "parent_face": "f+z", "self_face": "f-z"},
                },
            },
            "instances": ["A"],
            "features": [
                ["base", "c---"],
                ["base", "c+++"],
                ["col", "r+x+z"],
                ["col", "r-x+z"],
                ["col", "r+y-z"],
                ["col", "f+z"],
            ],
        }
    )
    dims = {"w": 200.0, "d": 140.0, "h": 100.0, "cyl_d": 80.0, "cyl_h": 120.0}
    pts = model.model_points(spec, dims)
    # base top face is at z = +50; cylinder height 120 -> cylinder top f+z at z = 170
    assert np.allclose(pts[("col", "f+z")], [0.0, 0.0, 170.0], atol=1e-9)
    assert np.allclose(pts[("col", "r+x+z")], [40.0, 0.0, 170.0], atol=1e-9)
    edges = model.model_edges(spec, dims)
    assert len(edges) == 16  # 12 box edges + 4 cylinder meridians
    assert "RIM point" in model.feature_label(spec, "A", "col", "r+x+z")


def test_unsupported_primitive_raises_honest_error():
    bad = {
        "name": "torus_obj",
        "dims": {"d": 50.0, "h": 100.0},
        "primitives": {"c": {"type": "torus", "size": ["d", "d", "h"]}},
    }
    raised = False
    try:
        model.load_model_spec(bad)
    except NotImplementedError:
        raised = True
    assert raised


def test_model_points_and_edges_pose_shapes():
    spec = model.load_model_spec(
        {
            "name": "box",
            "dims": {"w": 100.0, "d": 80.0, "h": 60.0},
            "primitives": {"b": {"type": "box", "size": ["w", "d", "h"]}},
            "instances": ["A"],
            "features": [["b", "c---"], ["b", "c+++"]],
        }
    )
    dims = spec.initial_dims()
    rvec = np.array([0.2, -0.35, 0.5], dtype=float)
    R = cv2.Rodrigues(rvec)[0]
    t = np.array([10.0, -25.0, 300.0], dtype=float)

    pts_mat = model.model_points(spec, dims, pose=(R, t))
    pts_rvec = model.model_points(spec, dims, pose=(rvec, t))
    for k in pts_mat:
        assert np.allclose(pts_mat[k], pts_rvec[k], atol=1e-9)

    ed_mat = model.model_edges(spec, dims, pose=(R, t))
    ed_rvec = model.model_edges(spec, dims, pose=(rvec, t))
    for k in ed_mat:
        assert np.allclose(ed_mat[k][0], ed_rvec[k][0], atol=1e-9)
        assert np.allclose(ed_mat[k][1], ed_rvec[k][1], atol=1e-9)

    bad_raised = False
    try:
        model.model_points(spec, dims, pose=(np.eye(2), t))
    except model.ModelError:
        bad_raised = True
    assert bad_raised
