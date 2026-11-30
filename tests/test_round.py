"""Upright cylinders and cones observed through their outline (horizon) points."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import synthetic  # noqa: E402
from dioptrice import bundle, marks, model  # noqa: E402

TRUTH = {"bw": 260.0, "bh": 90.0, "bd": 200.0, "cr": 55.0, "ch": 140.0, "kh": 75.0}


def _spec_dict(guess_factor: float = 1.15) -> dict:
    top = {"x": ["CTR", "CTR"], "y": ["MIN", "MAX"], "z": ["CTR", "CTR"]}
    return {
        "name": "silo",
        "dims": {k: (v if k == "bh" else None) for k, v in TRUTH.items()},  # bh anchors the scale
        "guess": {k: v * guess_factor for k, v in TRUTH.items() if k != "bh"},
        "primitives": {
            "base": {"type": "box", "size": ["bw", "bh", "bd"]},
            "tank": {"type": "cylinder", "params": {"radius": "cr", "height": "ch"}, "place": {"to": "base", **top}},
            "roof": {
                "type": "cone",
                "params": {"radius": "cr", "top_radius": 0.0, "height": "kh"},
                "place": {"to": "tank", **top},
            },
        },
        "instances": ["S"],
        "features": [],
    }


def test_round_solids_parse_extents_faces_and_reject_edge_features():
    spec = model.load_model_spec(_spec_dict())
    d = {**spec.initial_dims(), **TRUTH}
    assert np.allclose(model.primitive_size(spec, d, "tank"), [110.0, 140.0, 110.0])
    assert np.allclose(model.primitive_size(spec, d, "roof"), [110.0, 75.0, 110.0])
    fr = model.primitive_frames(spec, d)
    assert np.allclose(fr["tank"][1], [0.0, 45.0 + 70.0, 0.0])  # on top of the base
    assert np.allclose(fr["roof"][1], [0.0, 45.0 + 140.0 + 37.5, 0.0])  # on top of the tank
    assert not [k for k in model.model_edges(spec, d) if k[0] in ("tank", "roof")]
    assert model.primitive_faces(spec, d, "tank") and model.primitive_faces(spec, d, "roof")
    limbs = model.model_round_limbs(spec, d)
    assert sorted(k[0] for k in limbs) == ["roof", "tank"]
    assert limbs[("roof", "limb")]["r1"] == 0.0 and limbs[("tank", "limb")]["r0"] == 55.0
    assert "OUTLINE" in model.feature_label(spec, "S", "tank", "limb")
    bad = _spec_dict()
    bad["features"] = [["tank", "r+x+z"]]
    try:
        model.load_model_spec(bad)
    except model.ModelError:
        pass
    else:
        raise AssertionError("rim feature on an upright cylinder must be rejected")


def _camera(centre, target, f=1800.0, size=(2400, 1800)):
    z = (target - centre) / np.linalg.norm(target - centre)
    x = np.cross(z, [0.0, -1.0, 0.0])  # image down is world -y
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ centre, f, size[0] / 2.0, size[1] / 2.0


def test_round_outline_residual_is_zero_on_the_silhouette_and_signed_off_it():
    spec = model.load_model_spec(_spec_dict())
    d = {**spec.initial_dims(), **TRUTH}
    for name, view in (("tank", [300.0, 260.0, 420.0]), ("roof", [-350.0, 90.0, 380.0])):
        limb = model.model_round_limbs(spec, d)[(name, "limb")]
        R, t, f, cx, cy = _camera(np.array(view), limb["centre"])
        P = model.round_outline_points(limb, 128)
        Xc = P @ R.T + t
        uv = np.column_stack([f * Xc[:, 0] / Xc[:, 2] + cx, f * Xc[:, 1] / Xc[:, 2] + cy])
        hull = ConvexHull(uv)
        edge_pts = uv[hull.vertices][::7]
        r = bundle.round_limb_residuals(R, t, f, cx, cy, limb, edge_pts, n=128)
        assert np.max(np.abs(r)) < 1e-6, (name, r)
        centre_px = uv.mean(axis=0)
        away = (edge_pts - centre_px) / np.linalg.norm(edge_pts - centre_px, axis=1, keepdims=True)
        out = bundle.round_limb_residuals(R, t, f, cx, cy, limb, edge_pts + 5.0 * away, n=128)
        ins = bundle.round_limb_residuals(R, t, f, cx, cy, limb, edge_pts - 5.0 * away, n=128)
        assert np.all(out > 3.0) and np.all(ins < -3.0), (name, out, ins)
    # a camera inside the solid is penalised, not NaN
    inside = bundle.round_limb_residuals(np.eye(3), -limb["centre"], 1000.0, 0.0, 0.0, limb, np.zeros((1, 2)))
    assert inside[0] >= 1e3


def _build(seed: int, n_cameras: int = 6, noise_px: float = 0.8, with_limbs: bool = True):
    spec = model.load_model_spec(_spec_dict())
    truth = {**spec.initial_dims(), **TRUTH}
    ed = {model.feature_id("S", pn, ek): seg for (pn, ek), seg in model.model_edges(spec, truth).items()}
    cloud = np.vstack([np.array([s[0] for s in ed.values()]), [[0.0, 45.0 + 140.0 + 75.0, 0.0]]])
    cams = synthetic.make_random_cameras(cloud, n_cameras=n_cameras, seed=seed, focal_range=(1500.0, 2600.0), pp_frac=0.03)
    obs = synthetic.observe_scene(
        cams, {}, ed, noise_px=noise_px, seed=seed + 1, occluders=synthetic.scene_triangles(spec, truth)
    )  # only visible edge parts
    rng = np.random.default_rng(seed + 2)
    n_limb = 0
    if with_limbs:
        for pn, limb in model.model_round_limbs(spec, truth).items():
            for cam in cams:
                P = model.round_outline_points(limb, 128)
                uv, z = synthetic.project_points(cam, P)
                if np.any(z <= 1.0):
                    continue
                hull = ConvexHull(uv)
                v = uv[hull.vertices]
                pick, zp = synthetic.outline_clicks(v, 10, z[hull.vertices])
                # clicks hidden behind another solid cannot be made (a solid does not hide its own outline)
                keep = synthetic.visible_clicks(cam, pick, synthetic.scene_triangles(spec, truth, exclude=(pn[0],)), zp)
                pick = pick[keep]
                if len(pick) < 5:
                    continue
                pick = pick + rng.normal(0.0, noise_px, size=pick.shape)
                if np.any(pick[:, 0] < 0) or np.any(pick[:, 0] >= cam.width) or np.any(pick[:, 1] < 0) or np.any(pick[:, 1] >= cam.height):
                    continue
                lid = model.feature_id("S", pn[0], model.LIMB_FEATURE)
                obs[cam.name]["edges"][lid] = {
                    "visible": True, "pending": False, "points": [{"x": float(a), "y": float(b)} for a, b in pick]
                }
                n_limb += 1
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="s") for c in cams]
    return spec, truth, mfs, n_limb


def test_cylinder_and_cone_dimensions_are_recovered_from_outline_points_only():
    spec, truth, mfs, n_limb = _build(31)
    assert n_limb >= 8
    res = bundle.solve_model_bundle(spec, mfs)
    assert res.limb_rms_px2000 is not None and res.limb_rms_px2000 < 3.0
    syms = spec.free_symbols()
    assert not synthetic.calibration_problems(res, truth, syms), synthetic.calibration_problems(res, truth, syms)
    for sym in ("cr", "ch", "kh"):  # the outline-only solids must be determined, not merely flagged
        assert sym not in synthetic.flagged_symbols(res, [sym]), sym
        assert abs(res.dims[sym] - truth[sym]) < 0.04 * truth[sym] + 2.0, (sym, res.dims[sym], truth[sym])


def test_round_solid_without_outline_marks_is_reported_undetermined():
    spec, truth, mfs, _ = _build(31, with_limbs=False)
    res = bundle.solve_model_bundle(spec, mfs)
    assert math.isinf(res.sd["kh"]) and any("kh" in w and "NOT determined" in w for w in res.warnings)
