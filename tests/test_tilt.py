"""Single-axis rotation (twirl): a cylinder tilted about a hinge on a box, seen by its outline."""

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

# the cylinder radius is the only stated size (a datasheet diameter): it sets the scale.
TRUTH = {"bw": 240.0, "bh": 70.0, "bd": 160.0, "cr": 38.0, "ch": 170.0}


def _spec_dict(*, known_bw: bool = False) -> dict:
    return {
        "name": "arm",
        "dims": {"bw": TRUTH["bw"] if known_bw else None, "bh": None, "bd": None, "cr": TRUTH["cr"], "ch": None},
        "guess": {"bw": 200.0, "bh": 90.0, "bd": 190.0, "ch": 140.0},
        "angles": {"tilt": {"guess": 0.0, "min": -75.0, "max": 75.0}},
        "primitives": {
            "base": {"type": "box", "size": ["bw", "bh", "bd"]},
            "arm": {
                "type": "cylinder",
                "params": {"radius": "cr", "height": "ch"},
                "attach": {"to": "base", "parent_face": "f+y", "self_face": "f-y"},
                "rotate": {"axis": "z", "angle": "tilt", "pivot": "f-y"},
            },
        },
        "instances": ["A"],
        "features": [],
    }


def _build(seed: int, tilt: float, n_cameras: int = 6, noise_px: float = 0.8, spec_extra: dict | None = None, sides: bool = False):
    spec = model.load_model_spec({**_spec_dict(), **(spec_extra or {})})
    truth = {**spec.initial_dims(), **TRUTH, "tilt": tilt}
    ed = {model.feature_id("A", pn, ek): seg for (pn, ek), seg in model.model_edges(spec, truth).items()}
    tip = model.model_round_limbs(spec, truth)[("arm", "limb")]
    cloud = np.vstack([np.array([s[0] for s in ed.values()]), tip["centre"] + tip["up"] * tip["height"]])
    cams = synthetic.make_random_cameras(cloud, n_cameras=n_cameras, seed=seed, focal_range=(1500.0, 2600.0), pp_frac=0.03)
    tris = synthetic.scene_triangles(spec, truth)
    obs = synthetic.observe_scene(cams, {}, ed, noise_px=noise_px, seed=seed + 1, occluders=tris)
    rng = np.random.default_rng(seed + 2)
    n_limb = 0
    for pn, limb in model.model_round_limbs(spec, truth).items():
        for cam in cams:
            if sides:  # the two straight sides, not the end rims
                for sf, pick in zip(model.SIDE_FEATURES, synthetic.round_side_clicks(
                        cam, limb, rng, noise_px, synthetic.scene_triangles(spec, truth, exclude=(pn[0],)))):
                    if pick is not None:
                        obs[cam.name]["edges"][model.feature_id("A", pn[0], sf)] = {
                            "visible": True, "pending": False, "points": [{"x": float(a), "y": float(b)} for a, b in pick]}
                        n_limb += 1
                continue
            uv, z = synthetic.project_points(cam, model.round_outline_points(limb, 128))
            if np.any(z <= 1.0):
                continue
            hull = ConvexHull(uv)
            pick, zp = synthetic.outline_clicks(uv[hull.vertices], 10, z[hull.vertices])
            keep = synthetic.visible_clicks(cam, pick, synthetic.scene_triangles(spec, truth, exclude=(pn[0],)), zp)
            pick = pick[keep]
            if len(pick) < 5:
                continue
            pick = pick + rng.normal(0.0, noise_px, size=pick.shape)
            if np.any(pick < 0) or np.any(pick[:, 0] >= cam.width) or np.any(pick[:, 1] >= cam.height):
                continue
            lid = model.feature_id("A", pn[0], model.LIMB_FEATURE)
            obs[cam.name]["edges"][lid] = {"visible": True, "pending": False, "points": [{"x": float(a), "y": float(b)} for a, b in pick]}
            n_limb += 1
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="a") for c in cams]
    return spec, truth, mfs, n_limb


def test_rotate_moves_a_part_about_its_hinge_and_children_follow():
    d = {"r": 20.0, "h": 100.0, "w": 60.0}
    spec = model.load_model_spec({
        "name": "m", "dims": d,
        "angles": {"tilt": {"guess": 0.0, "min": -60.0, "max": 60.0}, "fixed": 10.0},
        "primitives": {
            "base": {"type": "box", "size": ["w", "w", "w"]},
            "arm": {"type": "cylinder", "params": {"radius": "r", "height": "h"},
                    "attach": {"to": "base", "parent_face": "f+y", "self_face": "f-y"},
                    "rotate": {"axis": "z", "angle": "tilt", "pivot": "f-y"}},
            "cap": {"type": "box", "size": ["r", "r", "r"],
                    "attach": {"to": "arm", "parent_face": "f+y", "self_face": "f-y"}},
        },
        "instances": ["M"], "features": [],
    })
    assert spec.free_angles() == ["tilt"] and spec.angle_defaults() == {"tilt": 0.0, "fixed": 10.0}
    f0 = model.primitive_frames(spec, {**d, "tilt": 0.0})
    assert np.allclose(f0["arm"][1], [0.0, 80.0, 0.0])
    f30 = model.primitive_frames(spec, {**d, "tilt": 30.0})
    R, t = f30["arm"]
    assert np.allclose(R @ [0.0, 1.0, 0.0], [-0.5, math.sqrt(3) / 2, 0.0], atol=1e-12)  # axis tilted 30 deg about z
    assert np.allclose(t, [0.0, 30.0, 0.0] + R @ [0.0, 50.0, 0.0], atol=1e-9)  # the hinge point stays put
    # a child attached to the tilted arm rides on its top face
    assert np.allclose(f30["cap"][1], t + R @ [0.0, 50.0 + 10.0, 0.0], atol=1e-9)
    # without a value the angle symbol falls back to its guess
    assert np.allclose(model.primitive_frames(spec, d)["arm"][1], [0.0, 80.0, 0.0])
    # the round outline follows the rotation
    assert np.allclose(model.model_round_limbs(spec, {**d, "tilt": 30.0})[("arm", "limb")]["up"], R @ [0.0, 1.0, 0.0])


def test_rotate_and_angle_specs_are_validated():
    base = _spec_dict()
    for bad, msg in (
        ({"angles": {"bw": 5.0}}, "same name"),
        ({"angles": {"tilt": {"guess": 90.0, "min": -75.0, "max": 75.0}}}, "min <= guess"),
        ({"angles": {"tilt": {"prior_sd": -1.0}}}, "prior_sd"),
    ):
        try:
            model.load_model_spec({**base, **bad})
            raise AssertionError(f"accepted {bad}")
        except model.ModelError as exc:
            assert msg in str(exc), (msg, exc)
    prims = {k: dict(v) for k, v in base["primitives"].items()}
    prims["arm"]["rotate"] = {"axis": "z", "angle": "nope", "pivot": "f-y"}
    try:
        model.load_model_spec({**base, "primitives": prims})
        raise AssertionError("unknown angle accepted")
    except model.ModelError as exc:
        assert "unknown angle" in str(exc)
    prims["arm"]["rotate"] = {"axis": "w", "angle": 5.0}
    try:
        model.load_model_spec({**base, "primitives": prims})
        raise AssertionError("bad axis accepted")
    except model.ModelError:
        pass


def _tilt_problems(res, truth, tilt_tol_deg=1.0, max_sigmas=4.0):
    """Calibration rule for the tilt: within the stated tolerance and ``max_sigmas`` sd, or flagged."""
    err, sd = abs(res.dims["tilt"] - truth["tilt"]), res.sd.get("tilt", math.inf)
    flagged = math.isinf(sd) or sd > bundle.ANGLE_WEAK_SD_DEG
    if flagged:
        return []
    return [] if (err < tilt_tol_deg and err < max_sigmas * sd + 0.05) else [("tilt", err, sd)]


def test_tilted_cylinder_and_box_are_recovered_from_scratch_with_scale_from_the_diameter():
    for tilt in (0.0, 12.0, 28.0):
        spec, truth, mfs, n_limb = _build(41, tilt)
        assert n_limb >= 4
        res = bundle.solve_model_bundle(spec, mfs, fix_instance_poses=True)
        syms = spec.free_symbols()  # bw, bh, bd, ch: the box edge lengths are held-out checks of the scale
        assert not synthetic.calibration_problems(res, truth, syms), (tilt, synthetic.calibration_problems(res, truth, syms))
        assert not _tilt_problems(res, truth), (tilt, res.dims["tilt"], res.sd.get("tilt"))
        assert res.sd["tilt"] < 2.0, (tilt, res.sd["tilt"])  # determined, not merely flagged
        for s in ("bw", "bd"):  # the held-out box edges
            assert abs(res.dims[s] - truth[s]) < 0.03 * truth[s] + 1.0, (tilt, s, res.dims[s], truth[s])


def test_tilt_seen_only_by_an_outline_in_one_photograph_is_not_determined():
    spec, truth, mfs, _ = _build(41, 25.0, n_cameras=1)
    mf = mfs[0]
    for k in [k for k in mf.edges if "limb" not in k]:
        del mf.edges[k]  # an outline alone cannot tell a tilt from a different camera
    ed = {model.feature_id("A", pn, ek): seg for (pn, ek), seg in model.model_edges(spec, truth).items()}
    tip = model.model_round_limbs(spec, truth)[("arm", "limb")]
    cloud = np.vstack([np.array([s[0] for s in ed.values()]), tip["centre"] + tip["up"] * tip["height"]])
    c = synthetic.make_random_cameras(cloud, n_cameras=1, seed=41, focal_range=(1500.0, 2600.0), pp_frac=0.03)[0]
    seed = {c.name: bundle.CameraResult(
        photo_id=c.name, width=c.width, height=c.height, rvec=c.rvec, t=c.t, f_px=c.f_px, f_start_px=c.f_px,
        pp_offset=c.pp_offset, rms_px2000=0.0, n_obs=0, from_reference=False)}
    res = bundle.solve_model_bundle(spec, mfs, initial_cameras=seed, fix_instance_poses=True)
    assert math.isinf(res.sd["tilt"]) or res.sd["tilt"] > bundle.ANGLE_WEAK_SD_DEG, res.sd
    assert any("tilt" in w and ("NOT determined" in w or "weakly determined" in w) for w in res.warnings), res.warnings


def _known(bw_expected: float = TRUTH["bw"]) -> dict:
    return {
        "dims": {"bw": None, "bh": None, "bd": None, "cr": None, "ch": None},
        "known": {
            "cr": {"value": TRUTH["cr"], "tol": 0.5, "source": "datasheet", "role": "anchor"},
            "bw": {"value": bw_expected, "tol": 4.0, "source": "drawing", "role": "check"},
        },
    }


def test_stated_diameter_anchors_the_scale_and_a_box_edge_is_a_held_out_check():
    spec, truth, mfs, _ = _build(41, 20.0, spec_extra=_known())
    assert spec.known["cr"].role == "anchor" and spec.dims["cr"] == TRUTH["cr"]  # fixed, no longer solved
    assert "cr" not in spec.free_symbols() and "bw" in spec.free_symbols()
    res = bundle.solve_model_bundle(spec, mfs, fix_instance_poses=True)
    assert len(res.checks) == 1 and res.checks[0]["symbol"] == "bw"
    chk = res.checks[0]
    assert chk["source"] == "drawing" and chk["passed"], chk
    assert abs(chk["measured"] - TRUTH["bw"]) < 4.0 and math.isfinite(chk["sd"])
    assert not any("FAILED" in w for w in res.warnings)
    assert not _tilt_problems(res, truth)
    # the same photographs against a wrong stated size: the check fails and says so
    spec2, _, mfs2, _ = _build(41, 20.0, spec_extra=_known(bw_expected=300.0))
    res2 = bundle.solve_model_bundle(spec2, mfs2, fix_instance_poses=True)
    assert not res2.checks[0]["passed"] and any("Check 'bw' FAILED" in w for w in res2.warnings), res2.warnings


def test_a_size_cannot_anchor_and_check_at_once():
    base = _spec_dict()
    for extra, msg in (
        ({"dims": {**base["dims"], "bw": 240.0}, "known": {"bw": {"value": 240.0, "role": "check"}}}, "cannot also be a held-out check"),
        ({"known": {"cr": {"value": 50.0, "role": "anchor"}}}, "anchored at 50"),
        ({"known": {"nope": {"value": 5.0}}}, "unknown dimension"),
        ({"known": {"bw": {"value": 5.0, "role": "maybe"}}}, "role"),
        ({"known": {"bw": {"value": -5.0, "role": "check"}}}, "positive"),
    ):
        try:
            model.load_model_spec({**base, **extra})
            raise AssertionError(f"accepted {extra}")
        except model.ModelError as exc:
            assert msg in str(exc), (msg, exc)


def test_rotation_angles_and_known_sizes_survive_the_json_round_trip():
    from dioptrice.ui.server import _spec_to_dict

    d = _spec_dict()
    d["dims"] = _known()["dims"]
    d["known"] = _known()["known"]
    d["primitives"]["arm"]["place"] = {"to": "base", "rotated_bbox": True, "x": ["CTR", "CTR"], "y": ["MIN", "MAX"]}
    del d["primitives"]["arm"]["attach"]
    spec = model.load_model_spec(d)
    again = model.load_model_spec(_spec_to_dict(spec))
    assert again.angles == spec.angles and again.known == spec.known
    assert again.primitives["arm"].rotate == spec.primitives["arm"].rotate
    assert again.primitives["arm"].place.rotated_bbox
    f1, f2 = model.primitive_frames(spec, {**spec.initial_dims(), "tilt": 17.0}), model.primitive_frames(again, {**again.initial_dims(), "tilt": 17.0})
    assert np.allclose(f1["arm"][0], f2["arm"][0]) and np.allclose(f1["arm"][1], f2["arm"][1])


def test_tilt_and_radius_come_from_straight_sides_but_a_free_end_length_does_not():
    """Two parallel sides say nothing about where a free cylinder ends: its length must be reported as not determined."""
    for tilt in (0.0, 25.0):
        spec, truth, mfs, n_marks = _build(41, tilt, sides=True)
        assert n_marks >= 6
        res = bundle.solve_model_bundle(spec, mfs, fix_instance_poses=True)
        assert not _tilt_problems(res, truth) and res.sd["tilt"] < 2.0, (tilt, res.dims["tilt"], res.sd["tilt"])
        assert not synthetic.calibration_problems(res, truth, ["bw", "bd", "bh"]), tilt
        assert not math.isfinite(res.sd["ch"]) or res.sd["ch"] > 0.25 * res.dims["ch"], res.sd  # flagged, not claimed
        assert any("'ch'" in w and "NOT determined" in w for w in res.warnings), res.warnings


if __name__ == "__main__":
    import time
    for tilt in (0.0, 25.0):
        t0 = time.time()
        spec, truth, mfs, n_limb = _build(41, tilt)
        res = bundle.solve_model_bundle(spec, mfs)
        print(f"tilt {tilt}: limbs {n_limb}, solved {({k: round(v, 2) for k, v in res.dims.items()})}")
        print("  sd", {k: round(v, 3) for k, v in res.sd.items()}, "warn", res.warnings[:3], f"{time.time()-t0:.0f}s")
