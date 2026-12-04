"""Models seen only by outlines: automatic start of instance poses, staged lengths, bounds."""

from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import synthetic  # noqa: E402
from dioptrice import bundle, marks, model  # noqa: E402

RADIUS, LENGTH = 14.0, 103.0
N_CYL = 6


def _spec_dict(length_guess: float = 140.0, check_expected: float = LENGTH) -> dict:
    return {
        "name": "rig",
        "dims": {"r": None, "h": None},
        "guess": {"h": length_guess},
        "known": {
            "r": {"value": RADIUS, "tol": 0.2, "source": "datasheet", "role": "anchor"},
            "h": {"value": check_expected, "tol": 3.0, "source": "drawing", "role": "check"},
        },
        "primitives": {"c": {"type": "cylinder", "params": {"radius": "r", "height": "h"}}},
        "instances": [f"C{i + 1}" for i in range(N_CYL)],
        "features": [],
    }


def _truth_poses(seed: int):
    """Six cylinders at random positions and tilts within about 300 mm of each other."""
    rng = np.random.default_rng(seed)
    poses = {}
    for i in range(N_CYL):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = model.rot_between(np.array([0.0, 1.0, 0.0]), axis) @ cv2.Rodrigues(np.array([0.0, rng.uniform(0, 6.28), 0.0]))[0]
        poses[f"C{i + 1}"] = (R, rng.uniform(-150.0, 150.0, size=3))
    return poses


def _build(seed: int, n_cameras: int = 3, noise_px: float = 2.0, n_clicks: int = 24, size=(6000, 4000), marks_kind: str = "outline"):
    spec = model.load_model_spec(_spec_dict())
    dims = {**spec.initial_dims(), "r": RADIUS, "h": LENGTH}
    poses = _truth_poses(seed)
    limbs = {ins: model.model_round_limbs(spec, dims, pose=poses[ins])[("c", model.LIMB_FEATURE)] for ins in poses}
    cloud = np.vstack([lm["centre"] for lm in limbs.values()])
    cams = synthetic.make_random_cameras(cloud, n_cameras=n_cameras, seed=seed + 5, focal_range=(5000.0, 8000.0), image_size=size, pp_frac=0.02)
    # occluders: every cylinder's faces, in the world frame
    local = synthetic.scene_triangles(spec, dims)
    per_inst = {ins: local @ poses[ins][0].T + poses[ins][1] for ins in poses}
    rng = np.random.default_rng(seed + 9)
    obs = {c.name: {"width": c.width, "height": c.height, "points": {}, "edges": {}} for c in cams}
    for ins, lm in limbs.items():
        others = np.concatenate([tr for k, tr in per_inst.items() if k != ins])
        for cam in cams:
            if marks_kind in ("sides", "full"):
                for sf, pick in zip(model.SIDE_FEATURES, synthetic.round_side_clicks(cam, lm, rng, noise_px, others)):
                    if pick is not None:
                        obs[cam.name]["edges"][model.feature_id(ins, "c", sf)] = {
                            "visible": True, "pending": False, "points": [{"x": float(a), "y": float(b)} for a, b in pick]}
                if marks_kind == "full":  # plus the two end-face centres and one rim point on each end
                    for feat, xy in synthetic.round_end_clicks(cam, lm, rng, noise_px, others).items():
                        if xy is not None:
                            obs[cam.name]["points"][model.feature_id(ins, "c", feat)] = {
                                "x": float(xy[0]), "y": float(xy[1]), "visible": True, "pending": False}
                continue
            uv, z = synthetic.project_points(cam, model.round_outline_points(lm, 128))
            if np.any(z <= 1.0):
                continue
            hull = ConvexHull(uv)
            pick, zp = synthetic.outline_clicks(uv[hull.vertices], n_clicks, z[hull.vertices])
            pick = pick[synthetic.visible_clicks(cam, pick, others, zp)]  # hidden clicks cannot be made
            if len(pick) < 5:
                continue
            pick = pick + rng.normal(0.0, noise_px, size=pick.shape)
            if np.any(pick[:, 0] < 0) or np.any(pick[:, 0] >= cam.width) or np.any(pick[:, 1] < 0) or np.any(pick[:, 1] >= cam.height):
                continue
            obs[cam.name]["edges"][model.feature_id(ins, "c", model.LIMB_FEATURE)] = {
                "visible": True, "pending": False, "points": [{"x": float(a), "y": float(b)} for a, b in pick]}
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="rig") for c in cams]
    return spec, dims, poses, cams, mfs


def _camera_seeds(cams, rot_deg: float = 1.0, trans_frac: float = 0.01, seed: int = 0, f_frac: float = 0.02):
    rng = np.random.default_rng(seed)
    out = {}
    for c in cams:
        dR = cv2.Rodrigues(rng.normal(size=3) * math.radians(rot_deg) / math.sqrt(3))[0]
        rv = cv2.Rodrigues(dR @ c.R)[0].ravel()
        t = np.asarray(c.t) * (1.0 + trans_frac * rng.normal()) + rng.normal(size=3) * trans_frac * np.linalg.norm(c.t) * 0.3
        out[c.name] = bundle.CameraResult(photo_id=c.name, width=c.width, height=c.height, rvec=rv, t=t, f_px=c.f_px * (1.0 + f_frac * rng.normal()),
                                          f_start_px=c.f_px, pp_offset=c.pp_offset, rms_px2000=0.0, n_obs=0, from_reference=False)
    return out


def _geometry_errors(res, poses):
    """Gauge-free pose errors: the world frame is not fixed here (no reference), so compare the pairwise
    distances between cylinder centres (mm) and the pairwise angles between their axes (degrees)."""
    spec = model.load_model_spec(_spec_dict())
    base = {**spec.initial_dims(), "r": RADIUS}

    def limbs(pose_of, h):
        return {ins: model.model_round_limbs(spec, {**base, "h": h}, pose=pose_of(ins))[("c", model.LIMB_FEATURE)] for ins in poses}

    sol, tru = limbs(lambda i: res.poses[i], res.dims["h"]), limbs(lambda i: poses[i], LENGTH)
    names = sorted(poses)
    d_err, a_err = [], []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ia, ib = names[a], names[b]
            d_err.append(abs(np.linalg.norm(sol[ia]["centre"] - sol[ib]["centre"]) - np.linalg.norm(tru[ia]["centre"] - tru[ib]["centre"])))
            ang = lambda L: math.degrees(math.acos(min(1.0, abs(float(L[ia]["up"] @ L[ib]["up"])))))
            a_err.append(abs(ang(sol) - ang(tru)))
    return max(d_err), max(a_err)


_CACHE: dict = {}


def _no_start_solve():
    """Six cylinders, three photographs, cameras 1 degree / 1 percent off, no start poses (cached)."""
    if "r" not in _CACHE:
        spec, dims, poses, cams, mfs = _build(7)
        res = bundle.solve_model_bundle(spec, mfs, initial_cameras=_camera_seeds(cams))
        _CACHE["r"] = (spec, dims, poses, cams, mfs, res)
    return _CACHE["r"]


def test_six_cylinders_from_three_photographs_start_without_any_start_poses():
    spec, dims, poses, cams, mfs, res = _no_start_solve()
    assert res.limb_rms_px2000 is not None and res.limb_rms_px2000 < 1.5, res.limb_rms_px2000
    assert not synthetic.calibration_problems(res, {"h": LENGTH}, ["h"], rel_tol=0.03, abs_tol=2.0)
    assert abs(res.dims["h"] - LENGTH) < 0.03 * LENGTH and res.sd["h"] < 2.0, (res.dims["h"], res.sd["h"])
    chk = res.checks[0]
    assert chk["symbol"] == "h" and chk["passed"], chk  # the stated length matches: the held-out check passes
    d_err, a_err = _geometry_errors(res, poses)
    assert d_err < 4.0 and a_err < 2.0, (d_err, a_err)  # centre spacing within 4 mm, axis angles within 2 degrees
    assert any("seeded from their outlines" in n for n in res.notes) and any("two stages" in n for n in res.notes)
    assert any("not observable" in n and "C1" in n for n in res.notes)  # the roll is stated, not hidden


def test_a_wrong_stated_length_fails_its_held_out_check():
    spec, dims, poses, cams, mfs, res = _no_start_solve()
    bad = model.load_model_spec(_spec_dict(check_expected=LENGTH + 9.0))
    r2 = bundle.solve_model_bundle(bad, mfs, initial_cameras=res.cameras, initial_poses=res.poses, initial_dims={**bad.initial_dims(), "h": res.dims["h"]})
    assert abs(r2.dims["h"] - LENGTH) < 3.0
    assert not r2.checks[0]["passed"] and any("Check 'h' FAILED" in w for w in r2.warnings), r2.warnings


def test_start_poses_forty_millimetres_and_four_degrees_off_converge_with_a_free_length():
    spec, dims, poses, cams, mfs = _build(7)
    rng = np.random.default_rng(3)
    off = {}
    for ins, (R, t) in poses.items():
        d_ang = rng.normal(size=3)
        d_ang *= math.radians(4.0) / np.linalg.norm(d_ang)
        d_t = rng.normal(size=3)
        d_t *= 40.0 / np.linalg.norm(d_t)
        off[ins] = (cv2.Rodrigues(d_ang)[0] @ R, t + d_t)
    res = bundle.solve_model_bundle(spec, mfs, initial_cameras=_camera_seeds(cams), initial_poses=off)
    assert res.limb_rms_px2000 < 1.5, res.limb_rms_px2000
    assert abs(res.dims["h"] - LENGTH) < 0.03 * LENGTH and res.checks[0]["passed"], (res.dims["h"], res.checks)
    d_err, a_err = _geometry_errors(res, poses)
    assert d_err < 4.0 and a_err < 2.0, (d_err, a_err)
    assert any("two stages" in n for n in res.notes)


def test_a_stalled_length_is_bounded_and_flagged_not_reported_as_a_result():
    spec, dims, poses, cams, mfs = _build(7)
    far = model.load_model_spec(_spec_dict(length_guess=400.0))  # truth 103: outside start/1.3 .. start*1.3
    res = bundle.solve_model_bundle(
        far, mfs, initial_cameras=_camera_seeds(cams), initial_poses=poses,
        options=bundle.BundleOptions(length_bound_factor=1.3, staged_lengths=False),
    )
    assert 400.0 / 1.3 - 1.0 <= res.dims["h"] <= 400.0 * 1.3 + 1.0, res.dims["h"]  # never wanders off to a huge value
    assert any("ended at its bound" in w and "'h'" in w for w in res.warnings), res.warnings
    assert not res.checks[0]["passed"]  # and the held-out check says so too


def test_outline_only_model_without_cameras_says_what_it_needs():
    spec, dims, poses, cams, mfs = _build(7)
    try:
        bundle.solve_model_bundle(spec, mfs)
        raise AssertionError("expected BundleError")
    except bundle.BundleError as exc:
        assert "initial_cameras" in str(exc) and "outline" in str(exc), exc


def test_cameras_five_degrees_and_five_percent_off_still_converge_by_reseeding_the_bad_instance():
    """Scene 11 at 5 deg / 5 percent / 5 percent focal: the first fit leaves one cylinder in a wrong minimum
    (outline rms 4.5 px, axis 30 degrees off, previously with no warning); it is re-seeded from the refined
    cameras and fits like the others."""
    spec, dims, poses, cams, mfs = _build(11)
    seeds = _camera_seeds(cams, rot_deg=5.0, trans_frac=0.05, f_frac=0.05, seed=11)
    res = bundle.solve_model_bundle(spec, mfs, initial_cameras=seeds)
    assert any("Re-seeded" in n for n in res.notes), res.notes
    assert res.limb_rms_px2000 < 1.5, res.limb_rms_px2000
    d_err, a_err = _geometry_errors(res, poses)
    assert d_err < 4.0 and a_err < 2.0, (d_err, a_err)
    assert abs(res.dims["h"] - LENGTH) < 0.03 * LENGTH and res.checks[0]["passed"]
    assert not any("poor" in w for w in res.warnings), res.warnings
    # the calibration rule: whenever a solve of this kind ends badly it must say so
    again = bundle.solve_model_bundle(spec, mfs, initial_cameras=seeds, options=bundle.BundleOptions(reseed_rounds=0))
    if again.limb_rms_px2000 > 3.0:
        assert any("outline fit is poor" in w for w in again.warnings), again.warnings


def test_six_cylinders_marked_by_their_straight_sides_get_axes_but_not_lengths():
    """The two parallel sides fix each axis and (with the stated radius) its position across the view, not
    where the cylinder ends: the length must come out not determined and its held-out check not informative."""
    spec, dims, poses, cams, mfs = _build(7, marks_kind="sides")
    assert all(any(k.endswith(("_side1", "_side2")) for k in mf.edges) for mf in mfs)
    res = bundle.solve_model_bundle(spec, mfs, initial_cameras=_camera_seeds(cams))
    assert res.limb_rms_px2000 < 1.5, res.limb_rms_px2000
    d_err, a_err = _geometry_errors(res, poses)
    assert a_err < 2.0, a_err  # pairwise angles between the six axes
    assert not math.isfinite(res.sd["h"]) or res.sd["h"] > 0.25 * res.dims["h"], res.sd
    chk = res.checks[0]
    assert not chk["informative"] and not chk["passed"], chk
    assert any("'h'" in w and "NOT determined" in w for w in res.warnings), res.warnings


def _single_cylinder(seed=3):
    spec = model.load_model_spec({
        "name": "one", "dims": {"r": RADIUS, "h": None}, "guess": {"h": 140.0},
        "primitives": {"c": {"type": "cylinder", "params": {"radius": "r", "height": "h"}}},
        "instances": ["C1"], "features": [],
    })
    dims = {**spec.initial_dims(), "h": LENGTH}
    R = model.rot_between(np.array([0.0, 1.0, 0.0]), np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5]))
    t = np.array([10.0, -5.0, 0.0])
    cams = synthetic.make_random_cameras(np.array([t, t + 80.0]), n_cameras=3, seed=seed, focal_range=(5000.0, 6000.0), image_size=(6000, 4000))
    return spec, dims, (R, t), cams


def test_rim_point_is_scored_by_its_distance_to_the_projected_end_circle():
    lm = {"centre": np.array([10.0, -5.0, 400.0]), "up": np.array([0.3, 0.9, 0.2]) / np.linalg.norm([0.3, 0.9, 0.2]),
          "height": 120.0, "r0": 20.0, "r1": 20.0}
    R, t, f, cx, cy = np.eye(3), np.zeros(3), 3000.0, 1200.0, 900.0
    for end in (1, -1):
        a = np.cross(lm["up"], [0.0, 0.0, 1.0]); a /= np.linalg.norm(a); b = np.cross(lm["up"], a)
        for th in (0.3, 2.0, 4.1):
            P = lm["centre"] + end * 0.5 * lm["height"] * lm["up"] + 20.0 * (np.cos(th) * a + np.sin(th) * b)
            uv = np.array([f * P[0] / P[2] + cx, f * P[1] / P[2] + cy])
            assert abs(bundle.round_rim_residual(R, t, f, cx, cy, lm, end, uv)) < 0.05  # a point anywhere on the rim fits
        centre_uv = np.array([f * lm["centre"][0] / lm["centre"][2] + cx, f * lm["centre"][1] / lm["centre"][2] + cy])
    # outside is positive, inside negative, about the displacement
    P = lm["centre"] + 0.5 * lm["height"] * lm["up"] + 20.0 * a
    uv = np.array([f * P[0] / P[2] + cx, f * P[1] / P[2] + cy])
    c_uv = np.array([f * (lm["centre"] + 0.5 * lm["height"] * lm["up"])[0] / (lm["centre"] + 0.5 * lm["height"] * lm["up"])[2] + cx,
                     f * (lm["centre"] + 0.5 * lm["height"] * lm["up"])[1] / (lm["centre"] + 0.5 * lm["height"] * lm["up"])[2] + cy])
    out_dir = (uv - c_uv) / np.linalg.norm(uv - c_uv)
    assert 4.0 < bundle.round_rim_residual(R, t, f, cx, cy, lm, 1, uv + 5.0 * out_dir) < 6.0
    assert -6.0 < bundle.round_rim_residual(R, t, f, cx, cy, lm, 1, uv - 5.0 * out_dir) < -4.0
    # a cone's tip has no rim; a rim behind the camera is a large penalty, not an exception
    assert bundle.round_rim_residual(R, t, f, cx, cy, dict(lm, r1=0.0), 1, uv) == 0.0
    assert bundle.round_rim_residual(R, t, f, cx, cy, dict(lm, centre=np.array([0.0, 0.0, -50.0])), 1, uv) == 1e3


def test_end_marks_turn_an_instance_the_right_way_round_and_give_its_slide_and_length():
    """The silhouette edges leave the axis direction and the slide along it open: the marked end-face centres
    give both, and an instance whose marked top lies below its bottom is turned end for end."""
    for seed in range(3, 40):  # a camera arrangement in which both end faces are seen by some photograph
        spec, dims, (R0, t0), cams, = _single_cylinder(seed)
        limb = model.model_round_limbs(spec, dims, pose=(R0, t0))[("c", model.LIMB_FEATURE)]
        rng = np.random.default_rng(0)
        obs = {c.name: {"width": c.width, "height": c.height, "points": {}, "edges": {}} for c in cams}
        for cam in cams:
            for feat, xy in synthetic.round_end_clicks(cam, limb, rng, 0.0).items():
                if xy is not None and feat.startswith("f"):
                    obs[cam.name]["points"][model.feature_id("C1", "c", feat)] = {"x": float(xy[0]), "y": float(xy[1]), "visible": True, "pending": False}
        mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="one") for c in cams]
        sizes, pts_obs, _, _ = bundle._group_mark_files(mfs, set())
        pmap = bundle._match_model_points(spec, pts_obs)
        ends_seen = {pmap[fid][2] for per in pts_obs.values() for fid in per if fid in pmap}
        if ends_seen == {"f+y", "f-y"}:
            break
    assert ends_seen == {"f+y", "f-y"}, ends_seen
    cams_r = {c.name: bundle.CameraResult(photo_id=c.name, width=c.width, height=c.height, rvec=c.rvec, t=c.t, f_px=c.f_px,
                                          f_start_px=c.f_px, pp_offset=c.pp_offset, rms_px2000=0.0, n_obs=0, from_reference=False) for c in cams}
    flip = np.diag([1.0, -1.0, -1.0])
    for label, R_start in (("right way round", R0), ("upside down", R0 @ flip)):
        start = {"C1": (R_start, t0 + 37.0 * (R_start @ np.array([0.0, 1.0, 0.0])))}  # also slid off along the axis
        new, heights = bundle.refine_round_ends(spec, dims, start, cams_r, pts_obs, pmap)
        up_true = R0 @ np.array([0.0, 1.0, 0.0])
        R1, t1 = new["C1"]
        assert abs(float((R1 @ np.array([0.0, 1.0, 0.0])) @ up_true) - 1.0) < 1e-9, label  # the marked top is the +y end again
        assert np.linalg.norm(t1 - t0) < 1e-6 or np.linalg.norm((t1 - t0) - up_true * float((t1 - t0) @ up_true)) < 1e-6
        assert abs(heights["c"] - LENGTH) < 0.5, (label, heights)  # exact marks: the length comes out exact
        assert np.linalg.norm(t1 - t0) < 1.0, (label, np.linalg.norm(t1 - t0))  # and so does the position along the axis


def test_six_features_per_cylinder_start_from_nothing_and_fix_both_the_axes_and_the_length():
    """Two silhouette edges, the two end-face centres and a rim point on each end: from three photographs and no
    start poses the length is determined (edges alone leave it open) and the held-out check passes."""
    spec, dims, poses, cams, mfs = _build(7, marks_kind="full")
    n_pts = sum(len(mf.points) for mf in mfs)
    assert n_pts >= 30, n_pts
    res = bundle.solve_model_bundle(spec, mfs, initial_cameras=_camera_seeds(cams, seed=7))
    assert res.limb_rms_px2000 < 1.5 and res.point_rms_px2000 < 1.8, (res.limb_rms_px2000, res.point_rms_px2000)
    assert not synthetic.calibration_problems(res, {"h": LENGTH}, ["h"], rel_tol=0.03, abs_tol=2.0)
    assert abs(res.dims["h"] - LENGTH) < 0.03 * LENGTH and res.sd["h"] < 2.0, (res.dims["h"], res.sd["h"])
    chk = res.checks[0]
    assert chk["informative"] and chk["passed"], chk
    d_err, a_err = _geometry_errors(res, poses)
    assert d_err < 4.0 and a_err < 2.0, (d_err, a_err)
    assert any("end-face centres" in n for n in res.notes), res.notes


def test_end_marks_resolve_what_a_single_view_of_the_edges_cannot():
    """One photograph, start poses 6 degrees and 40 mm off. Edges alone: the length is not determined and the
    orientation toward the camera drifts. With the end-face centres and rim points the length is determined
    and the orientation is better, as the ellipse of each end constrains the tilt toward the camera."""
    def perturb(poses, seed):
        rng = np.random.default_rng(seed)
        out = {}
        for ins, (R, t) in poses.items():
            d = rng.normal(size=3); d *= math.radians(6.0) / np.linalg.norm(d)
            v = rng.normal(size=3); v *= 40.0 / np.linalg.norm(v)
            out[ins] = (cv2.Rodrigues(d)[0] @ R, t + v)
        return out

    med_axis, h_res = {}, {}
    for kind in ("sides", "full"):
        spec, dims, poses, cams, mfs = _build(7, n_cameras=1, marks_kind=kind)
        res = bundle.solve_model_bundle(spec, mfs, initial_cameras=_camera_seeds(cams, seed=7), initial_poses=perturb(poses, 7))
        cam, cr = cams[0], res.cameras[cams[0].name]
        ax = [math.degrees(math.acos(min(1.0, abs(float((cam.R @ (poses[i][0] @ [0, 1, 0])) @ (cr.R @ (res.poses[i][0] @ [0, 1, 0]))))))) for i in poses]
        med_axis[kind], h_res[kind] = float(np.median(ax)), res
    assert not math.isfinite(h_res["sides"].sd["h"]) or h_res["sides"].sd["h"] > 0.25 * h_res["sides"].dims["h"]  # edges: length open
    full = h_res["full"]
    assert full.checks[0]["informative"] and full.checks[0]["passed"], full.checks[0]
    assert abs(full.dims["h"] - LENGTH) < 0.05 * LENGTH
    assert med_axis["full"] < 0.6 * med_axis["sides"], med_axis  # the orientation toward the camera is better resolved


if __name__ == "__main__":
    import time
    spec, dims, poses, cams, mfs = _build(7)
    print("limb marks per photo", [len([k for k in mf.edges]) for mf in mfs])
    seeds = _camera_seeds(cams)
    for label, kw in (("no start poses", {}),):
        t0 = time.time()
        try:
            res = bundle.solve_model_bundle(spec, mfs, initial_cameras=seeds, **kw)
            print(label, "h", round(res.dims["h"], 1), "limb rms", res.limb_rms_px2000, "sd", res.sd, "checks", res.checks, f"{time.time()-t0:.0f}s")
        except Exception as e:
            print(label, "ERR", type(e).__name__, e)
