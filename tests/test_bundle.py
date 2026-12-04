"""Tests for dioptrice.bundle (staged point bundle, PnP expansion, Facade edges)."""

from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic
from dioptrice import bundle, marks, model, refobj


def _make_ref(plate: dict[str, np.ndarray]) -> refobj.ReferenceObject:
    return refobj.ReferenceObject(
        name="plate",
        features={
            k: refobj.ReferenceFeature(id=k, xyz=np.asarray(v, dtype=float))
            for k, v in plate.items()
        },
    )


def test_point_bundle_mixed_ref_and_pnp_cameras():
    # 10 cameras total: 6 see the reference plate + object, 4 see ONLY the object (added via PnP).
    scene = synthetic.make_synthetic_scene(
        seed=31, n_cameras=10, n_boxes=2, noise_px=0.8, focal_range=(900.0, 6500.0)
    )
    ref = _make_ref(scene.reference_points)
    mark_files: list[marks.MarkFile] = []
    for idx, cam in enumerate(scene.cameras):
        raw = dict(scene.observations[cam.name])
        pts = dict(raw["points"])
        if idx >= 6:
            # Remove reference marks from last 4 cameras so they must enter via PnP
            for rk in scene.reference_points:
                pts[rk] = {"visible": False}
        raw["points"] = pts
        mark_files.append(marks.load_mark_file(raw, photo_id=cam.name, feature_set="all"))

    res = bundle.solve_point_bundle(mark_files, reference=ref)
    assert len(res.cameras) == 10
    assert sum(1 for c in res.cameras.values() if c.from_reference) == 6
    assert sum(1 for c in res.cameras.values() if not c.from_reference) == 4
    assert res.overall_rms_px2000 < 2.0

    pts_est = {k: pe.xyz for k, pe in res.points.items()}
    pt_cmp = synthetic.compare_points_3d(pts_est, scene.object_points, max_rms_mm=6.5)
    assert pt_cmp["ok"], f"3D point recovery failed: {pt_cmp}"

    for chk_name, (k0, k1, true_d) in scene.heldout_checks.items():
        d_res = res.distance(k0, k1)
        assert d_res is not None
        dist, sd = d_res
        cmp_res = synthetic.compare_scalar(
            dist, true_d, abs_tol=6.0, sd=sd, max_sigmas=3.0
        )
        assert cmp_res["ok"], f"held-out check {chk_name} failed: {cmp_res}"


def test_point_bundle_low_noise_precision():
    scene = synthetic.make_synthetic_scene(
        seed=33, n_cameras=8, n_boxes=1, noise_px=0.05, focal_range=(900.0, 4500.0)
    )
    ref = _make_ref(scene.reference_points)
    mfs = [
        marks.load_mark_file(scene.observations[c.name], photo_id=c.name, feature_set="all")
        for c in scene.cameras
    ]
    res = bundle.solve_point_bundle(mfs, reference=ref)
    pts_est = {k: pe.xyz for k, pe in res.points.items()}
    pt_cmp = synthetic.compare_points_3d(pts_est, scene.object_points, max_rms_mm=0.5)
    assert pt_cmp["ok"], f"low-noise point recovery failed: {pt_cmp}"
    for chk_name, (k0, k1, true_d) in scene.heldout_checks.items():
        dist, _ = res.distance(k0, k1)
        assert abs(dist - true_d) < 0.5, f"{chk_name}: {dist} vs {true_d}"


def test_narrow_ray_angle_triggers_warning():
    # Two almost identical viewpoints -> narrow ray angle must warn
    plate = synthetic.make_planar_reference_plate(nx=4, ny=3, pitch_x=140.0, pitch_y=120.0)
    ref = _make_ref(plate)
    target = {"OBJ:P": np.array([0.0, 0.0, 350.0])}
    all_pts = {**plate, **target}

    cams = []
    for idx, x_eye in enumerate((900.0, 940.0)):
        eye = np.array([x_eye, -650.0, -2000.0])
        R, t = synthetic._look_at(eye, np.zeros(3), np.array([0.0, -1.0, 0.0]))
        cams.append(
            synthetic.SyntheticCamera(
                name=f"narrow_{idx}",
                width=2400,
                height=1800,
                f_px=2600.0,
                pp_offset=(0.0, 0.0),
                rvec=cv2.Rodrigues(R)[0].ravel(),
                t=t,
            )
        )
    obs = synthetic.observe_scene(cams, all_pts, noise_px=0.5, seed=99)
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="all") for c in cams]
    res = bundle.solve_point_bundle(mfs, reference=ref)
    pe = res.points["OBJ:P"]
    assert pe.max_ray_angle_deg < 5.0
    assert pe.warnings


def test_facade_eq54_exact_equivalence():
    # Verify facade_edge_residuals sum-of-squares matches exact matrix formula eq. 5.4
    p0 = np.array([-60.0, -40.0, 200.0])
    p1 = np.array([90.0, -40.0, 200.0])
    rvec = np.array([0.15, -0.22, 0.08])
    t = np.array([30.0, -20.0, 1400.0])
    f_px = 2200.0
    w, h = 2400, 1800
    pp = (45.0, -30.0)
    cam_vec = np.array([*rvec, *t, math.log(f_px), pp[0], pp[1]])

    q_true, _ = refobj.project_pinhole(np.vstack([p0, p1]), rvec, t, f_px, w, h, pp)
    seg = (q_true[0] + np.array([2.4, -1.8]), q_true[1] + np.array([-1.5, 3.1]))

    err_matrix = bundle.facade_edge_error(p0, p1 - p0, rvec, t, seg, f_px, w, h, pp)
    r1, r2 = bundle.facade_edge_residuals(p0, p1 - p0, cam_vec, seg, w, h, length_ref_px=1.0)
    assert abs((r1 * r1 + r2 * r2) - err_matrix) < 1e-9

    # Zero noise on true line -> zero error
    err_zero = bundle.facade_edge_error(
        p0, p1 - p0, rvec, t, (q_true[0], q_true[1]), f_px, w, h, pp
    )
    assert err_zero < 1e-8
    rz1, rz2 = bundle.facade_edge_residuals(
        p0, p1 - p0, cam_vec, (q_true[0], q_true[1]), w, h, length_ref_px=1.0
    )
    assert rz1 * rz1 + rz2 * rz2 < 1e-18


def test_model_bundle_with_facade_edges_and_reference():
    spec_dict = {
        "name": "tblock",
        "dims": {"w": None, "d": None, "h": None, "cw": None, "ch": None},
        "guess": {"w": 200.0, "d": 150.0, "h": 110.0, "cw": 70.0, "ch": 90.0},
        "primitives": {
            "base": {"type": "box", "size": ["w", "d", "h"]},
            "top": {
                "type": "box",
                "size": ["cw", "cw", "ch"],
                "attach": {"to": "base", "parent_face": "f+z", "self_face": "f-z", "twist_deg": 0.0},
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
            ["top", "c--+"],
            ["top", "c+-+"],
            ["top", "c-++"],
            ["top", "c+++"],
        ],
    }
    spec = model.load_model_spec(spec_dict)
    truth_dims = {"w": 240.0, "d": 165.0, "h": 130.0, "cw": 84.0, "ch": 96.0}
    pose_true = (
        cv2.Rodrigues(np.array([0.12, -0.08, 0.25]))[0],
        np.array([15.0, -20.0, 260.0]),
    )

    plate = synthetic.make_planar_reference_plate(nx=4, ny=3, pitch_x=140.0, pitch_y=120.0)
    ref = _make_ref(plate)

    ed_3d = {
        model.feature_id("OBJ", pn, ek): seg
        for (pn, ek), seg in model.model_edges(spec, truth_dims, pose=pose_true).items()
    }
    all_pts = dict(plate)
    target_cloud = np.vstack(
        [np.array(list(plate.values())), np.array([seg[0] for seg in ed_3d.values()])]
    )
    cams = synthetic.make_random_cameras(
        target_cloud, n_cameras=8, seed=55, focal_range=(1000.0, 5000.0), pp_frac=0.04
    )
    # Observe reference points + ONLY model edges (testing Facade edge residuals!)
    obs = synthetic.observe_scene(cams, all_pts, ed_3d, noise_px=0.8, seed=56)
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="all") for c in cams]

    res = bundle.solve_model_bundle(spec, mfs, reference=ref)
    assert res.edge_rms_px2000 is not None and res.edge_rms_px2000 < 2.0
    for sym, tval in truth_dims.items():
        cmp_res = synthetic.compare_scalar(
            res.dims[sym], tval, abs_tol=3.0, sd=res.sd.get(sym), max_sigmas=4.0
        )
        assert cmp_res["ok"], f"model edge bundle mismatch on {sym}: {cmp_res}"


def test_facade_two_step_initial_estimate_unanchored():
    # Pure Facade mode (edges only, no external reference, scale fixed by first dim)
    spec_dict = {
        "name": "tower",
        "dims": {"w": None, "d": None, "h": None},
        "guess": {"w": 180.0, "d": 120.0, "h": 240.0},
        "primitives": {"b": {"type": "box", "size": ["w", "d", "h"]}},
        "instances": ["T"],
        "features": [],
    }
    spec = model.load_model_spec(spec_dict)
    truth_dims = {"w": 180.0, "d": 145.0, "h": 290.0}
    ed_3d = {
        model.feature_id("T", pn, ek): seg
        for (pn, ek), seg in model.model_edges(spec, truth_dims).items()
    }
    cloud = np.array([seg[0] for seg in ed_3d.values()])
    cams = synthetic.make_random_cameras(
        cloud, n_cameras=5, seed=71, focal_range=(1500.0, 2600.0), pp_frac=0.0
    )
    obs = synthetic.observe_scene(cams, {}, ed_3d, noise_px=0.6, seed=72)
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="ed") for c in cams]

    res = bundle.solve_model_bundle(spec, mfs)
    assert res.edge_rms_px2000 is not None and res.edge_rms_px2000 < 2.5
    for sym in ("d", "h"):
        cmp_res = synthetic.compare_scalar(res.dims[sym], truth_dims[sym], abs_tol=6.0)
        assert cmp_res["ok"], f"unanchored Facade fit failed on {sym}: {cmp_res}"


def test_multipanel_overseeding_guard_and_qualify_ids():
    # Two-plane reference (UP at z=0, LOW at z=140) + unknown object box
    features: dict[str, refobj.ReferenceFeature] = {}
    ref_xyz: dict[str, np.ndarray] = {}
    for pid_plane, z in (("UP", 0.0), ("LOW", 140.0)):
        for i in range(3):
            for j in range(2):
                fid = f"{pid_plane}_{i}_{j}"
                xyz = np.array([-150.0 + 150.0 * i, -90.0 + 180.0 * j, z], dtype=float)
                ref_xyz[fid] = xyz
                features[fid] = refobj.ReferenceFeature(id=fid, xyz=xyz, plane_id=pid_plane)
    ref = refobj.ReferenceObject(name="two_panel", features=features)

    # Also build object points
    obj_xyz = {
        f"OBJ_{i}": np.array([-80.0 + 40.0 * i, 60.0 + 25.0 * (i % 3), 260.0 + 30.0 * (i % 2)], dtype=float)
        for i in range(8)
    }
    all_pts = {**ref_xyz, **obj_xyz}
    cloud = np.array(list(all_pts.values()))
    cams = synthetic.make_random_cameras(
        cloud, n_cameras=8, seed=94, focal_range=(1100.0, 2800.0), pp_frac=0.02
    )
    obs = synthetic.observe_scene(cams, all_pts, noise_px=0.5, seed=95)

    mfs: list[marks.MarkFile] = []
    # First 5 cameras see BOTH panels; cameras 5 & 6 see only 4 points on UP (+ obj pts);
    # camera 7 sees 4 points on UP and NO obj pts (must be skipped cleanly, not reference-seeded).
    for idx, c in enumerate(cams):
        raw_pts = obs[c.name]["points"]
        if idx < 5:
            kept_ref = {k: v for k, v in raw_pts.items() if k in ref_xyz}
            kept_obj = {k: v for k, v in raw_pts.items() if k in obj_xyz}
        elif idx in (5, 6):
            kept_ref = {k: v for k, v in raw_pts.items() if k.startswith("UP_") and k.endswith("_0")}
            # Guarantee 4 single-plane points only
            up_keys = sorted(k for k in raw_pts if k.startswith("UP_"))[:4]
            kept_ref = {k: raw_pts[k] for k in up_keys}
            kept_obj = {k: v for k, v in raw_pts.items() if k in obj_xyz}
        else:
            up_keys = sorted(k for k in raw_pts if k.startswith("UP_"))[:5]
            kept_ref = {k: raw_pts[k] for k in up_keys}
            kept_obj = {}

        mfs.append(
            marks.load_mark_file(
                {"width": c.width, "height": c.height, "points": kept_ref},
                photo_id=c.name,
                feature_set="panel",
            )
        )
        if kept_obj:
            mfs.append(
                marks.load_mark_file(
                    {"width": c.width, "height": c.height, "points": kept_obj},
                    photo_id=c.name,
                    feature_set="obj",
                )
            )

    res = bundle.solve_point_bundle(
        mfs,
        reference=ref,
        options=bundle.BundleOptions(min_ref_points=7, min_ref_per_plane=3),
    )
    # Single-panel 4-5 pt views must NOT be reference-seeded
    for idx in range(5):
        assert res.cameras[cams[idx].name].from_reference is True
    for idx in (5, 6):
        if cams[idx].name in res.cameras:
            assert res.cameras[cams[idx].name].from_reference is False
    assert cams[7].name not in res.cameras
    assert res.overall_rms_px2000 < 2.0
    assert abs(res.overall_rms_px2000 - math.sqrt(2.0) * res.overall_component_rms_px2000) < 1e-9

    # Test qualify_ids=True keeps distinct feature_sets with colliding point names separate
    ref_scoped = refobj.ReferenceObject(
        name="two_panel_scoped",
        features={
            f"panel:{k}": refobj.ReferenceFeature(id=f"panel:{k}", xyz=v.xyz, plane_id=v.plane_id)
            for k, v in ref.features.items()
        },
    )
    res_q = bundle.solve_point_bundle(
        mfs,
        reference=ref_scoped,
        options=bundle.BundleOptions(min_ref_points=7, min_ref_per_plane=3, qualify_ids=True),
    )
    assert all(k.startswith("obj:") for k in res_q.points)


def _distort_marks(obs, cameras, k_by_cam):
    """Return a copy of synthetic marks seen through per-camera radial distortion (k1, k2)."""
    import copy

    out = copy.deepcopy(obs)
    for cam in cameras:
        k1, k2 = k_by_cam[cam.name]
        cv = np.array([0, 0, 0, 0, 0, 0, 0, cam.pp_offset[0], cam.pp_offset[1], k1, k2], dtype=float)
        o = out[cam.name]
        for p in o["points"].values():
            if p.get("visible"):
                q = bundle.distort_px(np.array([[p["x"], p["y"]]]), cv, cam.width, cam.height)[0]
                p["x"], p["y"] = float(q[0]), float(q[1])
        for e in o["edges"].values():
            for p in e.get("points", []):
                q = bundle.distort_px(np.array([[p["x"], p["y"]]]), cv, cam.width, cam.height)[0]
                p["x"], p["y"] = float(q[0]), float(q[1])
    return out


def test_undistort_inverts_distort():
    cv = np.array([0, 0, 0, 0, 0, 0, 0, 30.0, -20.0, 0.12, -0.05])
    q = np.array([[100.0, 80.0], [1200.0, 900.0], [2300.0, 1700.0], [1230.0, 880.0]])
    back = bundle.undistort_px(bundle.distort_px(q, cv, 2400, 1800), cv, 2400, 1800)
    assert np.max(np.abs(back - q)) < 0.01, back - q
    # zero terms and a 9-column vector leave pixels untouched
    assert bundle.distort_px(q, cv[:9], 2400, 1800) is q


def test_point_bundle_recovers_per_camera_k1_and_none_is_unchanged():
    # A wide plate and scattered points, framed large so marks reach well off-centre (r up to ~0.6).
    plate = synthetic.make_planar_reference_plate(nx=9, ny=7, pitch_x=100.0, pitch_y=90.0)
    rng = np.random.default_rng(4)
    free_pts = {f"OBJ:Q{i}": rng.uniform([-350, -250, -220], [350, 250, -20]) for i in range(30)}
    cams = synthetic.make_random_cameras(
        np.array(list(plate.values()) + list(free_pts.values())),
        n_cameras=10, seed=72, focal_range=(1200.0, 3500.0), fill=1.9,
    )
    scene = type("S", (), {})()
    scene.cameras = cams
    scene.observations = synthetic.observe_scene(cams, {**plate, **free_pts}, noise_px=0.4, seed=73)
    ref = _make_ref(plate)
    k_true = {c.name: (float(rng.uniform(-0.08, 0.10)), 0.0) for c in scene.cameras}
    obs = _distort_marks(scene.observations, scene.cameras, k_true)
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="all") for c in scene.cameras]

    base = bundle.solve_point_bundle(mfs, reference=ref)
    dflt = bundle.solve_point_bundle(mfs, reference=ref, options=bundle.BundleOptions(distortion="none"))
    assert base.overall_rms_px2000 == dflt.overall_rms_px2000
    assert all(cr.k1 == 0.0 and cr.k_sd is None for cr in base.cameras.values())

    res = bundle.solve_point_bundle(mfs, reference=ref, options=bundle.BundleOptions(distortion="k1"))
    assert res.overall_rms_px2000 < 0.6 * base.overall_rms_px2000, (res.overall_rms_px2000, base.overall_rms_px2000)
    flagged = {w.split("'")[1] for w in res.warnings if "poorly determined" in w}
    n_ok = 0
    for pid, cr in res.cameras.items():
        err = abs(cr.k1 - k_true[pid][0])
        assert cr.k_sd is not None
        if pid in flagged:
            continue
        # calibration rule: an unflagged coefficient is within 4 sd and 0.03
        assert err < max(4.0 * cr.k_sd[0], 1e-9) and err < 0.03, (pid, cr.k1, k_true[pid][0], cr.k_sd)
        n_ok += 1
    assert n_ok >= 5, f"too few determined k1 terms ({n_ok}); flagged {sorted(flagged)}"


def test_model_bundle_with_k1_edges_and_reference():
    spec = model.load_model_spec({
        "name": "tblock",
        "dims": {"w": None, "d": None, "h": None, "cw": None, "ch": None},
        "guess": {"w": 200.0, "d": 150.0, "h": 110.0, "cw": 70.0, "ch": 90.0},
        "primitives": {
            "base": {"type": "box", "size": ["w", "d", "h"]},
            "top": {"type": "box", "size": ["cw", "cw", "ch"],
                    "attach": {"to": "base", "parent_face": "f+z", "self_face": "f-z", "twist_deg": 0.0}},
        },
        "instances": ["OBJ"],
        "features": [["base", "c---"], ["base", "c+--"], ["base", "c-+-"], ["base", "c++-"]],
    })
    truth = {"w": 240.0, "d": 165.0, "h": 130.0, "cw": 84.0, "ch": 96.0}
    pose = (cv2.Rodrigues(np.array([0.12, -0.08, 0.25]))[0], np.array([15.0, -20.0, 260.0]))
    plate = synthetic.make_planar_reference_plate(nx=7, ny=5, pitch_x=110.0, pitch_y=100.0)
    ref = _make_ref(plate)
    ed_3d = {model.feature_id("OBJ", pn, ek): seg for (pn, ek), seg in model.model_edges(spec, truth, pose=pose).items()}
    cloud = np.vstack([np.array(list(plate.values())), np.array([seg[0] for seg in ed_3d.values()])])
    cams = synthetic.make_random_cameras(cloud, n_cameras=8, seed=91, focal_range=(1200.0, 3500.0), fill=1.9)
    obs = synthetic.observe_scene(cams, dict(plate), ed_3d, noise_px=0.5, seed=92)
    rng = np.random.default_rng(6)
    k_true = {c.name: (float(rng.uniform(-0.06, 0.08)), 0.0) for c in cams}
    obs = _distort_marks(obs, cams, k_true)
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="all") for c in cams]

    base = bundle.solve_model_bundle(spec, mfs, reference=ref)
    res = bundle.solve_model_bundle(spec, mfs, reference=ref, options=bundle.BundleOptions(distortion="k1"))
    # the object's edges sit near the image centre, so distortion shows in the off-centre reference points
    assert res.point_rms_px2000 < 0.6 * base.point_rms_px2000, (res.point_rms_px2000, base.point_rms_px2000)
    assert res.edge_rms_px2000 < 1.0, res.edge_rms_px2000
    flagged = {w.split("'")[1] for w in res.warnings if "poorly determined" in w}
    n_checked = 0
    for pid, cr in res.cameras.items():
        if pid in flagged:
            continue
        err = abs(cr.k1 - k_true[pid][0])
        assert err < max(4.0 * cr.k_sd[0], 1e-9) and err < 0.03, (pid, cr.k1, k_true[pid][0], cr.k_sd)
        n_checked += 1
    assert n_checked >= 4, (n_checked, sorted(flagged))


def test_camera_with_few_marks_gets_no_sd_and_a_warning():
    plate = synthetic.make_planar_reference_plate(nx=9, ny=7, pitch_x=100.0, pitch_y=90.0)
    rng = np.random.default_rng(4)
    free_pts = {f"OBJ:Q{i}": rng.uniform([-350, -250, -220], [350, 250, -20]) for i in range(30)}
    cams = synthetic.make_random_cameras(
        np.array(list(plate.values()) + list(free_pts.values())),
        n_cameras=8, seed=72, focal_range=(1200.0, 3500.0), fill=1.9,
    )
    obs = synthetic.observe_scene(cams, {**plate, **free_pts}, noise_px=0.4, seed=73)
    k_true = {c.name: (0.06, 0.0) for c in cams}
    obs = _distort_marks(obs, cams, k_true)
    few = cams[0].name  # keep only 9 marks in one photograph
    kept = 0
    for k, p in obs[few]["points"].items():
        if p.get("visible"):
            kept += 1
            if kept > 9:
                p.clear(); p.update({"visible": False, "pending": False})
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="all") for c in cams]
    res = bundle.solve_point_bundle(
        mfs, reference=_make_ref(plate), options=bundle.BundleOptions(distortion="k1")
    )
    cr = res.cameras[few]
    assert cr.k_sd is None  # a few marks cannot tell a lens from click error: no sd, and a warning
    assert any(few in w and "only 9 marks" in w for w in res.warnings), res.warnings
    others = [c for pid, c in res.cameras.items() if pid != few]
    assert all(abs(c.k1 - 0.06) < 0.02 for c in others), [c.k1 for c in others]


def test_shared_k_per_camera_label_recovers_a_common_lens():
    """Two lenses, each used for several photographs: sharing k per `camera` label recovers both."""
    plate = synthetic.make_planar_reference_plate(nx=9, ny=7, pitch_x=100.0, pitch_y=90.0)
    rng = np.random.default_rng(4)
    free_pts = {f"OBJ:Q{i}": rng.uniform([-350, -250, -220], [350, 250, -20]) for i in range(30)}
    cams = synthetic.make_random_cameras(
        np.array(list(plate.values()) + list(free_pts.values())),
        n_cameras=8, seed=72, focal_range=(1200.0, 3500.0), fill=1.9,
    )
    lens = {c.name: ("A" if i < 4 else "B") for i, c in enumerate(cams)}
    k_lens = {"A": 0.07, "B": -0.05}
    obs = synthetic.observe_scene(cams, {**plate, **free_pts}, noise_px=0.4, seed=73)
    obs = _distort_marks(obs, cams, {c.name: (k_lens[lens[c.name]], 0.0) for c in cams})
    mfs = []
    for c in cams:
        mf = marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="all")
        mf.camera = lens[c.name]
        mfs.append(mf)
    opts = bundle.BundleOptions(distortion="k1", distortion_share="camera", distortion_min_marks=5)
    res = bundle.solve_point_bundle(mfs, reference=_make_ref(plate), options=opts)
    for pid, cr in res.cameras.items():
        assert abs(cr.k1 - k_lens[lens[pid]]) < 0.01, (pid, cr.k1)
        assert cr.k_sd is not None and cr.k_sd[0] < 0.01
    first_a = res.cameras[cams[0].name]
    assert all(res.cameras[c.name].k1 == first_a.k1 for c in cams[:4])  # exactly one shared value
    assert res.cameras[cams[4].name].k1 != first_a.k1
    try:
        bundle.solve_point_bundle(mfs, reference=_make_ref(plate), options=bundle.BundleOptions(distortion_share="rig"))
        raise AssertionError("bad share mode accepted")
    except bundle.BundleError:
        pass


def test_model_bundle_uses_edge_curvature_to_determine_k1():
    """Edges clicked with 6 points bend under lens distortion; straightness residuals then fix k1."""
    spec = model.load_model_spec({
        "name": "tblock",
        "dims": {"w": None, "d": None, "h": None},
        "guess": {"w": 200.0, "d": 150.0, "h": 110.0},
        "primitives": {"base": {"type": "box", "size": ["w", "d", "h"]}},
        "instances": ["OBJ"],
        "features": [["base", "c---"], ["base", "c+--"], ["base", "c-+-"], ["base", "c++-"]],
    })
    truth = {"w": 240.0, "d": 165.0, "h": 130.0}
    pose = (cv2.Rodrigues(np.array([0.12, -0.08, 0.25]))[0], np.array([15.0, -20.0, 260.0]))
    plate = synthetic.make_planar_reference_plate(nx=7, ny=5, pitch_x=110.0, pitch_y=100.0)
    ref = _make_ref(plate)
    ed_3d = {model.feature_id("OBJ", pn, ek): seg for (pn, ek), seg in model.model_edges(spec, truth, pose=pose).items()}
    cloud = np.vstack([np.array(list(plate.values())), np.array([seg[0] for seg in ed_3d.values()])])
    cams = synthetic.make_random_cameras(cloud, n_cameras=6, seed=93, focal_range=(1200.0, 3500.0), fill=1.9)
    obs = synthetic.observe_scene(cams, dict(plate), {}, noise_px=0.4, seed=94)
    rng = np.random.default_rng(7)
    k_true = {c.name: (float(rng.uniform(0.04, 0.09)), 0.0) for c in cams}
    for cam in cams:  # long edges: six clicks along each, projected exactly, then distorted below
        for eid, (p0, p1) in ed_3d.items():
            P = np.array([np.asarray(p0) + t * (np.asarray(p1) - np.asarray(p0)) for t in np.linspace(0.05, 0.95, 6)])
            uv, z = synthetic.project_points(cam, P)
            if np.all(z > 1.0) and np.all((uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)):
                uv = uv + rng.normal(0.0, 0.4, uv.shape)
                obs[cam.name]["edges"][eid] = {"visible": True, "pending": False,
                                               "points": [{"x": float(a), "y": float(b)} for a, b in uv]}
    obs = _distort_marks(obs, cams, k_true)
    mfs = [marks.load_mark_file(obs[c.name], photo_id=c.name, feature_set="all") for c in cams]
    assert bundle.BundleOptions().distortion_straightness is False  # opt-in: see HANDOFF ablation
    res = bundle.solve_model_bundle(
        spec, mfs, reference=ref,
        options=bundle.BundleOptions(distortion="k1", distortion_min_marks=5, distortion_straightness=True),
    )
    assert res.straightness_rms_px2000 is not None and res.straightness_rms_px2000 < 1.5, res.straightness_rms_px2000
    n_ok = 0
    for pid, cr in res.cameras.items():
        if cr.k_sd is None:
            continue
        assert abs(cr.k1 - k_true[pid][0]) < max(4.0 * cr.k_sd[0], 1e-9) and abs(cr.k1 - k_true[pid][0]) < 0.02, (pid, cr.k1, k_true[pid], cr.k_sd)
        n_ok += 1
    assert n_ok >= 4, n_ok
    for sym, tv in truth.items():
        assert abs(res.dims[sym] - tv) < 3.0, (sym, res.dims[sym], tv)
