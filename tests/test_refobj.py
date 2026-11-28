"""Tests for dioptrice.refobj (planar plate, 3D PnP, and conditioning checks)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic
from dioptrice import marks, refobj


def _make_ref_object_from_dict(pts: dict[str, np.ndarray], held_out: set[str] = frozenset()) -> refobj.ReferenceObject:
    feats = {
        k: refobj.ReferenceFeature(
            id=k,
            xyz=np.asarray(v, dtype=float),
            source=refobj.SourceTag.STATED,
            held_out=(k in held_out),
        )
        for k, v in pts.items()
    }
    return refobj.ReferenceObject(name="test_ref", features=feats)


def _mark_file_from_cam(
    cam: synthetic.SyntheticCamera,
    pts: dict[str, np.ndarray],
    noise_px: float,
    seed: int,
) -> marks.MarkFile:
    obs = synthetic.observe_scene([cam], pts, noise_px=noise_px, seed=seed)
    return marks.load_mark_file(obs[cam.name], photo_id=cam.name, feature_set="ref")


def test_reference_object_roundtrip_and_heldout():
    plate = synthetic.make_planar_reference_plate(nx=4, ny=3)
    held = {"REF:P_0_0", "REF:P_2_3"}
    ref = _make_ref_object_from_dict(plate, held_out=held)
    assert len(ref.active_features()) == 10
    assert len(ref.heldout_features()) == 2
    assert ref.is_planar() is True

    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / "ref.json"
        refobj.save_reference_object(ref, p)
        loaded = refobj.load_reference_object(p)
        assert set(loaded.active_features()) == set(ref.active_features())
        assert set(loaded.heldout_features()) == held
        assert loaded.is_planar() is True


def test_planar_plate_pose_and_focal_recovery():
    plate = synthetic.make_planar_reference_plate(nx=4, ny=3, pitch_x=140.0, pitch_y=120.0)
    ref = _make_ref_object_from_dict(plate)

    # Oblique camera views (~35 deg off-normal) across different focal lengths
    for idx, f_true in enumerate((1100.0, 2500.0, 5200.0)):
        eye = np.array([1050.0, -750.0, -1800.0]) * (f_true / 2500.0)
        target = np.array([0.0, 0.0, 0.0])
        R, t = synthetic._look_at(eye, target, np.array([0.0, -1.0, 0.0]))
        cam = synthetic.SyntheticCamera(
            name=f"oblique_{idx}",
            width=2400,
            height=1800,
            f_px=f_true,
            pp_offset=(0.0, 0.0),
            rvec=cv2.Rodrigues(R)[0].ravel(),
            t=t,
        )
        mf = _mark_file_from_cam(cam, plate, noise_px=0.7, seed=100 + idx)
        est = refobj.estimate_camera_pose(ref, mf, free_f=True)
        assert est.method == "planar"
        assert est.rms_px < 1.5
        assert est.loo_mean_px is not None and est.loo_mean_px < 3.0
        assert est.f_rel_sd is not None

        f_cmp = synthetic.compare_scalar(
            est.f_px,
            f_true,
            abs_tol=0.10 * f_true,
            sd=est.f_px * est.f_rel_sd,
            max_sigmas=3.0,
        )
        assert f_cmp["ok"], f"focal recovery failed: {f_cmp}"

        est_cam = synthetic.SyntheticCamera(
            name=cam.name,
            width=est.width,
            height=est.height,
            f_px=est.f_px,
            pp_offset=est.pp_offset,
            rvec=est.rvec,
            t=est.t,
        )
        cam_cmp = synthetic.compare_cameras(
            {cam.name: est_cam},
            [cam],
            max_centre_rel_err=0.10,
            max_f_rel_err=0.10,
            max_rot_deg=1.5,
        )
        assert cam_cmp["ok"], f"planar pose failed: {cam_cmp}"


def test_3d_pnp_pose_and_focal_recovery():
    rng = np.random.default_rng(21)
    pts_3d = {
        f"R3D_{i}": rng.uniform(-350.0, 350.0, size=3) for i in range(14)
    }
    ref = _make_ref_object_from_dict(pts_3d)
    assert ref.is_planar() is False

    cams = synthetic.make_random_cameras(
        np.array(list(pts_3d.values())),
        n_cameras=8,
        seed=22,
        focal_range=(700.0, 15000.0),
        pp_frac=0.0,
    )
    for idx, cam in enumerate(cams):
        mf = _mark_file_from_cam(cam, pts_3d, noise_px=0.8, seed=200 + idx)
        est = refobj.estimate_camera_pose(ref, mf, free_f=True)
        assert est.method == "pnp_3d"
        assert est.rms_px < 2.0
        assert est.f_rel_sd is not None
        f_cmp = synthetic.compare_scalar(
            est.f_px,
            cam.f_px,
            abs_tol=0.15 * cam.f_px,
            sd=est.f_px * est.f_rel_sd,
            max_sigmas=3.0,
        )
        assert f_cmp["ok"], f"3D PnP focal check failed for f={cam.f_px:.0f}: {f_cmp}"

        est_cam = synthetic.SyntheticCamera(
            name=cam.name,
            width=est.width,
            height=est.height,
            f_px=est.f_px,
            pp_offset=est.pp_offset,
            rvec=est.rvec,
            t=est.t,
        )
        cam_cmp = synthetic.compare_cameras(
            {cam.name: est_cam},
            [cam],
            max_centre_rel_err=0.15,
            max_f_rel_err=0.15,
            max_rot_deg=1.5,
        )
        assert cam_cmp["ok"], f"3D PnP failed for f={cam.f_px:.0f}: {cam_cmp}"


def test_negative_fronto_parallel_plate_flags_f_ambiguous():
    # Negative test (EXOMARS-LESSONS #1): one flat plate viewed nearly face-on
    # gives poorly conditioned / unavailable focal length from orthogonality.
    plate = synthetic.make_planar_reference_plate(nx=4, ny=2, pitch_x=120.0, pitch_y=116.0)
    ref = _make_ref_object_from_dict(plate)
    R = np.eye(3)
    t = np.array([0.0, 0.0, 3200.0])
    cam = synthetic.SyntheticCamera(
        name="fronto",
        width=2400,
        height=1800,
        f_px=3500.0,
        pp_offset=(0.0, 0.0),
        rvec=cv2.Rodrigues(R)[0].ravel(),
        t=t,
    )
    mf = _mark_file_from_cam(cam, plate, noise_px=1.0, seed=303)
    est = refobj.fit_planar_pose(ref, mf, free_f=True)
    assert est.f_ambiguous is True
    assert est.warnings


def test_negative_distant_small_3d_block_flags_f_ambiguous():
    # Negative test (EXOMARS-LESSONS #1 / wisdom_pose): a small 410x200x180 mm
    # 3D block viewed from ~8 metres with 1.5 px click noise leaves f poorly determined.
    box = synthetic.SyntheticBox(
        name="SMALL", size=(410.0, 200.0, 180.0), R=np.eye(3), t=np.zeros(3)
    )
    corners = box.corners()
    ref = _make_ref_object_from_dict(corners)
    eye = np.array([1200.0, -900.0, -8000.0])
    R, t = synthetic._look_at(eye, np.zeros(3), np.array([0.0, -1.0, 0.0]))
    cam = synthetic.SyntheticCamera(
        name="far_block",
        width=2400,
        height=1800,
        f_px=9000.0,
        pp_offset=(0.0, 0.0),
        rvec=cv2.Rodrigues(R)[0].ravel(),
        t=t,
    )
    mf = _mark_file_from_cam(cam, corners, noise_px=1.5, seed=404)
    est = refobj.fit_pnp_pose(ref, mf, free_f=True)
    assert est.f_ambiguous is True
    assert est.warnings
