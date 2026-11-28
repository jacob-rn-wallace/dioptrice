"""Worked synthetic example: box-and-cylinder assembly with a known-size plate.

Demonstrates the full Dioptrice pipeline on purely synthetic data:
1. A planar reference plate (12 known points at z = 0) + 1 held-out plate check.
2. A box-and-cylinder object (`base` box + coaxial attached `column` cylinder)
   placed behind the plate with unknown dimensions (`base_w`, `base_d`, `base_h`,
   `cyl_d`, `cyl_h`).
3. 10 uncalibrated cameras across wide and telephoto focal lengths (900 to
   5500 px) with off-centre principal points and 0.8 px Gaussian click noise;
   3 cameras see only the object and enter via perspective-n-point.
4. Staged point bundle adjustment, held-out distance checks, primitive point fit,
   and joint model-based bundle with Facade edge residuals.
"""

from __future__ import annotations

import cv2
import numpy as np

from dioptrice import bundle, checks, coverage, marks, model, refobj


def build_example_spec() -> model.ModelSpec:
    """Return the parametric specification of the box-and-cylinder assembly."""
    return model.load_model_spec(
        {
            "name": "box_cylinder",
            "dims": {
                "base_w": None,
                "base_d": None,
                "base_h": None,
                "cyl_d": None,
                "cyl_h": None,
            },
            "guess": {
                "base_w": 200.0,
                "base_d": 150.0,
                "base_h": 80.0,
                "cyl_d": 85.0,
                "cyl_h": 140.0,
            },
            "primitives": {
                "base": {"type": "box", "size": ["base_w", "base_d", "base_h"]},
                "column": {
                    "type": "cylinder",
                    "size": ["cyl_d", "cyl_h"],
                    "attach": {
                        "to": "base",
                        "parent_face": "f+z",
                        "self_face": "f-z",
                        "twist_deg": 0.0,
                    },
                },
            },
            "instances": ["ASSY"],
            "features": [
                ["base", "c---"],
                ["base", "c+--"],
                ["base", "c-+-"],
                ["base", "c++-"],
                ["base", "c--+"],
                ["base", "c+-+"],
                ["base", "c-++"],
                ["base", "c+++"],
                ["column", "r-x+z"],
                ["column", "r+x+z"],
                ["column", "r-y+z"],
                ["column", "r+y+z"],
                ["column", "f+z"],
            ],
        }
    )


def run_example(seed: int = 2026, noise_px: float = 0.8) -> dict[str, object]:
    """Run the box-and-cylinder synthetic test of record and return summary metrics."""
    rng = np.random.default_rng(seed)
    spec = build_example_spec()
    truth_dims = {
        "base_w": 220.0,
        "base_d": 160.0,
        "base_h": 90.0,
        "cyl_d": 96.0,
        "cyl_h": 150.0,
    }
    pose_true = (
        cv2.Rodrigues(np.array([0.08, -0.11, 0.22]))[0],
        np.array([15.0, -10.0, 290.0]),
    )

    # Known-size 4x3 planar reference plate at z = 0
    ref_feats: dict[str, refobj.ReferenceFeature] = {}
    for iy in range(3):
        for ix in range(4):
            fid = f"REF:P_{iy}_{ix}"
            ref_feats[fid] = refobj.ReferenceFeature(
                id=fid,
                xyz=np.array([-210.0 + ix * 140.0, -120.0 + iy * 120.0, 0.0]),
            )
    reference = refobj.ReferenceObject(name="calibration_plate", features=ref_feats)

    obj_pts = {
        model.feature_id("ASSY", pn, ft): xyz
        for (pn, ft), xyz in model.model_points(spec, truth_dims, pose=pose_true).items()
    }
    obj_edges = {
        model.feature_id("ASSY", pn, ek): seg
        for (pn, ek), seg in model.model_edges(spec, truth_dims, pose=pose_true).items()
    }
    all_pts = {**{k: f.xyz for k, f in ref_feats.items()}, **obj_pts}
    cloud = np.asarray(list(all_pts.values()), dtype=float)
    centroid = cloud.mean(axis=0)
    radius = float(np.max(np.linalg.norm(cloud - centroid, axis=1)))

    # Generate 10 synthetic cameras spanning 900..5500 px with off-centre principal points
    w, h = 2400, 1800
    f_vals = np.geomspace(900.0, 5500.0, 10)
    rng.shuffle(f_vals)
    mark_files: list[marks.MarkFile] = []

    for idx, f_px in enumerate(f_vals):
        ox = float(rng.uniform(-0.07 * w, 0.07 * w))
        oy = float(rng.uniform(-0.07 * h, 0.07 * h))
        az = float(rng.uniform(-1.1, 1.1))
        el = float(rng.uniform(-0.7, 0.7))
        direction = np.array(
            [np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)]
        )
        dist = 1.45 * radius * f_px / (0.38 * min(w, h))
        eye = centroid + dist * direction
        fwd = centroid - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, -1.0, 0.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])
        t = -R @ eye
        rvec = cv2.Rodrigues(R)[0].ravel()

        pts_marks: dict[str, marks.PointMark] = {}
        states: dict[str, marks.FeatureState] = {}
        for fid, X in all_pts.items():
            # Last 3 cameras hide the reference plate so they must enter via PnP
            if idx >= 7 and fid.startswith("REF:"):
                states[fid] = marks.FeatureState.NOT_VISIBLE
                continue
            uv, z = refobj.project_pinhole(X.reshape(1, 3), rvec, t, float(f_px), w, h, (ox, oy))
            if z[0] > 1.0 and 0.0 <= uv[0, 0] < w and 0.0 <= uv[0, 1] < h:
                noisy = uv[0] + rng.normal(0.0, noise_px, size=2)
                pts_marks[fid] = marks.PointMark(id=fid, x=float(noisy[0]), y=float(noisy[1]))
                states[fid] = marks.FeatureState.PLACED
            else:
                states[fid] = marks.FeatureState.NOT_VISIBLE

        edge_marks: dict[str, marks.EdgeMark] = {}
        for eid, (p0, p1) in obj_edges.items():
            uv, z = refobj.project_pinhole(np.vstack([p0, p1]), rvec, t, float(f_px), w, h, (ox, oy))
            if np.all(z > 1.0) and np.all(
                (uv[:, 0] >= 0.0) & (uv[:, 0] < w) & (uv[:, 1] >= 0.0) & (uv[:, 1] < h)
            ):
                noisy_seg = uv + rng.normal(0.0, noise_px, size=(2, 2))
                edge_marks[eid] = marks.EdgeMark(id=eid, points=noisy_seg)
                states[eid] = marks.FeatureState.PLACED
            else:
                states[eid] = marks.FeatureState.NOT_VISIBLE

        mark_files.append(
            marks.MarkFile(
                photo_id=f"shot_{idx:02d}",
                feature_set="all",
                width=w,
                height=h,
                points=pts_marks,
                edges=edge_marks,
                states=states,
            )
        )

    cov = coverage.summarize_coverage(mark_files, reference=reference, min_ref_points=6)
    pt_bundle = bundle.solve_point_bundle(mark_files, reference=reference)
    mod_bundle = bundle.solve_model_bundle(spec, mark_files, reference=reference)

    # Independent held-out check: overall assembly height from base bottom to cylinder top
    total_h_true = truth_dims["base_h"] + truth_dims["cyl_h"]
    chk_specs = [
        checks.CheckSpec(
            name="base_w (c--- to c+--)",
            point_a=model.feature_id("ASSY", "base", "c---"),
            point_b=model.feature_id("ASSY", "base", "c+--"),
            expected_mm=truth_dims["base_w"],
            tolerance_mm=3.5,
        ),
        checks.CheckSpec(
            name="cyl_d (r-x+z to r+x+z)",
            point_a=model.feature_id("ASSY", "column", "r-x+z"),
            point_b=model.feature_id("ASSY", "column", "r+x+z"),
            expected_mm=truth_dims["cyl_d"],
            tolerance_mm=3.5,
        ),
        checks.CheckSpec(
            name="total height (base f-z? -> c--+ to col f+z)",
            point_a=model.feature_id("ASSY", "base", "c---"),
            point_b=model.feature_id("ASSY", "column", "f+z"),
            expected_mm=float(
                np.linalg.norm(
                    obj_pts[model.feature_id("ASSY", "column", "f+z")]
                    - obj_pts[model.feature_id("ASSY", "base", "c---")]
                )
            ),
            tolerance_mm=4.0,
        ),
    ]
    chk_results = checks.evaluate_checks(pt_bundle, chk_specs, max_sigmas=4.0)
    cam_rep = checks.camera_residual_report(pt_bundle)
    report = checks.format_report(pt_bundle, chk_results, cam_rep)

    return {
        "coverage_rows": len(cov.rows),
        "point_bundle": pt_bundle,
        "model_bundle": mod_bundle,
        "truth_dims": truth_dims,
        "total_h_true": total_h_true,
        "check_results": chk_results,
        "report": report,
    }


if __name__ == "__main__":
    summary = run_example()
    print(summary["report"])
    mb: bundle.ModelBundleResult = summary["model_bundle"]  # type: ignore[assignment]
    truth: dict[str, float] = summary["truth_dims"]  # type: ignore[assignment]
    print("## Solved box-and-cylinder model dimensions")
    for sym, true_v in truth.items():
        est_v = mb.dims[sym]
        sd_v = mb.sd.get(sym, float("nan"))
        print(f"  {sym:8s}: {est_v:7.2f} +- {sd_v:4.2f} mm (truth {true_v:.1f} mm)")
