"""Launch the Facade-style Dioptrice Workbench on a synthetic rendered scene.

Generates shaded PNG photographs, calibration reference coordinates, a
parametric box-and-cylinder model specification, held-out distance checks, and
initial mark files in a temporary directory (without modifying the repository),
then starts ``dioptrice ui`` so you can explore the interface immediately.

Usage:
    python examples/demo_ui.py
    python examples/demo_ui.py --photos-only
    python examples/demo_ui.py --no-marks
    python examples/demo_ui.py --out-dir /tmp/my-demo --port 8770
    python examples/demo_ui.py --no-serve
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from box_and_cylinder import EXAMPLE_SPEC_DICT, build_example_spec
from dioptrice import marks, model, refobj
from dioptrice.ui import serve_workbench


def _render_synthetic_photo(
    width: int,
    height: int,
    rvec: np.ndarray,
    t: np.ndarray,
    f_px: float,
    pp_offset: tuple[float, float],
    spec: model.ModelSpec,
    truth_dims: dict[str, float],
    pose_true: tuple[np.ndarray, np.ndarray],
    ref_pts: dict[str, np.ndarray],
) -> np.ndarray:
    """Render a crisp studio-style BGR image of the plate and box+cylinder assembly."""
    img = np.empty((height, width, 3), dtype=np.uint8)
    grad = np.linspace(46, 26, height, dtype=np.uint8)[:, None]
    img[:, :, 0] = grad + 14
    img[:, :, 1] = grad + 6
    img[:, :, 2] = grad

    R_cam, _ = cv2.Rodrigues(rvec)
    frames = model.primitive_frames(spec, truth_dims)
    R_obj, t_obj = pose_true

    # Draw calibration plate board at z = 0 behind targets
    board = np.array(
        [
            [-280.0, -180.0, 0.0],
            [280.0, -180.0, 0.0],
            [280.0, 180.0, 0.0],
            [-280.0, 180.0, 0.0],
        ],
        dtype=float,
    )
    qb, zb = refobj.project_pinhole(board, rvec, t, f_px, width, height, pp_offset)
    if np.all(zb > 10.0):
        pts_i = np.round(qb).astype(np.int32)
        cv2.fillConvexPoly(img, pts_i, (78, 72, 66), lineType=cv2.LINE_AA)
        cv2.polylines(img, [pts_i], True, (130, 125, 118), 2, lineType=cv2.LINE_AA)

    for fid, X in sorted(ref_pts.items()):
        q, z = refobj.project_pinhole(X.reshape(1, 3), rvec, t, f_px, width, height, pp_offset)
        if z[0] > 10.0 and 0 <= q[0, 0] < width and 0 <= q[0, 1] < height:
            c_pt = (int(round(q[0, 0])), int(round(q[0, 1])))
            cv2.circle(img, c_pt, 7, (230, 225, 215), -1, lineType=cv2.LINE_AA)
            cv2.circle(img, c_pt, 2, (40, 90, 180), -1, lineType=cv2.LINE_AA)

    # Collect polygon faces for base box and column cylinder, depth-sorted in camera Z
    faces: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
    light = np.array([0.45, -0.65, -0.6], dtype=float)
    light /= np.linalg.norm(light)

    def _add_poly(pts_w: np.ndarray, base_bgr: tuple[int, int, int]) -> None:
        pc = (R_cam @ pts_w.T).T + t
        if np.any(pc[:, 2] <= 10.0):
            return
        n_vec = np.cross(pts_w[1] - pts_w[0], pts_w[2] - pts_w[0])
        nl = float(np.linalg.norm(n_vec))
        shade = 0.45 + 0.55 * abs(float((n_vec / nl) @ light)) if nl > 1e-9 else 0.7
        col = tuple(int(min(255, max(0, c * shade))) for c in base_bgr)
        uv, _ = refobj.project_pinhole(pts_w, rvec, t, f_px, width, height, pp_offset)
        faces.append((float(np.mean(pc[:, 2])), np.round(uv).astype(np.int32), col))

    # Base box
    Rp, tp = frames["base"]
    Rw = R_obj @ Rp
    tw = R_obj @ tp + t_obj
    sb = model.primitive_size(spec, truth_dims, "base") / 2.0
    corners = np.array(
        [[sx * sb[0], sy * sb[1], sz * sb[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )
    cw = (Rw @ corners.T).T + tw
    for quad in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        _add_poly(cw[list(quad)], (115, 160, 105))

    # Column cylinder (20-gon prism)
    Rp, tp = frames["column"]
    Rw = R_obj @ Rp
    tw = R_obj @ tp + t_obj
    sc = model.primitive_size(spec, truth_dims, "column") / 2.0
    n_seg = 20
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    bot_w = (Rw @ np.column_stack([sc[0] * np.cos(ang), sc[1] * np.sin(ang), np.full(n_seg, -sc[2])]).T).T + tw
    top_w = (Rw @ np.column_stack([sc[0] * np.cos(ang), sc[1] * np.sin(ang), np.full(n_seg, sc[2])]).T).T + tw
    _add_poly(bot_w[::-1], (155, 150, 110))
    _add_poly(top_w, (175, 170, 125))
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        _add_poly(np.array([bot_w[k], bot_w[kn], top_w[kn], top_w[k]]), (145, 155, 130))

    faces.sort(key=lambda item: -item[0])
    for _, poly_i, col in faces:
        cv2.fillConvexPoly(img, poly_i, col, lineType=cv2.LINE_AA)
        cv2.polylines(img, [poly_i], True, (35, 45, 35), 1, lineType=cv2.LINE_AA)

    return img


def prepare_demo_project(
    out_dir: str | Path,
    *,
    seed: int = 2026,
    noise_px: float = 0.6,
    image_size: tuple[int, int] = (1600, 1200),
    include_marks: bool = True,
    photos_only: bool = False,
) -> dict[str, Path | None]:
    """Populate ``out_dir`` with synthetic PNG photos and optional model/ref/marks."""
    root = Path(out_dir).resolve()
    photos_dir = root / "photos"
    marks_dir = root / "box_cylinder-marks"
    if marks_dir.exists() and (photos_only or not include_marks):
        shutil.rmtree(marks_dir)
    if (root / "default-marks").exists() and photos_only:
        shutil.rmtree(root / "default-marks")
    photos_dir.mkdir(parents=True, exist_ok=True)
    if not photos_only:
        marks_dir.mkdir(parents=True, exist_ok=True)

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
    ref_xyz = {k: f.xyz for k, f in ref_feats.items()}
    all_pts = {**ref_xyz, **obj_pts}
    cloud = np.asarray(list(all_pts.values()), dtype=float)
    centroid = cloud.mean(axis=0)
    radius = float(np.max(np.linalg.norm(cloud - centroid, axis=1)))

    rng = np.random.default_rng(seed)
    w, h = image_size
    f_vals = np.geomspace(800.0, 3200.0, 8)
    rng.shuffle(f_vals)

    for idx, f_px in enumerate(f_vals):
        ox = float(rng.uniform(-0.05 * w, 0.05 * w))
        oy = float(rng.uniform(-0.05 * h, 0.05 * h))
        az = float(rng.uniform(-1.05, 1.05))
        el = float(rng.uniform(-0.65, 0.65))
        direction = np.array(
            [math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)]
        )
        dist = 1.45 * radius * float(f_px) / (0.38 * min(w, h))
        eye = centroid + dist * direction
        fwd = centroid - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, -1.0, 0.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])
        t = -R @ eye
        rvec = cv2.Rodrigues(R)[0].ravel()

        photo_id = f"shot_{idx:02d}"
        img = _render_synthetic_photo(
            w, h, rvec, t, float(f_px), (ox, oy), spec, truth_dims, pose_true, ref_xyz
        )
        cv2.imwrite(str(photos_dir / f"{photo_id}.png"), img)

        pts_marks: dict[str, marks.PointMark] = {}
        states: dict[str, marks.FeatureState] = {}
        for fid, X in all_pts.items():
            if idx >= 6 and fid.startswith("REF:"):
                states[fid] = marks.FeatureState.NOT_VISIBLE
                continue
            uv, z = refobj.project_pinhole(X.reshape(1, 3), rvec, t, float(f_px), w, h, (ox, oy))
            if z[0] > 10.0 and 0.0 <= uv[0, 0] < w and 0.0 <= uv[0, 1] < h:
                noisy = uv[0] + rng.normal(0.0, noise_px, size=2)
                pts_marks[fid] = marks.PointMark(id=fid, x=float(noisy[0]), y=float(noisy[1]))
                states[fid] = marks.FeatureState.PLACED
            else:
                states[fid] = marks.FeatureState.NOT_VISIBLE

        edge_marks: dict[str, marks.EdgeMark] = {}
        for eid, (p0, p1) in obj_edges.items():
            uv, z = refobj.project_pinhole(np.vstack([p0, p1]), rvec, t, float(f_px), w, h, (ox, oy))
            if np.all(z > 10.0) and np.all(
                (uv[:, 0] >= 0.0) & (uv[:, 0] < w) & (uv[:, 1] >= 0.0) & (uv[:, 1] < h)
            ):
                noisy_seg = uv + rng.normal(0.0, noise_px, size=(2, 2))
                edge_marks[eid] = marks.EdgeMark(id=eid, points=noisy_seg)
                states[eid] = marks.FeatureState.PLACED
            else:
                states[eid] = marks.FeatureState.NOT_VISIBLE

        mf = marks.MarkFile(
            photo_id=photo_id,
            feature_set="box_cylinder",
            width=w,
            height=h,
            points=pts_marks,
            edges=edge_marks,
            states=states,
        )
        if include_marks and not photos_only:
            marks.save_mark_file(mf, marks_dir / f"box_cylinder-marks-{photo_id}.json")

    if photos_only:
        for stale in (root / "model.json", root / "ref.json", root / "checks.json"):
            if stale.exists():
                stale.unlink()
        return {
            "project_root": root,
            "photos_dir": photos_dir,
            "marks_dir": None,
            "model_path": None,
            "ref_path": None,
            "checks_path": None,
        }

    model_path = root / "model.json"
    ref_path = root / "ref.json"
    checks_path = root / "checks.json"
    model_path.write_text(json.dumps(EXAMPLE_SPEC_DICT, indent=1) + "\n", encoding="utf-8")
    refobj.save_reference_object(reference, ref_path)
    checks_payload = [
        {
            "name": "base_w (c--- to c+--)",
            "point_a": model.feature_id("ASSY", "base", "c---"),
            "point_b": model.feature_id("ASSY", "base", "c+--"),
            "expected_mm": truth_dims["base_w"],
            "tolerance_mm": 3.5,
        },
        {
            "name": "cyl_d (r-x+z to r+x+z)",
            "point_a": model.feature_id("ASSY", "column", "r-x+z"),
            "point_b": model.feature_id("ASSY", "column", "r+x+z"),
            "expected_mm": truth_dims["cyl_d"],
            "tolerance_mm": 3.5,
        },
    ]
    checks_path.write_text(json.dumps(checks_payload, indent=1) + "\n", encoding="utf-8")

    return {
        "project_root": root,
        "photos_dir": photos_dir,
        "marks_dir": marks_dir,
        "model_path": model_path,
        "ref_path": ref_path,
        "checks_path": checks_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate and open a synthetic Dioptrice UI demo")
    parser.add_argument(
        "--out-dir",
        default=str(Path(tempfile.gettempdir()) / "dioptrice-demo"),
        help="Directory where demo photos, model, ref, and marks are written",
    )
    parser.add_argument(
        "--photos-only",
        action="store_true",
        help="Start from only the rendered photos (no model, reference, or marks) for manual point/edge picking",
    )
    parser.add_argument(
        "--no-marks",
        action="store_true",
        help="Keep model.json and ref.json loaded, but start with empty marks so you place features manually",
    )
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-serve", action="store_true", help="Only write files; do not start server")
    args = parser.parse_args(argv)

    paths = prepare_demo_project(
        args.out_dir,
        include_marks=not args.no_marks,
        photos_only=args.photos_only,
    )
    print(f"Prepared Dioptrice UI demo project in: {paths['project_root']}")
    if args.photos_only:
        print("Mode: photos-only (select Point (P) or Edge (E) and click to pick features manually)")
    elif args.no_marks:
        print("Mode: unmarked (model + reference loaded; pick features manually)")
    if args.no_serve:
        return 0

    from dioptrice.cli import _load_checks_json

    chk_specs = (
        _load_checks_json(paths["checks_path"])
        if paths["checks_path"] is not None
        else ()
    )
    serve_workbench(
        project_root=paths["project_root"],  # type: ignore[arg-type]
        image_dir=paths["photos_dir"],
        marks_paths=[paths["marks_dir"]] if paths["marks_dir"] is not None else (),
        model_path=paths["model_path"],
        ref_path=paths["ref_path"],
        check_specs=chk_specs,
        solve_out=paths["project_root"] / "solve.json",  # type: ignore[operator]
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
