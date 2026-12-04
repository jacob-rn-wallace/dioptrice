"""Synthetic-scene generator and truth-comparison helpers for Dioptrice tests.

Frame convention (right-handed millimetres, pixels):
- World coordinates X are in millimetres (e.g. reference frame or object frame).
- Camera extrinsics (R, t) map world to camera: X_cam = R @ X + t, with camera
  centre C = -R.T @ t and forward optical axis +Z_cam.
- Image projection uses pinhole intrinsics (f_px, cx, cy) where:
    cx = width / 2 + pp_offset[0], cy = height / 2 + pp_offset[1],
    u = f_px * X_cam[0] / X_cam[2] + cx,
    v = f_px * X_cam[1] / X_cam[2] + cy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class SyntheticCamera:
    """Ground-truth pinhole camera with off-centre principal point."""

    name: str
    width: int
    height: int
    f_px: float
    pp_offset: tuple[float, float]
    rvec: np.ndarray
    t: np.ndarray

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, dtype=float))[0]

    @property
    def centre(self) -> np.ndarray:
        R = self.R
        return -R.T @ np.asarray(self.t, dtype=float)

    @property
    def K(self) -> np.ndarray:
        cx = self.width / 2.0 + self.pp_offset[0]
        cy = self.height / 2.0 + self.pp_offset[1]
        return np.array(
            [[self.f_px, 0.0, cx], [0.0, self.f_px, cy], [0.0, 0.0, 1.0]],
            dtype=float,
        )


@dataclass(frozen=True)
class SyntheticBox:
    """Ground-truth axis-aligned or posed 3D box in millimetres."""

    name: str
    size: tuple[float, float, float]
    R: np.ndarray
    t: np.ndarray

    def corners(self) -> dict[str, np.ndarray]:
        """Return the 8 corners keyed by 'c+++' .. 'c---'."""
        sx, sy, sz = self.size
        out: dict[str, np.ndarray] = {}
        for ix, sx_char in ((-1, "-"), (1, "+")):
            for iy, sy_char in ((-1, "-"), (1, "+")):
                for iz, sz_char in ((-1, "-"), (1, "+")):
                    local = np.array([ix * sx / 2.0, iy * sy / 2.0, iz * sz / 2.0])
                    out[f"c{sx_char}{sy_char}{sz_char}"] = self.R @ local + self.t
        return out

    def face_centres(self) -> dict[str, np.ndarray]:
        """Return the 6 face centres keyed by 'f+x', 'f-x', ..."""
        sx, sy, sz = self.size
        half = (sx / 2.0, sy / 2.0, sz / 2.0)
        axes = ("x", "y", "z")
        out: dict[str, np.ndarray] = {}
        for i, ax in enumerate(axes):
            for sign, ch in ((-1.0, "-"), (1.0, "+")):
                local = np.zeros(3)
                local[i] = sign * half[i]
                out[f"f{ch}{ax}"] = self.R @ local + self.t
        return out

    def edges(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return the 12 edges as {edge_id: (p0_3d, p1_3d)}."""
        c = self.corners()
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Edges parallel to local x, y, z
        for sy_ch in ("-", "+"):
            for sz_ch in ("-", "+"):
                a, b = f"c-{sy_ch}{sz_ch}", f"c+{sy_ch}{sz_ch}"
                out[f"ex_{sy_ch}{sz_ch}"] = (c[a], c[b])
        for sx_ch in ("-", "+"):
            for sz_ch in ("-", "+"):
                a, b = f"c{sx_ch}-{sz_ch}", f"c{sx_ch}+{sz_ch}"
                out[f"ey_{sx_ch}{sz_ch}"] = (c[a], c[b])
        for sx_ch in ("-", "+"):
            for sy_ch in ("-", "+"):
                a, b = f"c{sx_ch}{sy_ch}-", f"c{sx_ch}{sy_ch}+"
                out[f"ez_{sx_ch}{sy_ch}"] = (c[a], c[b])
        return out


@dataclass
class SyntheticScene:
    """Complete synthetic test scene with ground truth and noisy 2D marks."""

    reference_points: dict[str, np.ndarray]
    object_points: dict[str, np.ndarray]
    object_edges: dict[str, tuple[np.ndarray, np.ndarray]]
    boxes: list[SyntheticBox]
    heldout_checks: dict[str, tuple[str, str, float]]
    cameras: list[SyntheticCamera]
    observations: dict[str, dict] = field(default_factory=dict)


def project_points(
    camera: SyntheticCamera, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into pixel coordinates and camera depths."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    X_cam = pts @ camera.R.T + camera.t
    z = X_cam[:, 2]
    cx = camera.width / 2.0 + camera.pp_offset[0]
    cy = camera.height / 2.0 + camera.pp_offset[1]
    u = camera.f_px * X_cam[:, 0] / z + cx
    v = camera.f_px * X_cam[:, 1] / z + cy
    return np.column_stack([u, v]), z


def _look_at(
    eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build (R, t) with +Z_cam pointing from eye toward target."""
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up_hint)
    if np.linalg.norm(right) < 1e-8:
        up_hint = np.array([1.0, 0.0, 0.0])
        right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.vstack([right, down, forward])
    t = -R @ eye
    return R, t


def make_planar_reference_plate(
    nx: int = 4,
    ny: int = 3,
    pitch_x: float = 120.0,
    pitch_y: float = 100.0,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, np.ndarray]:
    """Return a planar grid of reference features at z = origin[2] (mm)."""
    ox, oy, oz = origin
    pts: dict[str, np.ndarray] = {}
    x0 = ox - 0.5 * (nx - 1) * pitch_x
    y0 = oy - 0.5 * (ny - 1) * pitch_y
    for iy in range(ny):
        for ix in range(nx):
            pts[f"REF:P_{iy}_{ix}"] = np.array(
                [x0 + ix * pitch_x, y0 + iy * pitch_y, oz], dtype=float
            )
    return pts


def make_random_boxes(
    seed: int = 0,
    n_boxes: int = 2,
    size_range: tuple[float, float] = (80.0, 450.0),
    offset: tuple[float, float, float] = (0.0, 0.0, 260.0),
) -> tuple[list[SyntheticBox], dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[str, str, float]]]:
    """Create random posed boxes (root + attached siblings) and ground-truth features."""
    rng = np.random.default_rng(seed)
    boxes: list[SyntheticBox] = []
    points: dict[str, np.ndarray] = {}
    edges: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    checks: dict[str, tuple[str, str, float]] = {}

    prev_box: SyntheticBox | None = None
    for idx in range(n_boxes):
        size = tuple(float(v) for v in rng.uniform(size_range[0], size_range[1], size=3))
        if prev_box is None:
            rvec = rng.normal(0.0, 0.25, size=3)
            R = cv2.Rodrigues(rvec)[0]
            t = np.asarray(offset, dtype=float)
        else:
            # Attach along +Z face of previous box with a random twist about Z
            twist = float(rng.uniform(-math.pi, math.pi))
            R_twist = cv2.Rodrigues(np.array([0.0, 0.0, twist]))[0]
            R = prev_box.R @ R_twist
            t = prev_box.t + prev_box.R @ np.array(
                [0.0, 0.0, (prev_box.size[2] + size[2]) / 2.0]
            )
        box = SyntheticBox(name=f"B{idx}", size=size, R=R, t=t)
        boxes.append(box)
        for cname, X in box.corners().items():
            points[f"OBJ:{box.name}_{cname}"] = X
        for fname, X in box.face_centres().items():
            points[f"OBJ:{box.name}_{fname}"] = X
        for ename, seg in box.edges().items():
            edges[f"OBJ:{box.name}_{ename}"] = seg

        # Record true dimensions as held-out checks
        checks[f"{box.name}_sx"] = (f"OBJ:{box.name}_c---", f"OBJ:{box.name}_c+--", size[0])
        checks[f"{box.name}_sy"] = (f"OBJ:{box.name}_c---", f"OBJ:{box.name}_c-+-", size[1])
        checks[f"{box.name}_sz"] = (f"OBJ:{box.name}_c---", f"OBJ:{box.name}_c--+", size[2])
        prev_box = box

    return boxes, points, edges, checks


def make_random_cameras(
    target_points: np.ndarray,
    n_cameras: int = 12,
    seed: int = 0,
    focal_range: tuple[float, float] = (700.0, 15000.0),
    image_size: tuple[int, int] = (2400, 1800),
    pp_frac: float = 0.08,
    fill: float = 1.0,
) -> list[SyntheticCamera]:
    """Generate random cameras looking at target_points across [700, 15000] px focal lengths."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(target_points, dtype=float).reshape(-1, 3)
    centroid = pts.mean(axis=0)
    radius = float(np.max(np.linalg.norm(pts - centroid, axis=1)))
    radius = max(radius, 100.0)
    w, h = image_size
    half_min = 0.42 * fill * min(w, h)  # fill > 1 frames the target larger (marks reach the image corners)

    cameras: list[SyntheticCamera] = []
    for i in range(n_cameras):
        # Log-uniform focal length so wide and telephoto views are both sampled
        f_px = float(np.exp(rng.uniform(np.log(focal_range[0]), np.log(focal_range[1]))))
        ox = float(rng.uniform(-pp_frac * w, pp_frac * w))
        oy = float(rng.uniform(-pp_frac * h, pp_frac * h))

        # Place camera on the -Z hemisphere (front of plate) at an oblique angle
        az = float(rng.uniform(-1.15, 1.15))
        el = float(rng.uniform(-0.75, 0.75))
        direction = np.array(
            [math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)]
        )
        # Ensure all target points fit inside the sensor considering pp_offset
        margin = max(abs(ox), abs(oy))
        usable_half = max(half_min - margin, 0.22 * min(w, h))
        dist_min = 1.35 * radius * f_px / usable_half
        dist = float(dist_min * rng.uniform(1.05, 1.45))

        look_target = centroid + rng.normal(0.0, 0.05 * radius, size=3)
        eye = look_target + dist * direction
        roll = float(rng.uniform(-0.25, 0.25))
        up_hint = np.array([math.sin(roll), -math.cos(roll), 0.0])
        R, t = _look_at(eye, look_target, up_hint)
        rvec = cv2.Rodrigues(R)[0].ravel()
        cameras.append(
            SyntheticCamera(
                name=f"cam_{i:03d}",
                width=w,
                height=h,
                f_px=f_px,
                pp_offset=(ox, oy),
                rvec=rvec,
                t=t,
            )
        )
    return cameras


def observe_scene(
    cameras: Iterable[SyntheticCamera],
    points_3d: dict[str, np.ndarray],
    edges_3d: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    noise_px: float = 1.0,
    seed: int = 0,
    drop_prob: float = 0.0,
    occluders: np.ndarray | None = None,
    min_edge_px: float = 40.0,
) -> dict[str, dict]:
    """Generate noisy 2D point and edge-segment marks for each camera."""
    rng = np.random.default_rng(seed)
    keys = sorted(points_3d)
    pts_arr = np.array([points_3d[k] for k in keys], dtype=float) if keys else np.zeros((0, 3))
    edges_3d = edges_3d or {}
    edge_keys = sorted(edges_3d)

    out: dict[str, dict] = {}
    for cam in cameras:
        cam_points: dict[str, dict] = {}
        if len(keys):
            uv, z = project_points(cam, pts_arr)
            for idx, k in enumerate(keys):
                x, y = float(uv[idx, 0]), float(uv[idx, 1])
                in_frame = z[idx] > 1.0 and 0.0 <= x < cam.width and 0.0 <= y < cam.height
                if in_frame and rng.random() >= drop_prob:
                    nx, ny = rng.normal(0.0, noise_px, size=2)
                    cam_points[k] = {
                        "x": float(x + nx),
                        "y": float(y + ny),
                        "visible": True,
                        "pending": False,
                    }
                else:
                    cam_points[k] = {"visible": False, "pending": False}

        cam_edges: dict[str, dict] = {}
        for ek in edge_keys:
            p0, p1 = edges_3d[ek]
            if occluders is not None:  # a real photograph shows only the unoccluded part of an edge
                run = visible_run(cam, np.asarray(p0, float), np.asarray(p1, float), occluders)
                if run is None or np.linalg.norm(run[1] - run[0]) < min_edge_px or rng.random() < drop_prob:
                    cam_edges[ek] = {"visible": False, "pending": False}
                    continue
                noisy = np.vstack(run) + rng.normal(0.0, noise_px, size=(2, 2))
                cam_edges[ek] = {
                    "visible": True, "pending": False,
                    "points": [{"x": float(noisy[0, 0]), "y": float(noisy[0, 1])}, {"x": float(noisy[1, 0]), "y": float(noisy[1, 1])}],
                }
                continue
            seg_uv, seg_z = project_points(cam, np.vstack([p0, p1]))
            ok = np.all(seg_z > 1.0) and np.all(
                (seg_uv[:, 0] >= 0.0)
                & (seg_uv[:, 0] < cam.width)
                & (seg_uv[:, 1] >= 0.0)
                & (seg_uv[:, 1] < cam.height)
            )
            if ok and rng.random() >= drop_prob:
                noisy = seg_uv + rng.normal(0.0, noise_px, size=(2, 2))
                cam_edges[ek] = {
                    "visible": True,
                    "pending": False,
                    "points": [
                        {"x": float(noisy[0, 0]), "y": float(noisy[0, 1])},
                        {"x": float(noisy[1, 0]), "y": float(noisy[1, 1])},
                    ],
                }
            else:
                cam_edges[ek] = {"visible": False, "pending": False}

        out[cam.name] = {
            "width": cam.width,
            "height": cam.height,
            "points": cam_points,
            "edges": cam_edges,
        }
    return out


def make_synthetic_scene(
    seed: int = 42,
    n_cameras: int = 12,
    n_boxes: int = 2,
    noise_px: float = 1.0,
    focal_range: tuple[float, float] = (700.0, 15000.0),
) -> SyntheticScene:
    """Build a complete synthetic scene with reference plate, boxes, cameras, and marks."""
    if not (0.0 <= noise_px <= 5.0):
        raise ValueError(f"noise_px out of expected range: {noise_px}")
    ref_pts = make_planar_reference_plate()
    boxes, obj_pts, obj_edges, checks = make_random_boxes(seed=seed, n_boxes=n_boxes)
    all_pts = {**ref_pts, **obj_pts}
    pts_array = np.array(list(all_pts.values()), dtype=float)
    cameras = make_random_cameras(
        pts_array,
        n_cameras=n_cameras,
        seed=seed + 1000,
        focal_range=focal_range,
    )
    observations = observe_scene(
        cameras, all_pts, obj_edges, noise_px=noise_px, seed=seed + 2000
    )
    return SyntheticScene(
        reference_points=ref_pts,
        object_points=obj_pts,
        object_edges=obj_edges,
        boxes=boxes,
        heldout_checks=checks,
        cameras=cameras,
        observations=observations,
    )


def compare_scalar(
    estimate: float,
    truth: float,
    abs_tol: float,
    sd: float | None = None,
    max_sigmas: float | None = None,
) -> dict[str, float | bool | None]:
    """Compare a recovered scalar against ground truth and optional sigma bound."""
    err = float(estimate - truth)
    abs_err = abs(err)
    rel_err = abs_err / abs(truth) if truth != 0.0 else math.inf
    z_score = (abs_err / sd) if (sd is not None and sd > 0.0) else None
    ok = abs_err <= abs_tol
    if max_sigmas is not None and z_score is not None:
        ok = ok and (z_score <= max_sigmas)
    return {
        "estimate": float(estimate),
        "truth": float(truth),
        "error": err,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "sd": sd,
        "z_score": z_score,
        "ok": ok,
    }


def compare_points_3d(
    estimated: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    max_rms_mm: float,
) -> dict[str, float | bool | int]:
    """Compare recovered 3D points against truth for shared keys."""
    shared = sorted(set(estimated) & set(truth))
    if not shared:
        return {"count": 0, "rms_mm": math.inf, "max_mm": math.inf, "ok": False}
    errs = np.array(
        [np.linalg.norm(np.asarray(estimated[k]) - np.asarray(truth[k])) for k in shared]
    )
    rms = float(np.sqrt(np.mean(errs**2)))
    mx = float(np.max(errs))
    return {"count": len(shared), "rms_mm": rms, "max_mm": mx, "ok": rms <= max_rms_mm}


def compare_cameras(
    estimated: dict[str, SyntheticCamera],
    truth: list[SyntheticCamera],
    max_centre_rel_err: float = 0.05,
    max_f_rel_err: float = 0.05,
    max_rot_deg: float = 2.0,
) -> dict[str, float | bool | int]:
    """Compare recovered cameras against ground truth."""
    truth_map = {c.name: c for c in truth}
    shared = sorted(set(estimated) & set(truth_map))
    if not shared:
        return {"count": 0, "ok": False}
    centre_rels, f_rels, rot_degs = [], [], []
    for name in shared:
        est, tr = estimated[name], truth_map[name]
        dist = max(float(np.linalg.norm(tr.centre)), 1e-6)
        centre_rels.append(float(np.linalg.norm(est.centre - tr.centre) / dist))
        f_rels.append(abs(est.f_px - tr.f_px) / tr.f_px)
        dR = est.R @ tr.R.T
        rot_rad = float(np.linalg.norm(cv2.Rodrigues(dR)[0]))
        rot_degs.append(float(np.degrees(rot_rad)))
    max_c = max(centre_rels)
    max_f = max(f_rels)
    max_r = max(rot_degs)
    ok = max_c <= max_centre_rel_err and max_f <= max_f_rel_err and max_r <= max_rot_deg
    return {
        "count": len(shared),
        "max_centre_rel_err": max_c,
        "max_f_rel_err": max_f,
        "max_rot_deg": max_r,
        "ok": ok,
    }


def outline_clicks(poly: np.ndarray, n: int, z: np.ndarray | None = None):
    """``n`` points spaced evenly by arc length along a closed polygon (like clicks along an outline).

    With per-vertex depths ``z`` returns ``(points, depths)``, depths interpolated along the polygon.
    """
    P = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, s[-1], n, endpoint=False) + 0.5 * s[-1] / n
    pts = np.column_stack([np.interp(targets, s, P[:, 0]), np.interp(targets, s, P[:, 1])])
    if z is None:
        return pts
    zz = np.concatenate([z, z[:1]])
    return pts, np.interp(targets, s, zz)


# ---------------------------------------------------------------------------
# Occlusion: only the visible part of an edge can be marked in a real photograph
# ---------------------------------------------------------------------------


def scene_triangles(spec, dims, exclude=()) -> np.ndarray:
    """Faces of a ``dioptrice.model.ModelSpec`` as triangles ``(N, 3, 3)`` in the model frame.

    Primitives named in ``exclude`` are left out (a solid never occludes its own outline).
    """
    from dioptrice import model

    frames = model.primitive_frames(spec, dims)
    tris: list[np.ndarray] = []
    for name, prim in spec.primitives.items():
        if name in exclude:
            continue
        R, t = frames[name]
        if prim.kind == "box":
            h = model.primitive_size(spec, dims, name) / 2.0
            c = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            polys = [c[list(q)] for q in quads]
        else:
            polys = model.primitive_faces(spec, dims, name)
        for poly in polys:
            for i in range(1, len(poly) - 1):
                tris.append(np.array([poly[0], poly[i], poly[i + 1]]) @ R.T + t)
    return np.asarray(tris, dtype=float)


def blocked(origin: np.ndarray, targets: np.ndarray, tris: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """True for each target whose line of sight from ``origin`` crosses a triangle strictly before it."""
    d = np.asarray(targets, float) - origin
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    pvec = np.cross(d[:, None, :], e2[None])
    det = np.einsum("tk,mtk->mt", e1, pvec)
    ok = np.abs(det) > 1e-12
    inv = 1.0 / np.where(ok, det, 1.0)
    tvec = origin - tris[:, 0]
    u = np.einsum("tk,mtk->mt", tvec, pvec) * inv
    qvec = np.cross(tvec, e1)
    v = np.einsum("mk,tk->mt", d, qvec) * inv
    t = (np.einsum("tk,tk->t", e2, qvec))[None] * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 1.0 - tol)
    return hit.any(axis=1)


def visible_run(cam, p0, p1, tris, n: int = 80, margin_px: float = 6.0):
    """Longest part of the segment ``p0 p1`` that is in front of the camera, in frame and unoccluded.

    Returns ``(q0, q1)`` pixel endpoints, or ``None``.
    """
    s = np.linspace(0.0, 1.0, n)
    P = p0[None] + s[:, None] * (p1 - p0)[None]
    uv, z = project_points(cam, P)
    ok = (z > 1.0) & (uv[:, 0] > margin_px) & (uv[:, 0] < cam.width - margin_px) & (uv[:, 1] > margin_px) & (uv[:, 1] < cam.height - margin_px)
    ok &= ~blocked(cam.centre, P, tris)
    best, start = (0, -1), None
    for i, flag in enumerate(list(ok) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best[0]:
                best = (i - start, start)
            start = None
    if best[0] < 3:
        return None
    a, b = best[1], best[1] + best[0] - 1
    return uv[a].copy(), uv[b].copy()


def visible_clicks(cam, pixels: np.ndarray, other_tris: np.ndarray, depths: np.ndarray, tol: float = 0.01) -> np.ndarray:
    """Mask of clicked outline pixels not hidden behind another solid.

    ``depths`` are the camera-axis depths of the outline points that were clicked. A click is hidden
    when its viewing ray crosses a face of ``other_tris`` clearly in front of that point (more than
    ``tol`` of the way); contact between two solids (a cone on its cylinder) is not hiding.
    """
    if len(other_tris) == 0:
        return np.ones(len(pixels), dtype=bool)
    K = cam.K
    rays = np.column_stack([(pixels[:, 0] - K[0, 2]) / K[0, 0], (pixels[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(pixels))])
    targets = cam.centre[None] + (rays @ cam.R) * np.asarray(depths, float)[:, None]  # point at that depth on each ray
    return ~blocked(cam.centre, targets, other_tris, tol=tol)


def calibration_problems(res, truth, symbols, rel_tol: float = 0.04, abs_tol: float = 2.0, max_sigmas: float = 4.0):
    """Symbols whose answer is wrong without being flagged as uncertain.

    A dimension is *flagged* when its standard deviation is infinite or above a quarter of its
    value (the solver says it is not determined or weak). An unflagged dimension must be within
    ``max_sigmas`` standard deviations and within ``rel_tol * truth + abs_tol`` of the truth.
    """
    bad = []
    for sym in symbols:
        sd, v = res.sd.get(sym), res.dims[sym]
        if sd is None or not np.isfinite(sd) or sd > 0.25 * v:
            continue
        err = abs(v - truth[sym])
        if err > max_sigmas * sd or err > rel_tol * truth[sym] + abs_tol:
            bad.append((sym, round(v, 3), truth[sym], round(float(sd), 3)))
    return bad


def flagged_symbols(res, symbols):
    """Symbols the solver reports as not determined or weak."""
    out = []
    for sym in symbols:
        sd, v = res.sd.get(sym), res.dims[sym]
        if sd is None or not np.isfinite(sd) or sd > 0.25 * v:
            out.append(sym)
    return out


def mislink_edges(mark_files, n: int, seed: int):
    """Copies of ``mark_files`` with ``n`` straight-edge marks reassigned to another edge id.

    Returns ``(new_files, wrong)`` where ``wrong`` maps ``(photo, wrong_id)`` to the true id.
    """
    from dioptrice import marks

    rng = np.random.default_rng(seed)
    cands = [(i, k) for i, mf in enumerate(mark_files) for k in mf.edges if not k.endswith("limb")]
    ids = sorted({k for _, k in cands})
    out = [
        marks.MarkFile(
            photo_id=m.photo_id, feature_set=m.feature_set, width=m.width, height=m.height,
            points=dict(m.points), edges=dict(m.edges), states=dict(m.states),
            point_states=dict(m.point_states), edge_states=dict(m.edge_states), metadata=dict(m.metadata),
        )
        for m in mark_files
    ]
    wrong = {}
    for pi in rng.permutation(len(cands))[:n]:
        i, k = cands[pi]
        mf = out[i]
        pool = [x for x in ids if x != k and x not in mf.edges]
        if not pool:
            continue
        new = pool[rng.integers(len(pool))]
        em = mf.edges.pop(k)
        mf.edges[new] = marks.EdgeMark(id=new, points=em.points)
        wrong[(mf.photo_id, new)] = k
    return out, wrong


def round_side_clicks(cam, limb, rng, noise_px: float, other_tris=None, n: int = 6, margin: float = 0.08):
    """Clicks on the two straight silhouette sides of a cylinder or cone, as a person would place them.

    ``limb`` is a world-frame round-solid dict (``model.model_round_limbs``). For each side, ``n`` points
    are placed at random positions along the visible stretch (between ``margin`` and ``1 - margin`` of the
    generator), clicks hidden behind ``other_tris`` are dropped, noise is added, and a side with fewer than
    two clicks, or clicks outside the image, is not marked. Returns two entries, ``None`` for an unmarked
    side, in a random order (which mark is "side 1" is arbitrary in a real photograph).
    """
    from dioptrice import bundle

    geo = bundle._round_side_geometry(cam.R, cam.t, limb)
    if geo is None:
        return [None, None]
    out = []
    for j in rng.permutation(2):
        _n, P = geo[int(j)]
        tau = np.sort(rng.uniform(margin, 1.0 - margin, size=n))
        P3 = P[0] + tau[:, None] * (P[1] - P[0])  # camera frame
        uv = np.column_stack([
            cam.f_px * P3[:, 0] / P3[:, 2] + cam.width / 2.0 + cam.pp_offset[0],
            cam.f_px * P3[:, 1] / P3[:, 2] + cam.height / 2.0 + cam.pp_offset[1],
        ])
        keep = np.ones(len(uv), dtype=bool) if other_tris is None else visible_clicks(cam, uv, other_tris, P3[:, 2])
        if keep.sum() < 2:
            out.append(None)
            continue
        pick = uv[keep] + rng.normal(0.0, noise_px, size=(int(keep.sum()), 2))
        bad = np.any(pick[:, 0] < 0) or np.any(pick[:, 0] >= cam.width) or np.any(pick[:, 1] < 0) or np.any(pick[:, 1] >= cam.height)
        out.append(None if bad else pick)
    return out


def round_end_clicks(cam, limb, rng, noise_px: float, other_tris=None):
    """Clicks on the end faces of a cylinder or cone as a person could place them in one photograph.

    Returns ``{"f+y": xy, "f-y": xy, "rim+y": xy, "rim-y": xy}`` with ``None`` where a feature cannot be seen:
    an end-face centre is visible only when that face turns towards the camera (a cone's tip, whose face has
    radius zero, always is), a rim point is a random visible point of the end's circular edge (visible
    where the side or the end face turns towards the camera), and clicks hidden behind ``other_tris`` or
    outside the image are not made. ``limb`` is a world-frame round-solid dict.
    """
    R, t = cam.R, np.asarray(cam.t, dtype=float)
    cx, cy = cam.width / 2.0 + cam.pp_offset[0], cam.height / 2.0 + cam.pp_offset[1]
    up_w = np.asarray(limb["up"], dtype=float)
    a = np.cross(up_w, [0.0, 0.0, 1.0] if abs(up_w[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up_w, a)
    out: dict[str, np.ndarray | None] = {"f+y": None, "f-y": None, "rim+y": None, "rim-y": None}

    def project(P_w):
        Pc = R @ P_w + t
        return np.array([cam.f_px * Pc[0] / Pc[2] + cx, cam.f_px * Pc[1] / Pc[2] + cy]), float(Pc[2]), Pc

    def usable(uv, z):
        if z <= 1.0 or not (0.0 <= uv[0] < cam.width and 0.0 <= uv[1] < cam.height):
            return False
        return other_tris is None or bool(visible_clicks(cam, uv.reshape(1, 2), other_tris, np.array([z]))[0])

    for end, name, rname in ((1, "f+y", "rim+y"), (-1, "f-y", "rim-y")):
        radius = float(limb["r1"] if end > 0 else limb["r0"])
        c_w = np.asarray(limb["centre"], dtype=float) + end * 0.5 * float(limb["height"]) * up_w
        uv, z, Pc = project(c_w)
        to_cam = -Pc / np.linalg.norm(Pc)
        cap_faces_camera = float((R @ (end * up_w)) @ to_cam) > 0.05
        if (cap_faces_camera or radius <= 1e-9) and usable(uv, z):
            out[name] = uv + rng.normal(0.0, noise_px, size=2)
        if radius <= 1e-9:
            continue
        for _ in range(60):  # a random visible point of the rim
            th = rng.uniform(0.0, 2.0 * np.pi)
            rho = np.cos(th) * a + np.sin(th) * b
            uv, z, Pc = project(c_w + radius * rho)
            to_cam = -Pc / np.linalg.norm(Pc)
            if (float((R @ rho) @ to_cam) > 0.05 or cap_faces_camera) and usable(uv, z):
                out[rname] = uv + rng.normal(0.0, noise_px, size=2)
                break
    return out
