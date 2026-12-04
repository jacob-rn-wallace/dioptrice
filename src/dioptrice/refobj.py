"""Reference objects and initial camera pose/focal-length estimation.

A reference object is a named set of known 3D features (planar plate or 3D
points) belonging to a rigid group, with provenance tags and optional held-out
check flags.

Coordinate frames:
- Object/reference frame: right-handed 3D coordinates in millimetres.
- Camera frame: ``X_cam = R @ X_world + t`` with ``+Z_cam`` forward along the
  optical axis and camera centre ``C = -R.T @ t`` (millimetres).
- Image projection: ``u = f_px * X_cam[0] / X_cam[2] + width / 2 + pp_offset[0]``,
  ``v = f_px * X_cam[1] / X_cam[2] + height / 2 + pp_offset[1]`` (pixels,
  origin top-left).

Honest limits:
- Lens distortion is not modelled here (pose and conditioning use raw pixels); the bundle can solve per-camera radial terms.
- A single planar reference viewed nearly face-on (or a small 3D block viewed
  from far away) constrains focal length poorly; ``CameraPoseEstimate.f_ambiguous``
  flags when multiple focal lengths fit nearly equally well.
- Does not solve multi-photo bundles; see ``dioptrice.bundle``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

from dioptrice.marks import MarkFile


class ReferenceError(ValueError):
    """Raised when a reference object or pose fit is invalid or underconstrained."""


class SourceTag(str, Enum):
    """Provenance of a reference feature's coordinates."""

    STATED = "stated"
    DERIVED = "derived"
    MEASURED = "measured"


@dataclass(frozen=True)
class ReferenceFeature:
    """One named 3D reference feature in millimetres."""

    id: str
    xyz: np.ndarray
    source: SourceTag = SourceTag.STATED
    tolerance_mm: float | None = None
    group: str = "body"
    held_out: bool = False
    plane_id: str | None = None


@dataclass
class ReferenceObject:
    """Collection of known 3D features belonging to one rigid group."""

    name: str
    features: dict[str, ReferenceFeature] = field(default_factory=dict)
    group: str = "body"
    frame: str = "reference frame (mm)"

    def active_features(self) -> dict[str, ReferenceFeature]:
        """Return features used as anchors (``held_out is False``)."""
        return {k: f for k, f in self.features.items() if not f.held_out}

    def heldout_features(self) -> dict[str, ReferenceFeature]:
        """Return features held out of the solve for independent checks."""
        return {k: f for k, f in self.features.items() if f.held_out}

    def is_planar(
        self, feature_ids: Sequence[str] | None = None, tol_ratio: float = 1e-3
    ) -> bool:
        """Return True if the selected features lie in a single plane."""
        ids = list(feature_ids) if feature_ids is not None else list(self.active_features())
        if len(ids) <= 3:
            return True
        pts = np.asarray([self.features[k].xyz for k in ids], dtype=float)
        centered = pts - pts.mean(axis=0)
        sv = np.linalg.svd(centered, compute_uv=False)
        if sv[0] <= 1e-12:
            return True
        return bool(sv[2] <= tol_ratio * sv[0])

    def has_usable_coverage(
        self,
        observed_ids: Iterable[str],
        *,
        min_points: int | None = None,
        min_per_plane: int = 3,
    ) -> bool:
        """Return True when ``observed_ids`` adequately covers this reference object.

        When the active reference defines multiple distinct ``plane_id`` groups,
        requires at least ``min_per_plane`` observed features on every plane and
        at least ``min_points`` total (default ``7`` for multi-panel, ``6`` for
        3D non-planar, ``4`` for single-plane).
        """
        active = self.active_features()
        matched = [fid for fid in observed_ids if fid in active]
        planes = {f.plane_id for f in active.values() if f.plane_id is not None}
        if len(planes) > 1:
            req_total = 7 if min_points is None else min_points
            if len(matched) < req_total:
                return False
            for pid in planes:
                if sum(1 for fid in matched if active[fid].plane_id == pid) < min_per_plane:
                    return False
            return True
        if min_points is not None:
            return len(matched) >= min_points
        return len(matched) >= (4 if self.is_planar() else 6)


@dataclass
class CameraPoseEstimate:
    """Recovered camera pose, focal length, and conditioning diagnostics."""

    photo_id: str
    group: str
    method: str
    width: int
    height: int
    rvec: np.ndarray
    t: np.ndarray
    f_px: float
    pp_offset: tuple[float, float]
    rms_px: float
    rms_px2000: float
    n_points: int
    f_rel_sd: float | None = None
    loo_mean_px: float | None = None
    f_ambiguous: bool = False
    f_candidates: list[tuple[float, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def R(self) -> np.ndarray:
        """Rotation matrix ``R`` such that ``X_cam = R @ X_world + t``."""
        return cv2.Rodrigues(np.asarray(self.rvec, dtype=float))[0]

    @property
    def centre(self) -> np.ndarray:
        """Camera optical centre ``C = -R.T @ t`` in the reference frame (mm)."""
        R = self.R
        return -R.T @ np.asarray(self.t, dtype=float)


def parse_reference_dict(data: Mapping[str, Any]) -> ReferenceObject:
    """Parse an in-memory reference-object mapping into ``ReferenceObject``."""
    if not isinstance(data, Mapping):
        raise ReferenceError("Reference object payload must be a JSON object")
    name = str(data.get("name") or "reference")
    group = str(data.get("group") or "body")
    frame = str(data.get("frame") or "reference frame (mm)")
    raw_feats = data.get("features")
    if not isinstance(raw_feats, Mapping):
        raise ReferenceError("Reference object must define a 'features' mapping")

    feats: dict[str, ReferenceFeature] = {}
    for fid, item in raw_feats.items():
        if isinstance(item, Mapping):
            xyz_raw = item.get("xyz")
            if xyz_raw is None and "u" in item and "v" in item:
                xyz_raw = [item["u"], item["v"], item.get("z", 0.0)]
            if xyz_raw is None or len(xyz_raw) != 3:
                raise ReferenceError(f"Feature {fid!r} must have 3D 'xyz' coordinates")
            xyz = np.asarray(xyz_raw, dtype=float)
            src = SourceTag(item.get("source", SourceTag.STATED.value))
            tol = item.get("tolerance_mm")
            feats[fid] = ReferenceFeature(
                id=fid,
                xyz=xyz,
                source=src,
                tolerance_mm=float(tol) if tol is not None else None,
                group=str(item.get("group", group)),
                held_out=bool(item.get("held_out", False)),
                plane_id=item.get("plane_id"),
            )
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            feats[fid] = ReferenceFeature(
                id=fid, xyz=np.asarray(item, dtype=float), group=group
            )
        else:
            raise ReferenceError(f"Invalid reference feature entry for {fid!r}")

    return ReferenceObject(name=name, features=feats, group=group, frame=frame)


def load_reference_object(
    source: str | os.PathLike[str] | Mapping[str, Any],
) -> ReferenceObject:
    """Load a ``ReferenceObject`` from a JSON file path or mapping."""
    if isinstance(source, Mapping):
        return parse_reference_dict(source)
    path = Path(source)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return parse_reference_dict(data)


def save_reference_object(ref: ReferenceObject, path: str | os.PathLike[str]) -> Path:
    """Write ``ref`` to JSON at ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": ref.name,
        "group": ref.group,
        "frame": ref.frame,
        "features": {
            fid: {
                "xyz": [float(v) for v in f.xyz],
                "source": f.source.value,
                "tolerance_mm": f.tolerance_mm,
                "group": f.group,
                "held_out": f.held_out,
                "plane_id": f.plane_id,
            }
            for fid, f in ref.features.items()
        },
    }
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
    return out_path


def project_pinhole(
    points_3d: np.ndarray,
    rvec: np.ndarray,
    t: np.ndarray,
    f_px: float,
    width: int,
    height: int,
    pp_offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) 3D points into pixel coordinates and camera Z depths."""
    pts = np.asarray(points_3d, dtype=float).reshape(-1, 3)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float))
    cam_pts = pts @ R.T + np.asarray(t, dtype=float)
    z = cam_pts[:, 2]
    cx = width / 2.0 + pp_offset[0]
    cy = height / 2.0 + pp_offset[1]
    u = f_px * cam_pts[:, 0] / z + cx
    v = f_px * cam_pts[:, 1] / z + cy
    return np.column_stack([u, v]), z


def _plane_basis(points_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(origin, axes_3x2, uv_2d)`` for near-coplanar 3D points."""
    origin = points_3d.mean(axis=0)
    centered = points_3d - origin
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1 = vt[0]
    e2 = vt[1]
    e3 = np.cross(e1, e2)
    e3 /= np.linalg.norm(e3)
    basis = np.column_stack([e1, e2, e3])
    if np.linalg.det(basis) < 0:
        e2 = -e2
        basis = np.column_stack([e1, e2, -e3])
    uv = centered @ np.column_stack([e1, e2])
    return origin, basis, uv


def fit_homography(
    src_xy: np.ndarray, dst_xy: np.ndarray, ransac: bool = False, ransac_px: float = 6.0
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fit a planar homography ``dst ~ H @ src``; optionally uses RANSAC for >= 8 pts."""
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    if len(src) < 4:
        return None, None
    if ransac and len(src) >= 8:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
        return H, (mask.ravel() > 0 if mask is not None else None)
    H, _ = cv2.findHomography(src, dst, 0)
    return H, None


def leave_one_out_homography(src_xy: np.ndarray, dst_xy: np.ndarray) -> list[float] | None:
    """Return leave-one-out pixel reprojection errors for a planar homography."""
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    if len(src) < 5:
        return None
    errs: list[float] = []
    for i in range(len(src)):
        keep = [j for j in range(len(src)) if j != i]
        H, _ = fit_homography(src[keep], dst[keep], ransac=False)
        if H is None:
            return None
        pt = np.array([[[src[i, 0], src[i, 1]]]], dtype=np.float64)
        pred = cv2.perspectiveTransform(pt, H)[0, 0]
        errs.append(float(np.hypot(pred[0] - dst[i, 0], pred[1] - dst[i, 1])))
    return errs


def focal_from_homography(
    H: np.ndarray,
    width: int,
    height: int,
    pp_offset: tuple[float, float] = (0.0, 0.0),
) -> list[float | None]:
    """Estimate focal length from homography column-orthogonality constraints."""
    cx = width / 2.0 + pp_offset[0]
    cy = height / 2.0 + pp_offset[1]
    C = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=float)
    G = C @ H
    h1, h2 = G[:, 0], G[:, 1]
    out: list[float | None] = []
    d1 = h1[2] * h2[2]
    if abs(d1) > 1e-12:
        v1 = -(h1[0] * h2[0] + h1[1] * h2[1]) / d1
        out.append(float(math.sqrt(v1)) if v1 > 0.0 else None)
    else:
        out.append(None)
    d2 = h1[2] ** 2 - h2[2] ** 2
    if abs(d2) > 1e-12:
        v2 = -((h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)) / d2
        out.append(float(math.sqrt(v2)) if v2 > 0.0 else None)
    else:
        out.append(None)
    return out


def pose_from_homography(
    H: np.ndarray,
    f_px: float,
    width: int,
    height: int,
    pp_offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose planar homography into ``(R_plane, t_plane)`` with ``t[2] > 0``."""
    cx = width / 2.0 + pp_offset[0]
    cy = height / 2.0 + pp_offset[1]
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=float)
    A = np.linalg.inv(K) @ H
    n1 = float(np.linalg.norm(A[:, 0]))
    n2 = float(np.linalg.norm(A[:, 1]))
    lam = 1.0 / max(0.5 * (n1 + n2), 1e-12)
    r1 = lam * A[:, 0]
    r2 = lam * A[:, 1]
    t = lam * A[:, 2]
    if t[2] < 0.0:
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    R_raw = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R_raw)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, 2] *= -1.0
        R = U @ Vt
    return R, t


def _matched_correspondences(
    ref: ReferenceObject, mark_file: MarkFile
) -> tuple[list[str], np.ndarray, np.ndarray]:
    active = ref.active_features()
    ids = [fid for fid in sorted(active) if fid in mark_file.points]
    if not ids:
        raise ReferenceError(
            f"No matching visible reference points for {mark_file.photo_id!r}"
        )
    X = np.asarray([active[fid].xyz for fid in ids], dtype=float)
    x2 = np.asarray(
        [[mark_file.points[fid].x, mark_file.points[fid].y] for fid in ids], dtype=float
    )
    return ids, X, x2


def _refine_pose_nls(
    X: np.ndarray,
    x2: np.ndarray,
    rvec0: np.ndarray,
    t0: np.ndarray,
    f0: float,
    width: int,
    height: int,
    *,
    free_f: bool = True,
    free_pp: bool = False,
    pp0: tuple[float, float] = (0.0, 0.0),
    pp_prior_frac: float = 0.10,
    f_prior_frac: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float], float, float | None]:
    """Robust least-squares camera pose refinement over 3D-to-2D point matches."""
    max_dim = float(max(width, height))
    f_lo, f_hi = 0.2 * max_dim, 40.0 * max_dim
    f_start = float(np.clip(f0, f_lo * 1.01, f_hi * 0.99))

    x_init = list(np.asarray(rvec0, dtype=float).ravel()) + list(
        np.asarray(t0, dtype=float).ravel()
    )
    lo = [-np.inf] * 6
    hi = [np.inf] * 6
    if free_f:
        x_init.append(math.log(f_start))
        lo.append(math.log(f_lo))
        hi.append(math.log(f_hi))
    if free_pp:
        x_init.extend([pp0[0], pp0[1]])
        lo.extend([-0.3 * width, -0.3 * height])
        hi.extend([0.3 * width, 0.3 * height])

    def unpack(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float]]:
        idx = 6
        f_val = math.exp(float(vec[idx])) if free_f else f_start
        if free_f:
            idx += 1
        pp_val = (float(vec[idx]), float(vec[idx + 1])) if free_pp else pp0
        return vec[:3], vec[3:6], f_val, pp_val

    def resid(vec: np.ndarray) -> np.ndarray:
        rv, tv, f_val, pp_val = unpack(vec)
        q, z = project_pinhole(X, rv, tv, f_val, width, height, pp_val)
        obs_res = np.where(z[:, None] > 1.0, q - x2, 1e4).ravel()
        priors: list[float] = []
        if free_f and f_prior_frac is not None and f_prior_frac > 0.0:
            priors.append((math.log(f_val) - math.log(f_start)) / f_prior_frac)
        if free_pp and pp_prior_frac > 0.0:
            priors.append(pp_val[0] / (pp_prior_frac * width))
            priors.append(pp_val[1] / (pp_prior_frac * height))
        if priors:
            return np.concatenate([obs_res, np.asarray(priors, dtype=float)])
        return obs_res

    sol = least_squares(
        resid,
        np.asarray(x_init, dtype=float),
        bounds=(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)),
        method="trf",
        loss="soft_l1",
        f_scale=3.0,
        max_nfev=800,
    )
    rv, tv, f_val, pp_val = unpack(sol.x)
    q, z = project_pinhole(X, rv, tv, f_val, width, height, pp_val)
    if np.any(z <= 1.0):
        return rv, tv, f_val, pp_val, 1e4, None

    err2 = np.sum((q - x2) ** 2, axis=1)
    rms_px = float(math.sqrt(float(np.mean(err2))))

    f_rel_sd: float | None = None
    if free_f and sol.jac is not None:
        J = sol.jac
        dof = max(len(sol.fun) - len(sol.x), 1)
        cov = np.linalg.pinv(J.T @ J) * (2.0 * sol.cost / dof)
        if cov.shape[0] > 6 and cov[6, 6] >= 0.0:
            f_rel_sd = float(math.sqrt(cov[6, 6]))
    return rv, tv, f_val, pp_val, rms_px, f_rel_sd


def _check_ambiguity(
    candidates: list[tuple[float, float]],
    f_best: float,
    rms_best: float,
    f_rel_sd: float | None,
    max_rel_sd: float = 0.12,
) -> bool:
    if f_rel_sd is not None and f_rel_sd > max_rel_sd:
        return True
    for f_cand, rms_cand in candidates:
        if rms_cand <= 1.5 * rms_best + 1.0 and abs(math.log(f_cand / f_best)) > 0.25:
            return True
    return False


def fit_planar_pose(
    ref: ReferenceObject,
    mark_file: MarkFile,
    *,
    f0: float | None = None,
    free_f: bool = True,
    free_pp: bool = False,
    pp_offset: tuple[float, float] = (0.0, 0.0),
    pp_prior_frac: float = 0.10,
    min_points: int = 4,
) -> CameraPoseEstimate:
    """Estimate camera pose and focal length from planar reference point marks.

    Fits point correspondences only (homography + orthogonality focal length +
    robust nonlinear refinement); does NOT incorporate edge-line constraints or
    virtual edge-intersection corners.
    """
    if mark_file.size is None:
        raise ReferenceError(f"MarkFile {mark_file.photo_id!r} is missing width/height")
    width, height = mark_file.size
    _, X, x2 = _matched_correspondences(ref, mark_file)
    if len(X) < min_points:
        raise ReferenceError(
            f"Need at least {min_points} planar reference points, got {len(X)}"
        )

    origin, basis, uv = _plane_basis(X)
    H, _ = fit_homography(uv, x2, ransac=(len(X) >= 8))
    if H is None:
        raise ReferenceError(f"Homography failed for {mark_file.photo_id!r}")

    loo_errs = leave_one_out_homography(uv, x2)
    loo_mean = float(np.mean(loo_errs)) if loo_errs is not None else None

    f_ortho = [v for v in focal_from_homography(H, width, height, pp_offset) if v is not None]
    max_dim = float(max(width, height))
    f_init = f0 if f0 is not None else (f_ortho[0] if f_ortho else 2.0 * max_dim)

    R_plane, t_plane = pose_from_homography(H, f_init, width, height, pp_offset)
    R0 = R_plane @ basis.T
    t0 = t_plane - R0 @ origin
    rv0 = cv2.Rodrigues(R0)[0].ravel()

    rv, tv, f_fit, pp_fit, rms_px, f_rel_sd = _refine_pose_nls(
        X,
        x2,
        rv0,
        t0,
        f_init,
        width,
        height,
        free_f=free_f,
        free_pp=free_pp,
        pp0=pp_offset,
        pp_prior_frac=pp_prior_frac,
    )

    warnings: list[str] = []
    candidates: list[tuple[float, float]] = [(f_fit, rms_px)]
    f_ambiguous = False
    if free_f:
        for k in (0.5, 1.5, 4.0):
            fk = k * max_dim
            Rp_k, tp_k = pose_from_homography(H, fk, width, height, pp_offset)
            R_k = Rp_k @ basis.T
            t_k = tp_k - R_k @ origin
            rv_k = cv2.Rodrigues(R_k)[0].ravel()
            rv_c, tv_c, f_c, pp_c, rms_c, sd_c = _refine_pose_nls(
                X,
                x2,
                rv_k,
                t_k,
                fk,
                width,
                height,
                free_f=True,
                free_pp=free_pp,
                pp0=pp_offset,
                pp_prior_frac=pp_prior_frac,
            )
            candidates.append((f_c, rms_c))
            if rms_c < rms_px - 1e-6:
                rv, tv, f_fit, pp_fit, rms_px, f_rel_sd = (
                    rv_c,
                    tv_c,
                    f_c,
                    pp_c,
                    rms_c,
                    sd_c,
                )
        f_ambiguous = _check_ambiguity(candidates, f_fit, rms_px, f_rel_sd)
        if not f_ortho:
            f_ambiguous = True
            warnings.append(
                "Focal length from plane orthogonality unavailable (nearly fronto-parallel view)."
            )
        elif f_ambiguous:
            warnings.append(
                "Single flat reference poorly constrains focal length."
            )

    sc2000 = 2000.0 / max_dim
    return CameraPoseEstimate(
        photo_id=mark_file.photo_id,
        group=ref.group,
        method="planar",
        width=width,
        height=height,
        rvec=rv,
        t=tv,
        f_px=f_fit,
        pp_offset=pp_fit,
        rms_px=rms_px,
        rms_px2000=rms_px * sc2000,
        n_points=len(X),
        f_rel_sd=f_rel_sd,
        loo_mean_px=loo_mean,
        f_ambiguous=f_ambiguous,
        f_candidates=candidates,
        warnings=warnings,
    )


def fit_pnp_pose(
    ref: ReferenceObject,
    mark_file: MarkFile,
    *,
    f_factors: Sequence[float] = (0.4, 0.8, 1.5, 3.0, 6.0, 12.0),
    free_f: bool = True,
    free_pp: bool = False,
    pp_offset: tuple[float, float] = (0.0, 0.0),
    pp_prior_frac: float = 0.10,
    min_points: int = 6,
    compute_loo: bool = False,
) -> CameraPoseEstimate:
    """Estimate camera pose and focal length by multi-start PnP + nonlinear refinement."""
    if mark_file.size is None:
        raise ReferenceError(f"MarkFile {mark_file.photo_id!r} is missing width/height")
    width, height = mark_file.size
    ids, X, x2 = _matched_correspondences(ref, mark_file)
    if len(X) < min_points:
        raise ReferenceError(f"Need at least {min_points} 3D points for PnP, got {len(X)}")
    if ref.is_planar(ids):
        raise ReferenceError(
            f"Reference features for {mark_file.photo_id!r} are coplanar; use fit_planar_pose"
        )

    max_dim = float(max(width, height))
    cx = width / 2.0 + pp_offset[0]
    cy = height / 2.0 + pp_offset[1]
    pnp_flag = cv2.SOLVEPNP_EPNP if len(X) >= 6 else cv2.SOLVEPNP_ITERATIVE

    best: tuple[float, np.ndarray, np.ndarray, float, tuple[float, float], float | None] | None = None
    candidates: list[tuple[float, float]] = []

    for kf in f_factors:
        f0 = float(kf * max_dim)
        K = np.array([[f0, 0.0, cx], [0.0, f0, cy], [0.0, 0.0, 1.0]], dtype=float)
        ok, rv0, t0 = cv2.solvePnP(X, x2, K, None, flags=pnp_flag)
        if not ok:
            continue
        rv, tv, f_fit, pp_fit, rms_px, f_rel_sd = _refine_pose_nls(
            X,
            x2,
            rv0.ravel(),
            t0.ravel(),
            f0,
            width,
            height,
            free_f=free_f,
            free_pp=free_pp,
            pp0=pp_offset,
            pp_prior_frac=pp_prior_frac,
        )
        candidates.append((f_fit, rms_px))
        if best is None or rms_px < best[0]:
            best = (rms_px, rv, tv, f_fit, pp_fit, f_rel_sd)

    if best is None:
        raise ReferenceError(f"PnP initialisation failed for {mark_file.photo_id!r}")

    rms_px, rv, tv, f_fit, pp_fit, f_rel_sd = best
    f_ambiguous = _check_ambiguity(candidates, f_fit, rms_px, f_rel_sd)
    warnings: list[str] = []
    if f_ambiguous:
        warnings.append(
            "Focal length is poorly determined (wide statistical uncertainty or competing starts)."
        )

    loo_mean: float | None = None
    if compute_loo and len(X) >= 7:
        loo_errs: list[float] = []
        for j in range(len(X)):
            keep = [i for i in range(len(X)) if i != j]
            sub_ids = [ids[i] for i in keep]
            if ref.is_planar(sub_ids):
                continue
            sub_marks = MarkFile(
                photo_id=mark_file.photo_id,
                feature_set=mark_file.feature_set,
                width=width,
                height=height,
                points={k: mark_file.points[k] for k in sub_ids},
            )
            try:
                est_j = fit_pnp_pose(
                    ref,
                    sub_marks,
                    f_factors=f_factors,
                    free_f=free_f,
                    free_pp=False,
                    pp_offset=pp_fit,
                    min_points=len(sub_ids),
                    compute_loo=False,
                )
            except ReferenceError:
                continue
            q, _ = project_pinhole(
                X[j : j + 1], est_j.rvec, est_j.t, est_j.f_px, width, height, pp_fit
            )
            loo_errs.append(float(np.hypot(q[0, 0] - x2[j, 0], q[0, 1] - x2[j, 1])))
        if loo_errs:
            loo_mean = float(np.mean(loo_errs))

    sc2000 = 2000.0 / max_dim
    return CameraPoseEstimate(
        photo_id=mark_file.photo_id,
        group=ref.group,
        method="pnp_3d",
        width=width,
        height=height,
        rvec=rv,
        t=tv,
        f_px=f_fit,
        pp_offset=pp_fit,
        rms_px=rms_px,
        rms_px2000=rms_px * sc2000,
        n_points=len(X),
        f_rel_sd=f_rel_sd,
        loo_mean_px=loo_mean,
        f_ambiguous=f_ambiguous,
        f_candidates=candidates,
        warnings=warnings,
    )


def estimate_camera_pose(
    ref: ReferenceObject,
    mark_file: MarkFile,
    **kwargs: Any,
) -> CameraPoseEstimate:
    """Dispatch to ``fit_planar_pose`` or ``fit_pnp_pose`` based on observed features."""
    ids, _, _ = _matched_correspondences(ref, mark_file)
    if ref.is_planar(ids):
        return fit_planar_pose(ref, mark_file, **kwargs)
    return fit_pnp_pose(ref, mark_file, **kwargs)
