"""Staged bundle adjustment over marked points and Facade edge segments.

Supports two complementary solves:
1. ``solve_point_bundle``: joint bundle over camera parameters (rotation,
   translation, log focal length, principal-point offset) and unknown 3D point
   coordinates anchored by known reference features.
2. ``solve_model_bundle``: model-based bundle over parametric primitive
   dimensions (``dioptrice.model``), instance placements, and camera parameters
   using marked points, Facade edge-segment disparities (thesis eq. 5.4,
   ``docs/FACADE-NOTES.md``), and optional reference anchors.

Coordinate conventions:
- World/reference frame: right-handed 3D millimetres.
- Camera projection: ``X_cam = R @ X_world + t``, ``+Z_cam`` forward,
  ``u = f * X_cam[0] / X_cam[2] + width / 2 + pp_offset[0]``,
  ``v = f * X_cam[1] / X_cam[2] + height / 2 + pp_offset[1]``.
- Residuals are scaled to pixels of a 2000-px-wide reference image so photos
  of different resolutions contribute consistently.

Honest limits:
- Lens distortion is optional (``BundleOptions.distortion``: ``none`` by default, ``k1``, ``k1k2``): per-camera
  radial terms, free only in the final stage, with a zero-centred prior (``distortion_prior``). Observed pixel
  = ``c + (q - c)(1 + k1 r^2 + k2 r^4)`` with ``q`` the ideal pixel and ``r`` the distance from the principal
  point over half the image diagonal. Point residuals distort the prediction; edge and horizon marks are
  undistorted instead. An edge clicked with only two points does not reveal curvature, so distortion is then
  constrained by where edges sit, not by how they bend. ``distortion_straightness=True`` (off by default)
  adds, for edges clicked three or more times, straightness residuals (each click's distance from the best-fit
  line of the undistorted clicks) in the model bundle; in a 5-seed synthetic test they lowered the reported k sd
  by about 19 percent without improving k, so they are opt-in. Extra clicks still help by averaging click noise. ``distortion_share="camera"`` ties k across photographs whose mark files carry the same ``camera``
  value; ``distortion_min_marks`` flags a k resting on too few marks (no sd, a warning). Ray angles and
  triangulation start values use the raw pixels. Tangential, fisheye and checkerboard calibration are out of scope.
- Gauss-Newton covariance captures statistical uncertainty only; narrow ray
  intersection angles (``max_ray_angle_deg``) and confounded model parameters
  are flagged separately.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import ConvexHull, QhullError

from dioptrice import marks, model, refobj
from dioptrice.marks import MarkFile
from dioptrice.model import ModelSpec
from dioptrice.refobj import CameraPoseEstimate, ReferenceObject


class BundleError(ValueError):
    """Raised when bundle inputs are empty, inconsistent, or unsolvable."""


# Parameters per camera in the bundle vector: rvec(3), t(3), log f, pp offset(2).
CAM_NP = 9

# Radial distortion (optional, per camera): columns 9 (k1) and 10 (k2) of a camera vector.
# Forward model, as in the Studio: with q the ideal pinhole pixel, c the principal point and
# r = |q - c| / (half image diagonal), the observed pixel is  c + (q - c) (1 + k1 r^2 + k2 r^4).
# An angle whose Gauss-Newton sd exceeds this many degrees is reported as weakly determined.
ANGLE_WEAK_SD_DEG = 10.0

DIST_MODES = {"none": 0, "k1": 1, "k1k2": 2}


@dataclass(frozen=True)
class BundleOptions:
    """Configuration for staged point and model bundle adjustments."""

    min_views: int = 2
    min_ref_points: int | None = None
    min_ref_per_plane: int = 3
    qualify_ids: bool = False
    prior_f: float = 0.30
    prior_pp: float = 0.10
    prior_ref_pose_rot: float = 0.01
    prior_ref_pose_trans: float = 0.01
    prior_weight: float = 3.0
    f_min_factor: float = 0.2
    f_max_factor: float = 40.0
    pp_max_factor: float = 0.30
    max_start_f_factor: float = 15.0
    pnp_f_factors: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
    pnp_max_rms_frac: float = 0.01
    min_ray_angle_deg: float = 5.0
    loss: str = "soft_l1"
    f_scale: float = 3.0
    max_nfev: int = 80
    edge_length_ref_px: float = 100.0
    distortion: str = "none"  # "none" | "k1" | "k1k2": per-camera radial terms, solved in the final stage
    distortion_prior: float = 0.1  # sigma of the zero-centred prior on each k (normalised radius)
    distortion_min_marks: int = 15  # a camera with fewer marks still fits k, but it is reported as not reliable
    distortion_straightness: bool = False  # opt in: edges of 3+ clicks add straightness residuals (they lower the reported k sd without improving k)
    fit_warn_px2000: float = 3.0  # an outline, edge or point rms above this (2000 px scale) draws a warning
    reseed_rounds: int = 3  # outline-only models: re-seed badly fitting instances from the refined cameras
    length_bound_factor: float = 10.0  # a free length stays within start/F .. start*F; a result at the bound is flagged
    staged_lengths: bool = True  # outline-only models: fit poses with lengths fixed at their guess, then free them
    distortion_share: str = "none"  # "camera": photographs with the same mark-file `camera` metadata share one k


@dataclass
class CameraResult:
    """Solved camera state and per-photograph diagnostics.

    ``rms_px2000`` reports the 2D radial Euclidean RMS reprojection error scaled
    to a 2000 px long image edge.
    """

    photo_id: str
    width: int
    height: int
    rvec: np.ndarray
    t: np.ndarray
    f_px: float
    f_start_px: float
    pp_offset: tuple[float, float]
    rms_px2000: float
    n_obs: int
    from_reference: bool
    k1: float = 0.0
    k2: float = 0.0
    k_sd: tuple[float, float] | None = None  # statistical sd of (k1, k2) when solved

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, dtype=float))[0]

    @property
    def centre(self) -> np.ndarray:
        R = self.R
        return -R.T @ np.asarray(self.t, dtype=float)

    def as_vec(self) -> np.ndarray:
        return np.array(
            [
                *self.rvec,
                *self.t,
                math.log(self.f_px),
                self.pp_offset[0],
                self.pp_offset[1],
            ],
            dtype=float,
        )


@dataclass
class PointEstimate:
    """Solved 3D point with statistical standard deviation and ray geometry."""

    id: str
    xyz: np.ndarray
    sd_xyz: np.ndarray | None
    n_views: int
    max_ray_angle_deg: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class PointBundleResult:
    """Output of ``solve_point_bundle``.

    Notes
    -----
    ``stage_rms_px2000`` and ``overall_component_rms_px2000`` report the RMS of
    individual `(x, y)` residual components, whereas ``overall_rms_px2000`` and
    ``CameraResult.rms_px2000`` report the 2D radial Euclidean RMS
    (larger by a factor of ``sqrt(2)``).
    """

    cameras: dict[str, CameraResult]
    points: dict[str, PointEstimate]
    stage_rms_px2000: dict[str, tuple[float, float]]
    overall_rms_px2000: float
    covariance: np.ndarray | None
    point_cov_offset: dict[str, int]
    overall_component_rms_px2000: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def distance(self, a: str, b: str) -> tuple[float, float | None] | None:
        """Return ``(distance_mm, sd_mm)`` between two solved points."""
        if a not in self.points or b not in self.points:
            return None
        pa, pb = self.points[a].xyz, self.points[b].xyz
        diff = pa - pb
        dist = float(np.linalg.norm(diff))
        if (
            self.covariance is None
            or a not in self.point_cov_offset
            or b not in self.point_cov_offset
            or dist <= 1e-12
        ):
            return dist, None
        ia, ib = self.point_cov_offset[a], self.point_cov_offset[b]
        g = diff / dist
        grad = np.concatenate([g, -g])
        idx = list(range(ia, ia + 3)) + list(range(ib, ib + 3))
        var = float(grad @ self.covariance[np.ix_(idx, idx)] @ grad)
        return dist, float(math.sqrt(max(var, 0.0)))


@dataclass
class ModelBundleResult:
    """Output of ``solve_model_bundle``.

    ``stage_rms_px2000`` reports per-component RMS over the residual vector,
    whereas ``CameraResult.rms_px2000``, ``point_rms_px2000``, and
    ``edge_rms_px2000`` report 2D radial RMS scaled to a 2000 px long edge.
    """

    dims: dict[str, float]
    sd: dict[str, float]
    poses: dict[str, tuple[np.ndarray, np.ndarray]]
    cameras: dict[str, CameraResult]
    stage_rms_px2000: dict[str, tuple[float, float]]
    point_rms_px2000: float | None
    edge_rms_px2000: float | None
    warnings: list[str] = field(default_factory=list)
    limb_rms_px2000: float | None = None
    straightness_rms_px2000: float | None = None  # RMS bend of 3+ click edges once undistorted (distortion on)
    checks: list[dict[str, Any]] = field(default_factory=list)  # held-out ``known`` sizes: measured vs stated
    notes: list[str] = field(default_factory=list)  # how the solve started, and what is unobservable by design


def _cam_vec_from_estimate(est: CameraPoseEstimate | CameraResult) -> np.ndarray:
    return np.array(
        [
            *np.asarray(est.rvec, dtype=float).ravel(),
            *np.asarray(est.t, dtype=float).ravel(),
            math.log(float(est.f_px)),
            float(est.pp_offset[0]),
            float(est.pp_offset[1]),
        ],
        dtype=float,
    )


def _project_cam_vec(
    cam_vec: np.ndarray, X: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    return refobj.project_pinhole(
        X,
        cam_vec[:3],
        cam_vec[3:6],
        math.exp(float(cam_vec[6])),
        width,
        height,
        (float(cam_vec[7]), float(cam_vec[8])),
    )


def _n_dist(opts: BundleOptions) -> int:
    if opts.distortion not in DIST_MODES:
        raise BundleError(f"distortion must be one of {sorted(DIST_MODES)}, not {opts.distortion!r}")
    return DIST_MODES[opts.distortion]


def _dist_params(cam_vec: np.ndarray) -> tuple[float, float]:
    n = len(cam_vec)
    return (float(cam_vec[9]) if n > 9 else 0.0, float(cam_vec[10]) if n > 10 else 0.0)


def distort_px(q: np.ndarray, cam_vec: np.ndarray, width: int, height: int) -> np.ndarray:
    """Apply the camera's radial terms to ideal pinhole pixels ``q`` (N, 2): the observed pixels."""
    k1, k2 = _dist_params(cam_vec)
    if k1 == 0.0 and k2 == 0.0:
        return q
    c = np.array([width / 2.0 + float(cam_vec[7]), height / 2.0 + float(cam_vec[8])])
    d = q - c
    r2 = np.sum(d * d, axis=1) / (0.25 * (width * width + height * height))
    return c + d * (1.0 + k1 * r2 + k2 * r2 * r2)[:, None]


def undistort_px(p: np.ndarray, cam_vec: np.ndarray, width: int, height: int) -> np.ndarray:
    """Invert :func:`distort_px` (fixed-point iteration; exact to well under 0.01 px for |k| <~ 0.3)."""
    k1, k2 = _dist_params(cam_vec)
    p = np.asarray(p, dtype=float).reshape(-1, 2)
    if k1 == 0.0 and k2 == 0.0:
        return p
    c = np.array([width / 2.0 + float(cam_vec[7]), height / 2.0 + float(cam_vec[8])])
    hd2 = 0.25 * (width * width + height * height)
    d0 = p - c
    d = d0.copy()
    for _ in range(12):
        r2 = np.sum(d * d, axis=1) / hd2
        d = d0 / (1.0 + k1 * r2 + k2 * r2 * r2)[:, None]
    return c + d


def _k_groups(pids: Sequence[str], by_photo: Mapping[str, Sequence[Any]], opts: BundleOptions) -> np.ndarray:
    """Index of the camera whose k each camera uses: itself, or the first photograph with the same camera label."""
    if opts.distortion_share not in ("none", "camera"):
        raise BundleError(f"distortion_share must be 'none' or 'camera', not {opts.distortion_share!r}")
    rep = np.arange(len(pids))
    if opts.distortion_share == "camera":
        first: dict[str, int] = {}
        for i, pid in enumerate(pids):
            label = next((mf.camera for mf in by_photo.get(pid, []) if mf.camera), None)
            if label is not None:
                rep[i] = first.setdefault(str(label), i)
    return rep


def _add_k_cols(S: Any, rows: slice, ci: int, k_rep: np.ndarray, fc_map: Mapping[int, int], base: int, cp: int) -> None:
    """Sparsity: camera ``ci``'s rows also depend on the k columns of the camera it shares k with."""
    r = int(k_rep[ci])
    if cp > CAM_NP and r != ci and r in fc_map:
        col = base + cp * fc_map[r]
        S[rows, col + CAM_NP : col + cp] = 1


def _k_report(
    C: np.ndarray, cov: np.ndarray | None, base: int, npc: int, ndist: int, pids: Sequence[str], sigma: float,
    n_marks: Sequence[int] = (), min_marks: int = 0, k_rep: np.ndarray | None = None,
) -> tuple[dict[str, tuple[float, float] | None], list[str]]:
    """Per-camera sd of the solved k terms (Gauss-Newton, statistical only) and weak-term warnings.

    ``base`` is the column of camera 0 in ``cov``; a camera's k terms sit at ``9 + j`` in its block.
    A term is called poorly determined when its sd is at least half the prior sigma, i.e. the
    photographs barely tell it apart from the zero prior.
    """
    sds: dict[str, tuple[float, float] | None] = {}
    warns: list[str] = []
    k_rep = np.arange(len(pids)) if k_rep is None else k_rep
    if len(n_marks):  # a shared k rests on all the marks of its group
        n_marks = [int(sum(n_marks[j] for j in range(len(pids)) if k_rep[j] == k_rep[i])) for i in range(len(pids))]
    for ci, pid in enumerate(pids):
        if len(n_marks) and n_marks[ci] < min_marks:
            sds[pid] = None
            warns.append(
                f"Photograph {pid!r}: k1 = {C[ci, 9]:+.4f} rests on only {n_marks[ci]} marks "
                f"(fewer than {min_marks}); its standard deviation is not reported because a few marks "
                "cannot tell a lens from click error. It is a nuisance term here, not a calibration."
            )
            continue
        ri = int(k_rep[ci])
        if cov is None or cov.shape[0] < base + npc * (ri + 1):
            sds[pid] = None
            continue
        sd = [math.sqrt(max(float(cov[base + npc * ri + 9 + j, base + npc * ri + 9 + j]), 0.0)) for j in range(ndist)]
        sds[pid] = (sd[0], sd[1] if ndist > 1 else 0.0)
        for j, v in enumerate(sd):
            if v >= 0.5 * sigma:
                warns.append(
                    f"Photograph {pid!r}: k{j + 1} = {C[ci, 9 + j]:+.4f} is poorly determined "
                    f"(sd {v:.3f}, prior sigma {sigma:g}); do not read it as a calibration."
                )
    return sds, warns


def _ray_direction(cam_vec: np.ndarray, x: float, y: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    R, _ = cv2.Rodrigues(cam_vec[:3])
    C = -R.T @ cam_vec[3:6]
    f = math.exp(float(cam_vec[6]))
    cx = width / 2.0 + float(cam_vec[7])
    cy = height / 2.0 + float(cam_vec[8])
    d = R.T @ np.array([(x - cx) / f, (y - cy) / f, 1.0], dtype=float)
    d /= np.linalg.norm(d)
    return C, d


def triangulate_point(
    cam_vectors: Sequence[np.ndarray],
    pixels: Sequence[tuple[float, float]],
    sizes: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, float] | None:
    """Triangulate the closest point to >= 2 camera rays and return ``(xyz, max_ray_angle_deg)``."""
    if len(cam_vectors) < 2:
        return None
    A = np.zeros((3, 3), dtype=float)
    b = np.zeros(3, dtype=float)
    dirs: list[np.ndarray] = []
    for cvec, (x, y), (w, h) in zip(cam_vectors, pixels, sizes):
        C, d = _ray_direction(cvec, x, y, w, h)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ C
        dirs.append(d)

    sv = np.linalg.svd(A, compute_uv=False)
    if sv[0] <= 1e-12 or sv[2] <= 1e-9 * sv[0]:
        return None
    X = np.linalg.solve(A, b)
    max_ang = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            dot = float(np.clip(dirs[i] @ dirs[j], -1.0, 1.0))
            ang = math.degrees(math.acos(dot))
            if ang > max_ang:
                max_ang = ang
    return X, max_ang


def _group_mark_files(
    mark_files: Sequence[MarkFile],
    skip_photos: set[str],
    *,
    qualify_ids: bool = False,
) -> tuple[
    dict[str, tuple[int, int]],
    dict[str, dict[str, tuple[float, float]]],
    dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    dict[str, list[MarkFile]],
]:
    kept = [mf for mf in mark_files if mf.photo_id not in skip_photos]
    sizes = marks.check_photo_sizes(kept, require_size=True)
    pts_obs: dict[str, dict[str, tuple[float, float]]] = {}
    edge_obs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    by_photo: dict[str, list[MarkFile]] = {}
    for mf in kept:
        by_photo.setdefault(mf.photo_id, []).append(mf)
        p_map = pts_obs.setdefault(mf.photo_id, {})
        for fid, pm in mf.points.items():
            key = marks.scoped_feature_id(mf.feature_set, fid) if qualify_ids else fid
            p_map[key] = (float(pm.x), float(pm.y))
        e_map = edge_obs.setdefault(mf.photo_id, {})
        for eid, em in mf.edges.items():
            key = marks.scoped_feature_id(mf.feature_set, eid) if qualify_ids else eid
            e_map[key] = em.endpoints()
    return sizes, pts_obs, edge_obs, by_photo


def _collect_limb_obs(
    mark_files: Sequence[MarkFile],
    skip_photos: set[str],
    limb_lookup: Mapping[str, tuple[str, str]],
    *,
    qualify_ids: bool = False,
    side_lookup: Mapping[str, tuple[str, str]] | None = None,
    rim_lookup: Mapping[str, tuple[str, str, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Gather dome horizon and round-solid marks per photograph, keyed by the ``..._limb`` feature id.

    A dome horizon is an edge-kind mark (``points``: 3 or more clicks) with the dome's
    ``<INSTANCE>_<PRIMITIVE>_limb`` id; all clicks are kept (not line-fitted) and the value is an array.
    A cylinder or cone is seen through its two straight silhouette sides, two edge marks with the ids
    ``<INSTANCE>_<PRIMITIVE>_side1`` and ``_side2`` (``side_lookup``; each 2 or more clicks, in either
    order), and may also carry an older whole-outline ``_limb`` mark; the value is then a ``RoundMarks``,
    which also carries any rim points (``rim_lookup``: the point marks ``<INSTANCE>_<PRIMITIVE>_rim+y`` and
    ``rim-y``, one on the circular edge of each end face).
    """
    side_lookup = side_lookup or {}
    rim_lookup = rim_lookup or {}
    round_keys = {model.feature_id(i, p, model.LIMB_FEATURE) for (i, p) in side_lookup.values()}
    out: dict[str, dict[str, Any]] = {}
    for mf in mark_files:
        if mf.photo_id in skip_photos:
            continue
        for eid, em in mf.edges.items():
            key = marks.scoped_feature_id(mf.feature_set, eid) if qualify_ids else eid
            pts = np.asarray(em.points, dtype=float)
            if key in side_lookup:
                if len(pts) >= 2:
                    ins, pn = side_lookup[key]
                    lk = model.feature_id(ins, pn, model.LIMB_FEATURE)
                    rm = out.setdefault(mf.photo_id, {}).setdefault(lk, RoundMarks())
                    if not isinstance(rm, RoundMarks):
                        rm = out[mf.photo_id][lk] = RoundMarks(outline=rm)
                    rm.sides.append(pts)
            elif key in limb_lookup:
                if key in round_keys:
                    rm = out.setdefault(mf.photo_id, {}).setdefault(key, RoundMarks())
                    if not isinstance(rm, RoundMarks):
                        rm = out[mf.photo_id][key] = RoundMarks(outline=rm)
                    rm.outline = pts
                else:
                    out.setdefault(mf.photo_id, {})[key] = pts
        for pid_, pm in mf.points.items():
            key = marks.scoped_feature_id(mf.feature_set, pid_) if qualify_ids else pid_
            if key in rim_lookup:
                ins, pn, end = rim_lookup[key]
                lk = model.feature_id(ins, pn, model.LIMB_FEATURE)
                rm = out.setdefault(mf.photo_id, {}).setdefault(lk, RoundMarks())
                if not isinstance(rm, RoundMarks):
                    rm = out[mf.photo_id][lk] = RoundMarks(outline=rm)
                rm.rims.append((end, np.array([float(pm.x), float(pm.y)])))
    return out


def _undistort_mark(mark: Any, cam_vec: np.ndarray, w: int, h: int) -> Any:
    if isinstance(mark, RoundMarks):
        return RoundMarks(
            sides=[undistort_px(a, cam_vec, w, h) for a in mark.sides],
            outline=None if mark.outline is None else undistort_px(mark.outline, cam_vec, w, h),
            rims=[(e, undistort_px(np.asarray(p, dtype=float).reshape(1, 2), cam_vec, w, h)[0]) for e, p in mark.rims],
        )
    return undistort_px(np.asarray(mark, dtype=float).reshape(-1, 2), cam_vec, w, h)


def _mark_points(mark: Any) -> np.ndarray:
    return mark.points() if isinstance(mark, RoundMarks) else np.asarray(mark, dtype=float)


def _mark_usable(mark: Any) -> bool:
    return mark.usable() if isinstance(mark, RoundMarks) else len(mark) >= 3


def _mark_rows(mark: Any) -> int:
    """Residual rows a mark contributes: 2 per click of a straight side, 1 per click of an outline."""
    if isinstance(mark, RoundMarks):
        return 2 * sum(len(a) for a in mark.sides if len(a) >= 2) + len(mark.rims) + (
            len(mark.outline) if mark.outline is not None and len(mark.outline) >= 3 else 0
        )
    return len(mark)


def _collect_edge_polys(
    mark_files: Sequence[MarkFile], skip_photos: set[str], *, qualify_ids: bool = False
) -> dict[str, dict[str, np.ndarray]]:
    """Edge marks with 3 or more clicked points, per photograph, keeping every point (n, 2)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for mf in mark_files:
        if mf.photo_id in skip_photos:
            continue
        for eid, em in mf.edges.items():
            if len(em.points) >= 3:
                key = marks.scoped_feature_id(mf.feature_set, eid) if qualify_ids else eid
                out.setdefault(mf.photo_id, {})[key] = np.asarray(em.points, dtype=float)
    return out


def polyline_fit(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best-fit line through (n, 2) points: its two extreme end points (2, 2) and the signed
    perpendicular distance of every point (n,) in pixels. Straight marks give zeros; a bent
    one (lens distortion) does not."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    d, nrm = vt[0], np.array([-vt[0][1], vt[0][0]])
    t = (pts - c) @ d
    return np.vstack([c + d * t.min(), c + d * t.max()]), (pts - c) @ nrm


def dome_limb_residual(
    R: np.ndarray,
    t: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
    centre_world: np.ndarray,
    radius: float,
    xy: np.ndarray,
) -> float:
    """Signed pixel distance of a marked horizon point from a sphere's silhouette.

    The silhouette of a sphere of ``radius`` centred at ``S`` (camera frame,
    distance ``D``) is the cone of rays making angle ``asin(radius / D)`` with
    the direction to ``S``. For a clicked pixel with ray ``d`` the residual is
    ``(angle(d, S) - asin(radius / D)) * f / cos(alpha)^2`` pixels, where
    ``alpha`` is the ray's angle from the optical axis (the exact local
    angle-to-pixel scale). Positive means the click lies outside the
    silhouette. A camera inside the sphere or a sphere behind it returns a
    large penalty.
    """
    S = R @ np.asarray(centre_world, dtype=float) + np.asarray(t, dtype=float)
    D = float(np.linalg.norm(S))
    if S[2] <= 1.0 or D <= radius * 1.001:
        return 1e3
    d = np.array([(float(xy[0]) - cx) / f_px, (float(xy[1]) - cy) / f_px, 1.0])
    nd = float(np.linalg.norm(d))
    cross = (
        d[1] * S[2] - d[2] * S[1],
        d[2] * S[0] - d[0] * S[2],
        d[0] * S[1] - d[1] * S[0],
    )
    phi = math.atan2(math.sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2), float(d @ S))
    return (phi - math.asin(radius / D)) * f_px * nd * nd


def round_limb_residuals(
    R: np.ndarray,
    t: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
    limb: Mapping[str, Any],
    pts: np.ndarray,
    n: int = 128,
) -> np.ndarray:
    """Signed pixel distances of clicked outline points from a round solid's silhouette.

    The solid (upright cylinder, cone or frustum) is the convex hull of its bottom and top
    circles, so its silhouette is the convex hull of the two projected circles (each sampled
    at ``n`` points: with ``n = 128`` the polygon sags under 0.1 px on a 300 px radius). The
    residual is positive outside the silhouette, negative inside, and zero on the outline.
    A solid behind or around the camera returns a large penalty.
    """
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    P = model.round_outline_points(limb, n)
    Xc = P @ np.asarray(R, dtype=float).T + np.asarray(t, dtype=float)
    if np.any(Xc[:, 2] <= 1.0):
        return np.full(len(pts), 1e3)
    uv = np.column_stack([f_px * Xc[:, 0] / Xc[:, 2] + cx, f_px * Xc[:, 1] / Xc[:, 2] + cy])
    try:
        hull = ConvexHull(uv)
    except QhullError:
        return np.full(len(pts), 1e3)
    A = uv[hull.vertices]
    E = np.roll(A, -1, axis=0) - A
    L2 = np.maximum(np.sum(E * E, axis=1), 1e-12)
    d = pts[:, None, :] - A[None, :, :]
    tpar = np.clip(np.sum(d * E[None], axis=2) / L2[None, :], 0.0, 1.0)
    dist = np.linalg.norm(pts[:, None, :] - (A[None] + tpar[..., None] * E[None]), axis=2).min(axis=1)
    inside = np.all(hull.equations[:, :2] @ pts.T + hull.equations[:, 2:3] <= 0.0, axis=0)
    return np.where(inside, -dist, dist)


@dataclass
class RoundMarks:
    """Marks on one round solid (cylinder or cone) in one photograph.

    ``sides``: up to two straight edge marks (each (n, 2) clicks, n >= 2): the silhouette edges seen
    at the solid's left and right side, in either order. ``rims``: up to two points, each on the
    circular edge of an end face (+1 top, -1 bottom); which point of the edge does not matter.
    ``outline``: an older whole-silhouette mark (3 or more clicks around the hull of the two end
    circles), still accepted. The end-face centres are ordinary model points (``f+y``, ``f-y``).
    """

    sides: list[np.ndarray] = field(default_factory=list)
    outline: np.ndarray | None = None
    rims: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (+1 top / -1 bottom end, (x, y))

    def points(self) -> np.ndarray:
        parts = list(self.sides) + ([self.outline] if self.outline is not None else []) + [
            np.asarray(p, dtype=float).reshape(1, 2) for _, p in self.rims
        ]
        return np.vstack(parts) if parts else np.zeros((0, 2))

    def usable(self) -> bool:
        return (
            any(len(a) >= 2 for a in self.sides)
            or (self.outline is not None and len(self.outline) >= 3)
            or bool(self.rims)
        )


def _round_side_geometry(
    R: np.ndarray, t: np.ndarray, limb: Mapping[str, Any]
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Camera-frame ``(plane normal, contact points (2, 3))`` of the two silhouette generators, or ``None``.

    A silhouette generator is the line where a plane through the camera centre touches the surface.
    For a body of revolution about ``up`` with radius ``r0 + s z`` (``z`` along the axis from the bottom
    circle, slope ``s = (r1 - r0) / height``), a tangent plane at azimuth ``phi`` has outward normal
    ``(rho - s up) / sqrt(1 + s^2)`` and passes through the camera when ``rho . d_perp = r0 + s z_c``
    (``d`` the camera centre relative to the bottom centre): two azimuths. The contact points are the
    generator's bottom and top ends. Exact for a cylinder, cone and frustum.
    """
    c0 = np.asarray(R, dtype=float) @ np.asarray(limb["centre"], dtype=float) + np.asarray(t, dtype=float)
    u = np.asarray(R, dtype=float) @ np.asarray(limb["up"], dtype=float)
    h, r0, r1 = float(limb["height"]), float(limb["r0"]), float(limb["r1"])
    A_b = c0 - 0.5 * h * u
    d = -A_b  # camera centre relative to the bottom centre
    z_c = float(u @ d)
    dp = d - z_c * u
    D = float(np.linalg.norm(dp))
    s_slope = (r1 - r0) / h
    if D <= 1e-9:
        return None
    rhs = (r0 + s_slope * z_c) / D
    if not (-1.0 < rhs < 1.0):
        return None
    e1 = dp / D
    e2 = np.cross(u, e1)
    out = []
    for sign in (1.0, -1.0):
        phi = sign * math.acos(rhs)
        rho = math.cos(phi) * e1 + math.sin(phi) * e2
        n = (rho - s_slope * u) / math.sqrt(1.0 + s_slope * s_slope)
        P = np.array([A_b + r0 * rho, A_b + h * u + r1 * rho])
        if np.any(P[:, 2] <= 1e-6):
            return None
        out.append((n, P))
    return out


def round_side_lines(
    R: np.ndarray, t: np.ndarray, f_px: float, cx: float, cy: float, limb: Mapping[str, Any]
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """The two silhouette sides of a cylinder, cone or frustum as image lines, or ``None``.

    See ``_round_side_geometry``. Each side is ``(line, ends)``: ``line`` = ``(a, b, c)`` with
    ``a (x - cx) + b (y - cy) + c = 0`` normalised so ``hypot(a, b) = 1`` (signed pixel distance), and
    ``ends`` the projected bottom and top contact points (2, 2). ``None`` when the camera is inside the
    body's reach or a contact point is behind the camera.
    """
    geo = _round_side_geometry(R, t, limb)
    if geo is None:
        return None
    out = []
    for n, P in geo:
        hxy = math.hypot(float(n[0]), float(n[1]))
        if hxy < 1e-12:
            return None
        line = np.array([n[0], n[1], n[2] * f_px]) / hxy
        ends = np.column_stack([f_px * P[:, 0] / P[:, 2] + cx, f_px * P[:, 1] / P[:, 2] + cy])
        out.append((line, ends))
    return out


def round_side_residuals(
    R: np.ndarray, t: np.ndarray, f_px: float, cx: float, cy: float, limb: Mapping[str, Any],
    sides: Sequence[np.ndarray], margin_px: float = 3.0, with_extent: bool = True,
) -> np.ndarray:
    """Residuals (pixels) of marked straight sides against a round solid's two predicted sides.

    Each marked side is assigned to the nearer predicted side (the left/right order of the two marks is
    free: the assignment with the lower total squared distance wins). A click gives two residuals: its
    signed perpendicular distance to the assigned line, and how far it lies beyond the predicted
    side's ends (past ``margin_px``; a visible side cannot extend beyond the solid). The ends add no
    other information: the length of a cylinder is NOT determined by straight sides alone, only
    bounded from below by how far the clicks reach. Returns twice as many residuals as clicks (or one
    per click with ``with_extent=False``, the pure line distances used for reporting).
    """
    sides = [np.asarray(a, dtype=float).reshape(-1, 2) for a in sides if len(a) >= 2]
    n_rows = (2 if with_extent else 1) * sum(len(a) for a in sides)
    pred = round_side_lines(R, t, f_px, cx, cy, limb)
    if pred is None:
        return np.full(n_rows, 1e3)

    def dist(pts: np.ndarray, j: int) -> np.ndarray:
        line = pred[j][0]
        return line[0] * (pts[:, 0] - cx) + line[1] * (pts[:, 1] - cy) + line[2]

    if len(sides) == 2:
        c_same = float(np.sum(dist(sides[0], 0) ** 2) + np.sum(dist(sides[1], 1) ** 2))
        c_swap = float(np.sum(dist(sides[0], 1) ** 2) + np.sum(dist(sides[1], 0) ** 2))
        assign = [0, 1] if c_same <= c_swap else [1, 0]
    else:
        assign = [int(np.argmin([np.sum(dist(a, j) ** 2) for j in (0, 1)])) for a in sides]
    out: list[np.ndarray] = []
    for pts, j in zip(sides, assign):
        a, b = pred[j][1]
        seg = b - a
        L = float(np.linalg.norm(seg))
        along = ((pts - a) @ seg) / max(L, 1e-9)  # position along the predicted side, px from its bottom end
        beyond = np.maximum(np.maximum(-along, along - L) - margin_px, 0.0)
        out.append(dist(pts, j))
        if with_extent:
            out.append(beyond)
    return np.concatenate(out) if out else np.zeros(0)


def round_rim_residual(
    R: np.ndarray, t: np.ndarray, f_px: float, cx: float, cy: float, limb: Mapping[str, Any],
    end: int, xy: np.ndarray, n: int = 128,
) -> float:
    """Signed pixel distance of a click from the projected circular edge of one end face.

    ``end`` is +1 for the top (+y) and -1 for the bottom end. Positive outside the projected circle (an
    ellipse), negative inside, zero on it, so a point anywhere on the rim fits. An end whose radius is
    zero (a cone's tip) has no rim and returns 0; a rim behind the camera returns a large penalty.
    """
    r = float(limb["r1"] if end > 0 else limb["r0"])
    if r <= 1e-9:
        return 0.0
    up = np.asarray(limb["up"], dtype=float)
    a = np.cross(up, [0.0, 0.0, 1.0] if abs(up[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    c = np.asarray(limb["centre"], dtype=float) + end * 0.5 * float(limb["height"]) * up
    P = c + r * (np.outer(np.cos(th), a) + np.outer(np.sin(th), b))
    Xc = P @ np.asarray(R, dtype=float).T + np.asarray(t, dtype=float)
    if np.any(Xc[:, 2] <= 1.0):
        return 1e3
    uv = np.column_stack([f_px * Xc[:, 0] / Xc[:, 2] + cx, f_px * Xc[:, 1] / Xc[:, 2] + cy])
    A, B = uv, np.roll(uv, -1, axis=0)
    E = B - A
    p = np.asarray(xy, dtype=float)
    tpar = np.clip(((p - A) * E).sum(axis=1) / np.maximum((E * E).sum(axis=1), 1e-12), 0.0, 1.0)
    dist = float(np.min(np.linalg.norm(p - (A + tpar[:, None] * E), axis=1)))
    cross = E[:, 0] * (p[1] - A[:, 1]) - E[:, 1] * (p[0] - A[:, 0])
    inside = bool(np.all(cross >= 0.0) or np.all(cross <= 0.0))  # the projected circle is convex
    return -dist if inside else dist


def round_marks_residuals(
    R: np.ndarray, t: np.ndarray, f_px: float, cx: float, cy: float, limb: Mapping[str, Any],
    mark: "RoundMarks | np.ndarray", n: int = 128, with_extent: bool = True,
) -> np.ndarray:
    """All residuals (pixels) of the marks on one round solid: silhouette edges, rim points, any whole outline."""
    if not isinstance(mark, RoundMarks):
        return round_limb_residuals(R, t, f_px, cx, cy, limb, np.asarray(mark, dtype=float), n=n)
    parts = []
    if any(len(a) >= 2 for a in mark.sides):
        parts.append(round_side_residuals(R, t, f_px, cx, cy, limb, mark.sides, with_extent=with_extent))
    if mark.rims:
        parts.append(np.array([round_rim_residual(R, t, f_px, cx, cy, limb, e, p, n=n) for e, p in mark.rims]))
    if mark.outline is not None and len(mark.outline) >= 3:
        parts.append(round_limb_residuals(R, t, f_px, cx, cy, limb, mark.outline, n=n))
    return np.concatenate(parts) if parts else np.zeros(0)


def _seed_reference_cameras(
    reference: ReferenceObject | None,
    by_photo: Mapping[str, list[MarkFile]],
    pts_obs: Mapping[str, Mapping[str, tuple[float, float]]],
    sizes: Mapping[str, tuple[int, int]],
    initial_poses: Mapping[str, CameraPoseEstimate | CameraResult] | None,
    options: BundleOptions,
) -> tuple[dict[str, np.ndarray], dict[str, float], set[str]]:
    cam_vecs: dict[str, np.ndarray] = {}
    f_starts: dict[str, float] = {}
    ref_posed: set[str] = set()

    if initial_poses is not None:
        for pid, est in initial_poses.items():
            if pid in sizes:
                cam_vecs[pid] = _cam_vec_from_estimate(est)
                f_starts[pid] = float(est.f_px)
                if getattr(est, "from_reference", True):
                    ref_posed.add(pid)
        return cam_vecs, f_starts, ref_posed

    if reference is None:
        return cam_vecs, f_starts, ref_posed

    active = reference.active_features()
    for pid, mfs in sorted(by_photo.items()):
        obs = pts_obs.get(pid, {})
        matched_ids = [fid for fid in sorted(active) if fid in obs]
        if not reference.has_usable_coverage(
            matched_ids,
            min_points=options.min_ref_points,
            min_per_plane=options.min_ref_per_plane,
        ):
            continue
        w, h = sizes[pid]
        synth_mf = MarkFile(
            photo_id=pid,
            feature_set=mfs[0].feature_set,
            width=w,
            height=h,
            points={fid: marks.PointMark(id=fid, x=obs[fid][0], y=obs[fid][1]) for fid in matched_ids},
        )
        try:
            est = refobj.estimate_camera_pose(reference, synth_mf, free_f=True)
        except refobj.ReferenceError:
            continue
        if est.rms_px >= 0.02 * max(w, h):
            continue
        if est.f_px >= options.max_start_f_factor * max(w, h):
            continue
        cam_vecs[pid] = _cam_vec_from_estimate(est)
        f_starts[pid] = float(est.f_px)
        ref_posed.add(pid)

    return cam_vecs, f_starts, ref_posed


def _pnp_pose_for_photo(
    X: np.ndarray,
    x2: np.ndarray,
    width: int,
    height: int,
    options: BundleOptions,
) -> tuple[np.ndarray, float] | None:
    if len(X) < 6:
        return None
    sv = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    if sv[0] <= 1e-12 or sv[2] < 1e-3 * sv[0]:
        return None

    max_dim = float(max(width, height))
    best: tuple[np.ndarray, float] | None = None
    for kf in options.pnp_f_factors:
        f0 = float(kf * max_dim)
        K = np.array([[f0, 0.0, width / 2.0], [0.0, f0, height / 2.0], [0.0, 0.0, 1.0]])
        ok, rv0, t0 = cv2.solvePnP(X, x2, K, None, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            continue
        x_init = np.concatenate([rv0.ravel(), t0.ravel(), [math.log(f0)]])
        lo = [-np.inf] * 6 + [math.log(options.f_min_factor * max_dim)]
        hi = [np.inf] * 6 + [math.log(options.f_max_factor * max_dim)]

        def res(vec: np.ndarray) -> np.ndarray:
            cvec = np.array([*vec[:6], vec[6], 0.0, 0.0], dtype=float)
            q, z = _project_cam_vec(cvec, X, width, height)
            return np.where(z[:, None] > 1.0, q - x2, 1e3).ravel()

        try:
            sol = least_squares(
                res,
                x_init,
                bounds=(lo, hi),
                loss=options.loss,
                f_scale=options.f_scale,
                max_nfev=300,
            )
        except Exception:
            continue
        rr = res(sol.x).reshape(-1, 2)
        rms = float(math.sqrt(float(np.mean(np.sum(rr**2, axis=1)))))
        if best is None or rms < best[1]:
            best = (np.array([*sol.x[:6], sol.x[6], 0.0, 0.0], dtype=float), rms)

    if best is None or best[1] >= options.pnp_max_rms_frac * max_dim:
        return None
    return best[0], float(math.exp(best[0][6]))


def _camera_priors(
    C: np.ndarray,
    C_start: np.ndarray,
    f_starts: np.ndarray,
    sizes: Sequence[tuple[int, int]],
    ref_posed_mask: Sequence[bool],
    lock_ref_pose: bool,
    options: BundleOptions,
) -> list[float]:
    pri: list[float] = []
    pw = options.prior_weight
    for c_idx, (w, h) in enumerate(sizes):
        pri.append((C[c_idx, 6] - math.log(f_starts[c_idx])) / options.prior_f * pw)
        pri.append(C[c_idx, 7] / (options.prior_pp * w) * pw)
        pri.append(C[c_idx, 8] / (options.prior_pp * h) * pw)
        if lock_ref_pose and ref_posed_mask[c_idx]:
            pri.extend(
                ((C[c_idx, :3] - C_start[c_idx, :3]) / options.prior_ref_pose_rot * pw).tolist()
            )
            t_scale = max(float(np.linalg.norm(C_start[c_idx, 3:6])), 1.0)
            pri.extend(
                (
                    (C[c_idx, 3:6] - C_start[c_idx, 3:6])
                    / (options.prior_ref_pose_trans * t_scale)
                    * pw
                ).tolist()
            )
    return pri


def _camera_bounds(
    sizes: Sequence[tuple[int, int]], options: BundleOptions, ndist: int = 0
) -> tuple[list[float], list[float]]:
    lo: list[float] = []
    hi: list[float] = []
    for w, h in sizes:
        m = float(max(w, h))
        lo.extend(
            [-np.inf] * 6
            + [
                math.log(options.f_min_factor * m),
                -options.pp_max_factor * w,
                -options.pp_max_factor * h,
            ]
            + [-1.0] * ndist
        )
        hi.extend(
            [np.inf] * 6
            + [
                math.log(options.f_max_factor * m),
                options.pp_max_factor * w,
                options.pp_max_factor * h,
            ]
            + [1.0] * ndist
        )
    return lo, hi


def _gn_covariance(sol: Any, n_res: int, n_params: int) -> np.ndarray | None:
    if sol.jac is None or n_params == 0:
        return None
    J = sol.jac.toarray() if hasattr(sol.jac, "toarray") else np.asarray(sol.jac, dtype=float)
    dof = max(n_res - n_params, 1)
    return np.linalg.pinv(J.T @ J) * (2.0 * float(sol.cost) / dof)


def solve_point_bundle(
    mark_files: Sequence[MarkFile],
    *,
    reference: ReferenceObject | None = None,
    initial_poses: Mapping[str, CameraPoseEstimate | CameraResult] | None = None,
    skip_photos: Iterable[str] = (),
    options: BundleOptions | None = None,
) -> PointBundleResult:
    """Solve staged point-based bundle adjustment over cameras and unknown 3D points."""
    opts = options or BundleOptions()
    ndist = _n_dist(opts)
    npc = CAM_NP + ndist
    skip = set(skip_photos)
    sizes, pts_obs, _, by_photo = _group_mark_files(
        mark_files, skip, qualify_ids=opts.qualify_ids
    )
    if not pts_obs:
        raise BundleError("No point mark observations supplied")

    active_ref = reference.active_features() if reference is not None else {}
    cam_vecs, f_starts, ref_posed = _seed_reference_cameras(
        reference, by_photo, pts_obs, sizes, initial_poses, opts
    )
    if not cam_vecs:
        raise BundleError("No cameras could be initialized from reference features or initial_poses")

    unknown_ids = sorted(
        {fid for obs in pts_obs.values() for fid in obs if fid not in active_ref}
    )
    tri_pts: dict[str, tuple[np.ndarray, int, float]] = {}

    def refresh_triangulation() -> None:
        for fid in unknown_ids:
            cvs, px_list, sz_list = [], [], []
            for pid in sorted(cam_vecs):
                if fid in pts_obs[pid]:
                    cvs.append(cam_vecs[pid])
                    px_list.append(pts_obs[pid][fid])
                    sz_list.append(sizes[pid])
            res = triangulate_point(cvs, px_list, sz_list)
            if res is not None:
                tri_pts[fid] = (res[0], len(cvs), res[1])

    refresh_triangulation()
    for _ in range(6):
        added = 0
        for pid in sorted(pts_obs):
            if pid in cam_vecs:
                continue
            ks = [fid for fid in pts_obs[pid] if fid in active_ref or fid in tri_pts]
            if len(ks) < 6:
                continue
            X = np.asarray(
                [active_ref[fid].xyz if fid in active_ref else tri_pts[fid][0] for fid in ks],
                dtype=float,
            )
            x2 = np.asarray([pts_obs[pid][fid] for fid in ks], dtype=float)
            w, h = sizes[pid]
            pnp = _pnp_pose_for_photo(X, x2, w, h, opts)
            if pnp is not None:
                cam_vecs[pid], f_starts[pid] = pnp
                added += 1
        if not added:
            break
        refresh_triangulation()

    posed = [
        pid
        for pid in sorted(cam_vecs)
        if math.exp(float(cam_vecs[pid][6])) < opts.max_start_f_factor * max(sizes[pid])
    ]
    if not posed:
        raise BundleError("No non-degenerate posed photographs remain")

    use_pts = [
        fid
        for fid in unknown_ids
        if fid in tri_pts and sum(1 for pid in posed if fid in pts_obs[pid]) >= opts.min_views
    ]
    p_idx = {fid: i for i, fid in enumerate(use_pts)}
    c_idx_map = {pid: i for i, pid in enumerate(posed)}

    terms: list[tuple[int, int, tuple[float, float], np.ndarray]] = []
    for pid in posed:
        ci = c_idx_map[pid]
        for fid, xy in sorted(pts_obs[pid].items()):
            if fid in active_ref:
                terms.append((ci, -1, xy, active_ref[fid].xyz))
            elif fid in p_idx:
                terms.append((ci, p_idx[fid], xy, np.zeros(3, dtype=float)))

    if not terms:
        raise BundleError("No valid point observations among posed cameras")

    nC, nP, nT = len(posed), len(use_pts), len(terms)
    tc = np.asarray([t[0] for t in terms], dtype=int)
    tk = np.asarray([t[1] for t in terms], dtype=int)
    txy = np.asarray([t[2] for t in terms], dtype=float)
    tX = np.asarray([t[3] for t in terms], dtype=float)
    posed_sizes = [sizes[pid] for pid in posed]
    sc2000 = np.asarray([2000.0 / max(sz) for sz in posed_sizes], dtype=float)
    ref_mask = [pid in ref_posed for pid in posed]
    f_arr = np.asarray([f_starts[pid] for pid in posed], dtype=float)

    C0 = np.asarray([cam_vecs[pid][:CAM_NP] for pid in posed], dtype=float)
    C0 = np.hstack([C0, np.zeros((len(posed), ndist))])  # k terms start at zero
    C_init = C0.copy()
    n_marks = np.bincount(tc, minlength=nC)
    k_rep = _k_groups(posed, by_photo, opts)
    k_own = (k_rep == np.arange(nC)).astype(float)  # one prior per shared k, on its first camera
    P0 = np.asarray([tri_pts[fid][0] for fid in use_pts], dtype=float) if nP else np.zeros((0, 3))

    stage_rms: dict[str, tuple[float, float]] = {}
    final_sol = None
    final_nr = 0
    final_nx = 0

    stages = [
        ("A_points", np.zeros(nC, dtype=bool), True, False),
        ("B_ref_cams_points", np.asarray(ref_mask, dtype=bool), True, True),
        ("C_all_cams_points", np.ones(nC, dtype=bool), True, False),
    ]

    for label, free_cam_mask, free_pts, lock_ref_pose in stages:
        free_cams = np.where(free_cam_mask)[0]
        if len(free_cams) == 0 and not (free_pts and nP > 0):
            continue
        fc_map = {int(c): i for i, c in enumerate(free_cams)}
        nfc = len(free_cams)
        cp = npc if label.startswith("C") else CAM_NP  # distortion is free only in the last stage
        kd = cp - CAM_NP

        def unpack(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            C = C0.copy()
            P = P0.copy()
            if nfc:
                C[free_cams, :cp] = vec[: cp * nfc].reshape(nfc, cp)
            if kd:
                C[:, CAM_NP:cp] = C[k_rep, CAM_NP:cp]
            if free_pts and nP:
                P = vec[cp * nfc :].reshape(nP, 3)
            return C, P

        def resid(vec: np.ndarray) -> np.ndarray:
            C, P = unpack(vec)
            X = np.where((tk >= 0)[:, None], P[np.maximum(tk, 0)], tX) if nP else tX
            out = np.zeros((nT, 2), dtype=float)
            for ci, (w, h) in enumerate(posed_sizes):
                m = tc == ci
                if not np.any(m):
                    continue
                q, z = _project_cam_vec(C[ci], X[m], w, h)
                q = distort_px(q, C[ci], w, h) if kd else q
                out[m] = np.where(z[:, None] > 1.0, q - txy[m], 1e3) * sc2000[ci]
            pri = _camera_priors(C, C_init, f_arr, posed_sizes, ref_mask, lock_ref_pose, opts)
            if kd:
                pri.extend((C[:, CAM_NP:cp] / opts.distortion_prior * opts.prior_weight * k_own[:, None]).ravel().tolist())
            return np.concatenate([out.ravel(), np.asarray(pri, dtype=float)])

        nx = cp * nfc + (3 * nP if free_pts else 0)
        n_pri = sum(3 + (6 if (lock_ref_pose and rm) else 0) for rm in ref_mask) + kd * nC
        nr = 2 * nT + n_pri
        S = lil_matrix((nr, nx), dtype=int)
        for i in range(nT):
            ci = int(tc[i])
            if ci in fc_map:
                col = cp * fc_map[ci]
                S[2 * i : 2 * i + 2, col : col + cp] = 1
                _add_k_cols(S, slice(2 * i, 2 * i + 2), ci, k_rep, fc_map, 0, cp)
            if free_pts and tk[i] >= 0:
                pcol = cp * nfc + 3 * int(tk[i])
                S[2 * i : 2 * i + 2, pcol : pcol + 3] = 1
        row = 2 * nT
        for ci in range(nC):
            k = 3 + (6 if (lock_ref_pose and ref_mask[ci]) else 0)
            if ci in fc_map:
                col = cp * fc_map[ci]
                S[row : row + k, col : col + cp] = 1
            row += k
        for ci in range(nC):  # k priors, camera by camera (k1[, k2])
            if kd and ci in fc_map:
                col = cp * fc_map[ci]
                S[row : row + kd, col : col + cp] = 1
            row += kd if kd else 0

        x0 = np.concatenate(
            [
                C0[free_cams, :cp].ravel() if nfc else np.zeros(0),
                P0.ravel() if (free_pts and nP) else np.zeros(0),
            ]
        )
        lo_c, hi_c = _camera_bounds([posed_sizes[c] for c in free_cams], opts, kd)
        lo = np.asarray(lo_c + ([-np.inf] * (3 * nP) if (free_pts and nP) else []), dtype=float)
        hi = np.asarray(hi_c + ([np.inf] * (3 * nP) if (free_pts and nP) else []), dtype=float)

        r0 = resid(x0)
        sol = least_squares(
            resid,
            x0,
            jac_sparsity=S.tocsr(),
            bounds=(lo, hi),
            loss=opts.loss,
            f_scale=opts.f_scale,
            max_nfev=opts.max_nfev,
            x_scale="jac",
            method="trf",
        )
        C0, P0 = unpack(sol.x)
        r1 = resid(sol.x)
        rms0 = float(math.sqrt(float(np.mean(r0[: 2 * nT] ** 2))))
        rms1 = float(math.sqrt(float(np.mean(r1[: 2 * nT] ** 2))))
        stage_rms[label] = (rms0, rms1)
        final_sol, final_nr, final_nx = sol, nr, nx

    cov = _gn_covariance(final_sol, final_nr, final_nx)
    cov_base = npc * len(posed)  # Stage C has all posed cameras free
    k_sds, k_warns = (
        _k_report(C0, cov, 0, npc, ndist, posed, opts.distortion_prior, n_marks, opts.distortion_min_marks, k_rep)
        if ndist else ({}, [])
    )

    cam_results: dict[str, CameraResult] = {}
    all_obs_err2: list[float] = []
    for ci, pid in enumerate(posed):
        w, h = sizes[pid]
        m = tc == ci
        X_sub = np.where((tk[m] >= 0)[:, None], P0[np.maximum(tk[m], 0)], tX[m]) if nP else tX[m]
        q, _ = _project_cam_vec(C0[ci], X_sub, w, h)
        q = distort_px(q, C0[ci], w, h) if ndist else q
        errs = np.hypot(*(q - txy[m]).T) * sc2000[ci]
        all_obs_err2.extend((errs**2).tolist())
        cam_results[pid] = CameraResult(
            photo_id=pid,
            width=w,
            height=h,
            rvec=C0[ci, :3].copy(),
            t=C0[ci, 3:6].copy(),
            f_px=float(math.exp(float(C0[ci, 6]))),
            f_start_px=float(f_starts[pid]),
            pp_offset=(float(C0[ci, 7]), float(C0[ci, 8])),
            rms_px2000=float(math.sqrt(float(np.mean(errs**2)))),
            n_obs=int(np.sum(m)),
            from_reference=(pid in ref_posed),
            k1=float(C0[ci, 9]) if ndist else 0.0,
            k2=float(C0[ci, 10]) if ndist > 1 else 0.0,
            k_sd=k_sds.get(pid),
        )

    bundle_warnings: list[str] = list(k_warns)
    point_results: dict[str, PointEstimate] = {}
    cov_offsets: dict[str, int] = {}
    for i, fid in enumerate(use_pts):
        cvs, px_list, sz_list = [], [], []
        for ci, pid in enumerate(posed):
            if fid in pts_obs[pid]:
                cvs.append(C0[ci])
                px_list.append(pts_obs[pid][fid])
                sz_list.append(sizes[pid])
        tri_info = triangulate_point(cvs, px_list, sz_list)
        max_ang = tri_info[1] if tri_info is not None else 0.0
        sd_xyz = None
        if cov is not None and cov.shape[0] >= cov_base + 3 * (i + 1):
            off = cov_base + 3 * i
            cov_offsets[fid] = off
            sd_xyz = np.array(
                [math.sqrt(max(float(cov[off + j, off + j]), 0.0)) for j in range(3)],
                dtype=float,
            )
        p_warns: list[str] = []
        if max_ang < opts.min_ray_angle_deg:
            msg = (
                f"Point {fid!r} has narrow ray angle ({max_ang:.1f} deg); "
                "depth along line of sight is weakly determined."
            )
            p_warns.append(msg)
            bundle_warnings.append(msg)
        point_results[fid] = PointEstimate(
            id=fid,
            xyz=P0[i].copy(),
            sd_xyz=sd_xyz,
            n_views=len(cvs),
            max_ray_angle_deg=max_ang,
            warnings=p_warns,
        )

    overall_rms = float(math.sqrt(float(np.mean(all_obs_err2)))) if all_obs_err2 else 0.0
    overall_comp_rms = (
        float(math.sqrt(0.5 * float(np.mean(all_obs_err2)))) if all_obs_err2 else 0.0
    )
    return PointBundleResult(
        cameras=cam_results,
        points=point_results,
        stage_rms_px2000=stage_rms,
        overall_rms_px2000=overall_rms,
        overall_component_rms_px2000=overall_comp_rms,
        covariance=cov,
        point_cov_offset=cov_offsets,
        warnings=bundle_warnings,
    )


def facade_edge_error(
    line_point: np.ndarray,
    line_dir: np.ndarray,
    rvec: np.ndarray,
    t: np.ndarray,
    endpoints_px: tuple[np.ndarray, np.ndarray],
    f_px: float,
    width: int,
    height: int,
    pp_offset: tuple[float, float] = (0.0, 0.0),
) -> float:
    """Exact Facade edge disparity ``m^T (A_px^T B A_px) m`` in squared pixels (eq. 5.4).

    Uses ``m = R (v x (d - C))`` (eq. 5.3) with ``C = -R^T t`` and
    ``A_px = [[u1 - cx, v1 - cy, f], [u2 - cx, v2 - cy, f]]``.
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float))
    C = -R.T @ np.asarray(t, dtype=float)
    v = np.asarray(line_dir, dtype=float)
    v_norm = float(np.linalg.norm(v))
    if v_norm > 1e-12:
        v = v / v_norm
    m = R @ np.cross(v, np.asarray(line_point, dtype=float) - C)
    denom2 = float(m[0] ** 2 + m[1] ** 2)
    if denom2 <= 1e-24:
        return 1e8

    p1, p2 = endpoints_px
    length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    cx = width / 2.0 + pp_offset[0]
    cy = height / 2.0 + pp_offset[1]
    A = np.array(
        [
            [float(p1[0]) - cx, float(p1[1]) - cy, float(f_px)],
            [float(p2[0]) - cx, float(p2[1]) - cy, float(f_px)],
        ],
        dtype=float,
    )
    B = (length / (3.0 * denom2)) * np.array([[1.0, 0.5], [0.5, 1.0]], dtype=float)
    return float(m @ (A.T @ B @ A) @ m)


def facade_edge_residuals_rt(
    line_point: np.ndarray,
    line_dir: np.ndarray,
    R: np.ndarray,
    cam_centre: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
    endpoints_px: tuple[np.ndarray, np.ndarray],
    length_ref_px: float = 100.0,
) -> tuple[float, float]:
    """Fast precomputed-camera Facade edge residuals (eq. 5.4 square-root factor)."""
    v = np.asarray(line_dir, dtype=float)
    vn = float(np.linalg.norm(v))
    if vn > 1e-12:
        v = v / vn
    w = np.asarray(line_point, dtype=float) - cam_centre
    # explicit v x w (np.cross is several times slower for single 3-vectors)
    m = R @ np.array(
        [v[1] * w[2] - v[2] * w[1], v[2] * w[0] - v[0] * w[2], v[0] * w[1] - v[1] * w[0]]
    )
    denom = float(math.hypot(float(m[0]), float(m[1])))
    if denom <= 1e-12:
        return (1e3, 1e3)

    p1, p2 = endpoints_px
    h1 = (float(m[0]) * (float(p1[0]) - cx) + float(m[1]) * (float(p1[1]) - cy) + float(m[2]) * f_px) / denom
    h2 = (float(m[0]) * (float(p2[0]) - cx) + float(m[1]) * (float(p2[1]) - cy) + float(m[2]) * f_px) / denom
    length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    w_len = length / max(length_ref_px, 1e-9)
    return (
        math.sqrt(w_len) * 0.5 * (h1 + h2),
        math.sqrt(w_len / 12.0) * (h1 - h2),
    )


def facade_edge_residuals(
    line_point: np.ndarray,
    line_dir: np.ndarray,
    cam_vec: np.ndarray,
    endpoints_px: tuple[np.ndarray, np.ndarray],
    width: int,
    height: int,
    length_ref_px: float = 100.0,
) -> tuple[float, float]:
    """Return 2 signed residuals whose sum of squares matches ``Err_i / length_ref_px``."""
    R, _ = cv2.Rodrigues(cam_vec[:3])
    C = -R.T @ cam_vec[3:6]
    f_px = math.exp(float(cam_vec[6]))
    cx = width / 2.0 + float(cam_vec[7])
    cy = height / 2.0 + float(cam_vec[8])
    return facade_edge_residuals_rt(
        line_point, line_dir, R, C, f_px, cx, cy, endpoints_px, length_ref_px
    )


def seed_round_instance_poses(
    spec: ModelSpec,
    dims: Mapping[str, float],
    limb_obs: Mapping[str, Mapping[str, np.ndarray]],
    limb_lookup: Mapping[str, tuple[str, str]],
    cam_vecs: Mapping[str, np.ndarray],
    sizes: Mapping[str, tuple[int, int]],
    instances: Sequence[str],
    *,
    n_starts: int = 48,
    seed: int = 0,
    point_obs: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    point_map: Mapping[str, tuple[str, str, str]] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Start poses for model instances observed only through round solids (silhouette edges, rim and
    end-face-centre marks).

    The cameras are taken as known (approximate is enough). For each instance seen in two or
    more photographs: the mean of its clicks in every photograph is a ray towards the instance;
    the rays are intersected for a start position, and the pose (rotation vector and translation)
    is then refined from ``n_starts`` random rotations by robust least squares on the outline
    residuals (silhouette edges, rim points, and the end-face centres given as ``point_obs`` with
    ``point_map``), keeping the lowest cost. Rotation about a cylinder's own axis does not change
    its outline, so it is left at whatever the fit reached.

    Instances with fewer than two photographs, or whose outlines cannot be fitted (cost not
    finite), are left out of the result: the caller keeps the identity pose for them. Dome
    horizons are not used. This does not estimate cameras; give the solver ``initial_cameras``.
    """
    from scipy.spatial.transform import Rotation

    rng_seed = np.random.SeedSequence(seed)
    marks_of: dict[str, list[tuple[str, str, Any]]] = {}
    for pid, per in limb_obs.items():
        for lid, mk_ in per.items():
            ins, pn = limb_lookup[lid]
            if _mark_usable(mk_) and ins in instances and pid in cam_vecs:
                marks_of.setdefault(ins, []).append((pid, pn, mk_))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    loc = model.model_round_limbs(spec, dims)
    pts_local = model.model_points(spec, dims) if point_map else {}
    pt_marks_of: dict[str, list[tuple[str, str, str, tuple[float, float]]]] = {}
    for pid, per in (point_obs or {}).items():
        for fid, xy in per.items():
            if fid in (point_map or {}) and pid in cam_vecs:
                ins_, pn_, ft_ = point_map[fid]
                if ins_ in instances and (pn_, ft_) in pts_local:
                    pt_marks_of.setdefault(ins_, []).append((pid, pn_, ft_, xy))
    for k, ins in enumerate(instances):
        mk = marks_of.get(ins, [])
        pk = pt_marks_of.get(ins, [])
        pids = sorted({m[0] for m in mk} | {m[0] for m in pk})
        if len(pids) < 2 or not mk:
            continue
        prims = sorted({m[1] for m in mk})
        c_ref = np.mean([loc[(pn, model.LIMB_FEATURE)]["centre"] for pn in prims], axis=0)
        # a ray through the mean click of each photograph, intersected
        rays_cam, rays_px, rays_sz = [], [], []
        for pid in pids:
            allpts = np.vstack([_mark_points(m[2]) for m in mk if m[0] == pid] + [np.array([m[3]]) for m in pk if m[0] == pid])
            rays_cam.append(cam_vecs[pid])
            rays_px.append(tuple(allpts.mean(axis=0)))
            rays_sz.append(sizes[pid])
        tri = triangulate_point(rays_cam, rays_px, rays_sz)
        if tri is None:
            continue
        X0 = tri[0]
        geo = []
        for pid, pn, pts in mk:
            cv_ = cam_vecs[pid]
            w, h = sizes[pid]
            R_c = cv2.Rodrigues(cv_[:3])[0]
            geo.append((pn, pts, R_c, cv_[3:6], math.exp(float(cv_[6])), w / 2.0 + float(cv_[7]), h / 2.0 + float(cv_[8]), 2000.0 / max(w, h)))

        geo_pt = []
        for pid, pn, ft, xy in pk:
            cv_ = cam_vecs[pid]
            w, h = sizes[pid]
            geo_pt.append((pts_local[(pn, ft)], np.asarray(xy, dtype=float), cv2.Rodrigues(cv_[:3])[0], cv_[3:6],
                           math.exp(float(cv_[6])), w / 2.0 + float(cv_[7]), h / 2.0 + float(cv_[8]), 2000.0 / max(w, h)))

        def resid(x: np.ndarray) -> np.ndarray:
            R_i = cv2.Rodrigues(x[:3])[0]
            parts = []
            for pn, pts, R_c, t_c, f, cx, cy, sc in geo:
                lm = loc[(pn, model.LIMB_FEATURE)]  # the instance pose turns the model frame's limb
                lw = dict(lm, centre=R_i @ lm["centre"] + x[3:6], up=R_i @ lm["up"])
                parts.append(round_marks_residuals(R_c, t_c, f, cx, cy, lw, pts, n=48) * sc)
            for X_loc, xy, R_c, t_c, f, cx, cy, sc in geo_pt:  # end-face centres: ordinary reprojection
                Xc = R_c @ (R_i @ X_loc + x[3:6]) + t_c
                if Xc[2] <= 1.0:
                    parts.append(np.array([1e3 * sc, 1e3 * sc]))
                else:
                    parts.append(np.array([f * Xc[0] / Xc[2] + cx - xy[0], f * Xc[1] / Xc[2] + cy - xy[1]]) * sc)
            return np.concatenate(parts)

        rots = Rotation.random(n_starts, random_state=np.random.default_rng(rng_seed.spawn(1)[0]))
        screened: list[tuple[float, np.ndarray]] = []
        for rot in rots:  # a few iterations from every start, then refine only the best few
            R0 = rot.as_matrix()
            x0 = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), X0 - R0 @ c_ref])
            try:
                sol = least_squares(resid, x0, loss="soft_l1", f_scale=3.0, max_nfev=8, method="trf")
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(sol.cost):
                screened.append((float(sol.cost), sol.x))
        if not screened:
            continue
        screened.sort(key=lambda c: c[0])
        best_x, best_cost = None, math.inf
        for _c, x in screened[:4]:
            sol = least_squares(resid, x, loss="soft_l1", f_scale=3.0, max_nfev=40, method="trf")
            if np.isfinite(sol.cost) and sol.cost < best_cost:
                best_x, best_cost = sol.x, float(sol.cost)
        if best_x is None:
            continue
        sol = least_squares(resid, best_x, loss="soft_l1", f_scale=3.0, max_nfev=60, method="trf")
        out[ins] = (cv2.Rodrigues(sol.x[:3])[0], sol.x[3:6].copy())
    return out


def refine_round_ends(
    spec: ModelSpec,
    dims: Mapping[str, float],
    poses: Mapping[str, tuple[np.ndarray, np.ndarray]],
    cameras: Mapping[str, "CameraResult"],
    point_obs: Mapping[str, Mapping[str, tuple[float, float]]],
    point_map: Mapping[str, tuple[str, str, str]],
    limb_obs: Mapping[str, Mapping[str, Any]] | None = None,
    limb_lookup: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Slide each single-cylinder (or cone) instance along its axis, and estimate its length, from end-face centres.

    The axis (rotation) of every pose is taken as known, e.g. from the silhouette edges. A marked end-face
    centre is a ray from a camera; the point where that ray passes closest to the axis gives that end's
    position along it. With both ends seen the instance is centred between them and the primitive's height
    is estimated; with one end seen the instance is slid so that end sits where marked and the length is left
    alone. Rays within 10 degrees of the axis (an end-on view) are skipped. Returns ``(poses, heights)`` with
    ``heights`` the estimated length per primitive name (median over the instances that gave one). An instance
    whose marked top end lies below its marked bottom end is turned end for end (the names of the flipped
    instances are left in ``refine_round_ends.last_flipped``).
    """
    round_pns = {pn for (pn, _) in model.model_round_limbs(spec, dims)}
    loc = model.model_round_limbs(spec, dims)
    new_poses = dict(poses)
    per_prim: dict[str, list[float]] = {}
    flipped: list[str] = []
    ends: dict[str, dict[int, list[float]]] = {}
    for pid, per in point_obs.items():
        cam = cameras.get(pid)
        if cam is None:
            continue
        C = -cam.R.T @ np.asarray(cam.t, dtype=float)
        cx, cy = cam.width / 2.0 + cam.pp_offset[0], cam.height / 2.0 + cam.pp_offset[1]
        for fid, xy in per.items():
            if fid not in point_map:
                continue
            ins, pn, ft = point_map[fid]
            if pn not in round_pns or ft not in model.ROUND_END_FACES or ins not in poses:
                continue
            if sum(1 for p in spec.primitives.values() if is_round_prim(p)) != 1 or len(spec.primitives) != 1:
                continue  # stacked or mixed instances are left to the solver
            R_i, t_i = poses[ins]
            c0 = R_i @ loc[(pn, model.LIMB_FEATURE)]["centre"] + t_i
            u = R_i @ loc[(pn, model.LIMB_FEATURE)]["up"]
            d = cam.R.T @ np.array([(xy[0] - cx) / cam.f_px, (xy[1] - cy) / cam.f_px, 1.0])
            d /= np.linalg.norm(d)
            if abs(float(d @ u)) > math.cos(math.radians(10.0)):
                continue
            # closest approach of the ray C + l d to the axis c0 + s u: minimise |C + l d - c0 - s u|
            w0 = C - c0
            a_, b_, c_ = float(d @ d), float(d @ u), float(u @ u)
            den = a_ * c_ - b_ * b_
            if den < 1e-9:
                continue
            s_ = (a_ * float(u @ w0) - b_ * float(d @ w0)) / den  # position along the axis from the centre
            ends.setdefault(ins, {}).setdefault(1 if ft == "f+y" else -1, []).append(s_)
    for ins, e in ends.items():
        pn = next(iter(round_pns))
        R_i, t_i = poses[ins]
        u = R_i @ loc[(pn, model.LIMB_FEATURE)]["up"]
        h = float(loc[(pn, model.LIMB_FEATURE)]["height"])
        top = float(np.mean(e[1])) if 1 in e else None
        bot = float(np.mean(e[-1])) if -1 in e else None
        if top is not None and bot is not None and top < bot:
            # The silhouette edges cannot tell the two ends apart, so the axis may point the wrong way round:
            # turn the instance end for end (180 degrees about a perpendicular axis through its centre).
            R_i = R_i @ np.diag([1.0, -1.0, -1.0])
            u = -u
            top, bot = -top, -bot
            new_poses[ins] = (R_i, t_i)
            flipped.append(ins)
        if top is not None and bot is not None:
            shift, length = 0.5 * (top + bot), top - bot
            if length > 1e-6:
                per_prim.setdefault(pn, []).append(length)
        elif top is not None or bot is not None:
            # one end seen: put it where it was marked, the length as it is. The body may extend from that end
            # either way along the axis: keep the placement under which the silhouette marks fit better.
            def place(R_, u_, sgn):
                s_end = (top if top is not None else bot) * sgn
                return (R_, t_i + (s_end - 0.5 * h * (1.0 if top is not None else -1.0)) * u_)

            cand = [place(R_i, u, 1.0), place(R_i @ np.diag([1.0, -1.0, -1.0]), -u, -1.0)]
            if limb_obs is not None and limb_lookup is not None:
                costs = []
                for Rc_, tc_ in cand:
                    lm0 = loc[(pn, model.LIMB_FEATURE)]
                    lw = dict(lm0, centre=Rc_ @ lm0["centre"] + tc_, up=Rc_ @ lm0["up"])
                    tot = 0.0
                    for pid, per in limb_obs.items():
                        cam = cameras.get(pid)
                        for lid, mk_ in per.items():
                            if cam is not None and limb_lookup[lid][0] == ins:
                                r_ = round_marks_residuals(
                                    cam.R, cam.t, cam.f_px, cam.width / 2.0 + cam.pp_offset[0],
                                    cam.height / 2.0 + cam.pp_offset[1], lw, mk_,
                                ) * (2000.0 / max(cam.width, cam.height))
                                tot += float(np.sum(np.minimum(r_ * r_, 1e4)))
                    costs.append(tot)
                new_poses[ins] = cand[int(np.argmin(costs))]
            else:
                new_poses[ins] = cand[0]
            continue
        new_poses[ins] = (R_i, t_i + shift * u)
    refine_round_ends.last_flipped = flipped  # type: ignore[attr-defined]
    return new_poses, {pn: float(np.median(v)) for pn, v in per_prim.items()}


def is_round_prim(prim: Any) -> bool:
    return model.is_round_upright(prim)


def instance_outline_rms(
    spec: ModelSpec,
    dims: Mapping[str, float],
    poses: Mapping[str, tuple[np.ndarray, np.ndarray]],
    cameras: Mapping[str, "CameraResult"],
    limb_obs: Mapping[str, Mapping[str, np.ndarray]],
    limb_lookup: Mapping[str, tuple[str, str]],
) -> dict[str, float]:
    """Outline RMS (pixels, 2000 px scale) of every instance's round-solid marks at the given solution."""
    acc: dict[str, list[float]] = {}
    for pid, per in limb_obs.items():
        cam = cameras.get(pid)
        if cam is None:
            continue
        sc = 2000.0 / max(cam.width, cam.height)
        for lid, pts in per.items():
            ins, pn = limb_lookup[lid]
            key = (pn, model.LIMB_FEATURE)
            lm = model.model_round_limbs(spec, dims, pose=poses[ins]).get(key)
            if lm is None:
                continue
            r = round_marks_residuals(
                cam.R, cam.t, cam.f_px, cam.width / 2.0 + cam.pp_offset[0], cam.height / 2.0 + cam.pp_offset[1],
                lm, pts, with_extent=False,
            ) * sc
            acc.setdefault(ins, []).extend(r.tolist())
    return {k: float(math.sqrt(float(np.mean(np.square(v))))) for k, v in acc.items()}


def _match_model_edges(
    spec: ModelSpec,
    edge_obs: Mapping[str, Mapping[str, tuple[np.ndarray, np.ndarray]]],
) -> dict[str, tuple[str, str, str]]:
    """Map observed edge mark IDs to ``(instance, primitive, edge_key)``."""
    lookup: dict[str, tuple[str, str, str]] = {}
    dims0 = spec.initial_dims()
    sample_edges = model.model_edges(spec, dims0)
    for ins in spec.instances:
        for pn, ek in sample_edges:
            lookup[model.feature_id(ins, pn, ek)] = (ins, pn, ek)
            lookup[f"{ins}_{pn.upper()}_{ek}"] = (ins, pn, ek)
    return {
        eid: lookup[eid]
        for obs in edge_obs.values()
        for eid in obs
        if eid in lookup
    }


def _match_model_points(
    spec: ModelSpec,
    pts_obs: Mapping[str, Mapping[str, tuple[float, float]]],
) -> dict[str, tuple[str, str, str]]:
    lookup = {
        model.feature_id(ins, pn, ft): (ins, pn, ft)
        for ins in spec.instances
        for pn, ft in spec.features
    }
    return {
        fid: lookup[fid]
        for obs in pts_obs.values()
        for fid in obs
        if fid in lookup
    }


def facade_initial_estimate(
    spec: ModelSpec,
    edge_obs: Mapping[str, Mapping[str, tuple[np.ndarray, np.ndarray]]],
    sizes: Mapping[str, tuple[int, int]],
    *,
    focal_guesses: Mapping[str, float] | None = None,
    instance_poses: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Facade thesis section 5.4.3 two-step initial estimate from marked edges.

    Step 1 (eq. 5.8): estimate each camera rotation ``R_j`` from known model
    edge directions ``v_i`` by minimizing ``sum_i (m0^T R_j v_i)^2``.
    Step 2 (eq. 5.9): estimate camera translations ``t_j`` and free model
    dimensions ``dims`` jointly while holding ``R_j`` fixed (with the first
    free dimension anchored to its initial guess if no external scale exists).
    """
    dims0 = spec.initial_dims()
    edge_map = _match_model_edges(spec, edge_obs)
    poses = dict(instance_poses or {})
    for ins in spec.instances:
        poses.setdefault(ins, (np.eye(3), np.zeros(3, dtype=float)))

    sample_edges = model.model_edges(spec, dims0)
    cam_vecs: dict[str, np.ndarray] = {}
    R_init: dict[str, np.ndarray] = {}
    m0_cache: dict[tuple[str, str], np.ndarray] = {}
    inl_eids: dict[str, set[str]] = {}

    for pid in sorted(edge_obs):
        obs = {eid: seg for eid, seg in edge_obs[pid].items() if eid in edge_map}
        if len(obs) < 3:
            continue
        w, h = sizes[pid]
        f_px = float((focal_guesses or {}).get(pid, 1.5 * max(w, h)))
        cx, cy = w / 2.0, h / 2.0
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        pair_eids: list[str] = []
        for eid, (p1, p2) in obs.items():
            r1 = np.array([p1[0] - cx, p1[1] - cy, f_px], dtype=float)
            r2 = np.array([p2[0] - cx, p2[1] - cy, f_px], dtype=float)
            m0 = np.cross(r1, r2)
            mn = float(np.linalg.norm(m0))
            if mn <= 1e-12:
                continue
            m0 /= mn
            m0_cache[(pid, eid)] = m0
            ins, pn, ek = edge_map[eid]
            q0, q1 = sample_edges[(pn, ek)]
            v_world = poses[ins][0] @ (q1 - q0)
            vn = float(np.linalg.norm(v_world))
            if vn > 1e-12:
                pairs.append((m0, v_world / vn))
                pair_eids.append(eid)
        if len(pairs) < 3:
            continue

        # Rotation from edge directions (eq. 5.8), robust to wrongly linked edges. A plain least-squares
        # minimum is dragged by wrong marks, so candidates from many starts are scored by a truncated cost
        # (each mark costs at most tau^2, MSAC), then refined on the marks that candidate explains. tau is
        # about 6 degrees because the focal length is only a guess here (it is solved later in the bundle):
        # a wrong guess alone leaves clean marks several degrees off. Yaw-only starts get stuck for cameras
        # that pitch or roll, hence the random rotations.
        M = np.array([m0 for m0, _ in pairs], dtype=float)
        V = np.array([v for _, v in pairs], dtype=float)

        def rot_res(rv: np.ndarray, M: np.ndarray = M, V: np.ndarray = V) -> np.ndarray:
            R, _ = cv2.Rodrigues(rv)
            return np.einsum("ij,ij->i", M, V @ R.T)

        tau = 0.1
        seed_rng = np.random.default_rng(0)
        seeds = [np.array([0.0, yaw, 0.0]) for yaw in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)]
        seeds += [seed_rng.normal(size=3) * 1.5 for _ in range(40)]
        best_cost, best_rv = math.inf, np.zeros(3, dtype=float)
        for rv0 in seeds:
            sol = least_squares(rot_res, rv0, loss="soft_l1", f_scale=0.05, max_nfev=100)
            cost = float(np.sum(np.minimum(rot_res(sol.x) ** 2, tau * tau)))
            if cost < best_cost:
                best_cost, best_rv = cost, sol.x.copy()
        inl = np.abs(rot_res(best_rv)) < tau
        if int(inl.sum()) >= 3:
            best_rv = least_squares(lambda rv: rot_res(rv)[inl], best_rv, max_nfev=100).x
            inl = np.abs(rot_res(best_rv)) < tau
        inl_eids[pid] = {e for e, ok in zip(pair_eids, inl) if ok} if int(inl.sum()) >= 3 else set(pair_eids)
        R_best, _ = cv2.Rodrigues(best_rv)
        R_init[pid] = R_best

    if not R_init:
        return {}, dims0

    posed = sorted(R_init)
    pts_sample = list(model.model_points(spec, dims0).values())
    if pts_sample:
        ins0 = spec.instances[0]
        cen = poses[ins0][0] @ np.mean(pts_sample, axis=0) + poses[ins0][1]
    else:
        cen = np.zeros(3, dtype=float)

    # Eq. 5.8 has 4 SO(3) axis-flip ambiguities (diag(+-1, +-1, +-1) with det +1).
    # For each camera, pick the flip whose least-squares t places the object at z > 0
    # and gives minimum Facade edge error on the initial guessed dimensions.
    flips = (
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    )
    for pid in posed:
        w, h = sizes[pid]
        f_px = float((focal_guesses or {}).get(pid, 1.5 * max(w, h)))
        cx, cy = w / 2.0, h / 2.0
        best_R = R_init[pid]
        best_t = np.array([0.0, 0.0, 1500.0])
        best_err = math.inf
        obs_eids = [eid for eid in edge_obs[pid] if (pid, eid) in m0_cache and eid in inl_eids.get(pid, ())]
        for F_mat in flips:
            Rc = R_init[pid] @ F_mat
            # Linear eq. 5.9 for camera translation t alone (per camera)
            A_t = []
            b_t = []
            for eid in obs_eids:
                m0 = m0_cache[(pid, eid)]
                ins, pn, ek = edge_map[eid]
                p0_m, p1_m = sample_edges[(pn, ek)]
                R_i, t_i = poses[ins]
                for pt_m in (p0_m, p1_m):
                    Pw = R_i @ pt_m + t_i
                    A_t.append(m0)
                    b_t.append(-float(m0 @ (Rc @ Pw)))
            t_est, _, _, _ = np.linalg.lstsq(np.asarray(A_t), np.asarray(b_t), rcond=None)
            for sgn in (1.0, -1.0):
                tc_try = sgn * t_est
                if (Rc @ cen + tc_try)[2] <= 50.0:
                    continue
                C_try = -Rc.T @ tc_try
                errs_e: list[float] = []
                for eid in obs_eids:
                    ins, pn, ek = edge_map[eid]
                    p0_m, p1_m = sample_edges[(pn, ek)]
                    R_i, t_i = poses[ins]
                    p0_w = R_i @ p0_m + t_i
                    p1_w = R_i @ p1_m + t_i
                    r1, r2 = facade_edge_residuals_rt(
                        p0_w, p1_w - p0_w, Rc, C_try, f_px, cx, cy, edge_obs[pid][eid]
                    )
                    errs_e.append(r1 * r1 + r2 * r2)
                # trimmed: ignore the worst fifth (wrong links must not decide the camera flip)
                err_sum = float(np.sum(sorted(errs_e)[: max(3, int(0.8 * len(errs_e)))]))
                if err_sum < best_err:
                    best_err = err_sum
                    best_R = Rc
                    best_t = tc_try
        R_init[pid] = best_R
        cam_vecs[pid] = np.array(
            [*cv2.Rodrigues(best_R)[0].ravel(), *best_t, math.log(f_px), 0.0, 0.0],
            dtype=float,
        )

    # Step 2 (eq. 5.9): refine all camera translations and non-scale model dims jointly
    free = spec.free_symbols()
    has_constant_dim = len(free) < len(spec.dims)
    scale_free = free if has_constant_dim else (free[1:] if len(free) > 1 else [])
    nC = len(posed)

    def unpack_step2(vec: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        ts = {pid: vec[3 * i : 3 * i + 3].copy() for i, pid in enumerate(posed)}
        d = dict(dims0)
        for j, sym in enumerate(scale_free):
            d[sym] = float(math.exp(float(vec[3 * nC + j])))
        return ts, d

    # Observation arrays built once so each residual evaluation is a few numpy operations.
    s2_obs = [
        (ci_, edge_map[eid], m0_cache[(pid, eid)])
        for ci_, pid in enumerate(posed)
        for eid in edge_obs[pid]
        if (pid, eid) in m0_cache and eid in inl_eids.get(pid, ())
    ]
    s2_cam = np.asarray([o[0] for o in s2_obs], dtype=int)
    s2_m0 = np.asarray([o[2] for o in s2_obs], dtype=float).reshape(-1, 3)
    s2_keys = [(o[1][1], o[1][2]) for o in s2_obs]
    s2_Ri = np.asarray([poses[o[1][0]][0] for o in s2_obs], dtype=float).reshape(-1, 3, 3)
    s2_ti = np.asarray([poses[o[1][0]][1] for o in s2_obs], dtype=float).reshape(-1, 3)
    s2_Rj = np.asarray([R_init[posed[o[0]]] for o in s2_obs], dtype=float).reshape(-1, 3, 3)

    def step2_res(vec: np.ndarray) -> np.ndarray:
        ts, d = unpack_step2(vec)
        ed_local = model.model_edges(spec, d)
        t_cam = np.asarray([ts[pid] for pid in posed], dtype=float)[s2_cam]

        def eq59(X: np.ndarray) -> np.ndarray:
            Xw = np.einsum("nij,nj->ni", s2_Ri, X) + s2_ti
            Xc = np.einsum("nij,nj->ni", s2_Rj, Xw) + t_cam
            return np.sum(s2_m0 * Xc, axis=1)

        P = np.asarray([ed_local[k][0] for k in s2_keys], dtype=float).reshape(-1, 3)
        Q = np.asarray([ed_local[k][1] for k in s2_keys], dtype=float).reshape(-1, 3)
        return np.concatenate([eq59(P), eq59(Q)])

    n_s2 = len(s2_obs)
    S2 = lil_matrix((2 * n_s2, 3 * nC + len(scale_free)), dtype=int)
    for k, (ci_, _, _) in enumerate(s2_obs):
        for row in (k, n_s2 + k):
            S2[row, 3 * ci_ : 3 * ci_ + 3] = 1
            if scale_free:
                S2[row, 3 * nC :] = 1

    t0_guess = np.concatenate([cam_vecs[pid][3:6] for pid in posed])
    d0_guess = [math.log(dims0[s]) for s in scale_free]
    lo2 = np.asarray([-np.inf] * (3 * nC) + [math.log(0.2 * dims0[s]) for s in scale_free], dtype=float)
    hi2 = np.asarray([np.inf] * (3 * nC) + [math.log(5.0 * dims0[s]) for s in scale_free], dtype=float)
    sol2 = least_squares(
        step2_res,
        np.concatenate([t0_guess, d0_guess]),
        bounds=(lo2, hi2),
        max_nfev=300,
        jac_sparsity=S2.tocsr(),
        loss="soft_l1",  # wrong links that still pass the rotation test (a parallel edge) must not dominate
        f_scale=0.05 * float(np.median([np.linalg.norm(b - a) for a, b in sample_edges.values()] or [1.0])),
    )
    ts_fit, dims_fit = unpack_step2(sol2.x)

    for pid in posed:
        cam_vecs[pid][3:6] = ts_fit[pid]

    return cam_vecs, dims_fit


def _side_lookup(spec: ModelSpec) -> dict[str, tuple[str, str]]:
    """Feature ids of the straight-side marks of every cylinder and cone instance."""
    round_pns = {pn for (pn, _) in model.model_round_limbs(spec, spec.initial_dims())}
    return {
        model.feature_id(ins, pn, sf): (ins, pn) for ins in spec.instances for pn in sorted(round_pns) for sf in model.SIDE_FEATURES
    }


def _structural_points(spec: ModelSpec, point_map: Mapping[str, tuple[str, str, str]]) -> dict[str, tuple[str, str, str]]:
    """Matched model points other than the end-face centres of cylinders and cones (those belong to the round solid)."""
    round_pns = {pn for (pn, _) in model.model_round_limbs(spec, spec.initial_dims())}
    return {f: v for f, v in point_map.items() if not (v[1] in round_pns and v[2] in model.ROUND_END_FACES)}


def _without_end_marks(
    spec: ModelSpec, mark_files: Sequence[MarkFile], qualify_ids: bool
) -> list[MarkFile]:
    """Copies of the mark files without the marks that depend on a cylinder's or cone's length: the rim
    points and the end-face centres. What is left (silhouette edges) does not move with the length."""
    round_pns = {pn for (pn, _) in model.model_round_limbs(spec, spec.initial_dims())}
    drop = set(_rim_lookup(spec))
    drop |= {model.feature_id(ins, pn, ft) for ins in spec.instances for pn in round_pns for ft in model.ROUND_END_FACES}
    out = []
    for mf in mark_files:
        keep = {
            k: v for k, v in mf.points.items()
            if (marks.scoped_feature_id(mf.feature_set, k) if qualify_ids else k) not in drop
        }
        out.append(dataclasses.replace(mf, points=keep) if len(keep) != len(mf.points) else mf)
    return out


def _rim_lookup(spec: ModelSpec) -> dict[str, tuple[str, str, int]]:
    """Feature ids of the rim points of every cylinder and cone instance: id -> (instance, primitive, end)."""
    round_pns = {pn for (pn, _) in model.model_round_limbs(spec, spec.initial_dims())}
    return {
        model.feature_id(ins, pn, rf): (ins, pn, 1 if rf.endswith("+y") else -1)
        for ins in spec.instances for pn in sorted(round_pns) for rf in model.RIM_FEATURES
    }


def _limb_lookup(spec: ModelSpec) -> dict[str, tuple[str, str]]:
    d0 = spec.initial_dims()
    round_pns = {pn for (pn, _) in model.model_round_limbs(spec, d0)}
    return {
        model.feature_id(ins, pn, model.LIMB_FEATURE): (ins, pn)
        for ins in spec.instances
        for pn in sorted({k[0] for k in model.model_limbs(spec, d0)} | round_pns)
    }


def solve_model_bundle(
    spec: ModelSpec,
    mark_files: Sequence[MarkFile],
    *,
    reference: ReferenceObject | None = None,
    initial_cameras: Mapping[str, CameraPoseEstimate | CameraResult] | None = None,
    initial_dims: Mapping[str, float] | None = None,
    initial_poses: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    fix_instance_poses: bool = False,
    fix_first_dim_for_scale: bool | None = None,
    skip_photos: Iterable[str] = (),
    options: BundleOptions | None = None,
    focal_guesses: Mapping[str, float] | None = None,
) -> ModelBundleResult:
    """Jointly solve model dimensions, instance placements, and cameras over points and edges."""
    opts = options or BundleOptions()
    res = _solve_model_bundle_once(
        spec, mark_files, reference=reference, initial_cameras=initial_cameras, initial_dims=initial_dims,
        initial_poses=initial_poses, fix_instance_poses=fix_instance_poses,
        fix_first_dim_for_scale=fix_first_dim_for_scale, skip_photos=skip_photos, options=opts,
        focal_guesses=focal_guesses,
    )
    # Outline-only models: a multi-start run against cameras that are still a little off can leave one
    # instance in a wrong minimum while the others agree. Re-seed the instances that fit far worse than
    # the rest from the now refined cameras and solve again (a few rounds); keep the better result.
    skip = set(skip_photos)
    limb_lookup = _limb_lookup(spec)
    if opts.reseed_rounds <= 0 or fix_instance_poses or len(spec.instances) < 2 or not limb_lookup:
        return res
    sizes, pts_obs, edge_obs, _ = _group_mark_files(mark_files, skip, qualify_ids=opts.qualify_ids)
    limb_obs = _collect_limb_obs(mark_files, skip, limb_lookup, qualify_ids=opts.qualify_ids, side_lookup=_side_lookup(spec), rim_lookup=_rim_lookup(spec))
    if not limb_obs or reference is not None or _match_model_edges(spec, edge_obs) or _structural_points(spec, _match_model_points(spec, pts_obs)):
        return res
    reseeded: list[str] = []
    for rnd in range(opts.reseed_rounds):
        rms_i = instance_outline_rms(spec, res.dims, res.poses, res.cameras, limb_obs, limb_lookup)
        if len(rms_i) < 2:
            break
        med = float(np.median(list(rms_i.values())))
        bad = sorted(k for k, v in rms_i.items() if v > max(opts.fit_warn_px2000, 3.0 * med))
        if not bad:
            break
        cv_ = {pid: _cam_vec_from_estimate(c) for pid, c in res.cameras.items()}
        got = seed_round_instance_poses(
            spec, res.dims, limb_obs, limb_lookup, cv_, sizes, bad, seed=rnd + 1,
            point_obs=pts_obs, point_map=_match_model_points(spec, pts_obs),
        )
        if not got:
            break
        try:
            again = _solve_model_bundle_once(
                spec, mark_files, initial_cameras=res.cameras, initial_poses={**res.poses, **got},
                initial_dims={**spec.initial_dims(), **{k: v for k, v in res.dims.items()}},
                skip_photos=skip, options=dataclasses.replace(opts, staged_lengths=False, reseed_rounds=0),
                focal_guesses=focal_guesses,
            )
        except (BundleError, ValueError, IndexError, np.linalg.LinAlgError):
            break
        old, new = res.limb_rms_px2000 or math.inf, again.limb_rms_px2000 or math.inf
        if new >= old:  # no better: keep the first answer (and its warnings)
            break
        again.notes = list(res.notes) + [
            f"Re-seeded {', '.join(bad)} from the refined cameras (round {rnd + 1}): they fitted far worse than "
            f"the other instances (outline rms {old:.1f} px before, {new:.1f} px after)."
        ]
        res = again
        reseeded += bad
    return res


def _solve_model_bundle_once(
    spec: ModelSpec,
    mark_files: Sequence[MarkFile],
    *,
    reference: ReferenceObject | None = None,
    initial_cameras: Mapping[str, CameraPoseEstimate | CameraResult] | None = None,
    initial_dims: Mapping[str, float] | None = None,
    initial_poses: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    fix_instance_poses: bool = False,
    fix_first_dim_for_scale: bool | None = None,
    skip_photos: Iterable[str] = (),
    options: BundleOptions | None = None,
    focal_guesses: Mapping[str, float] | None = None,
) -> ModelBundleResult:
    """Jointly solve model dimensions, instance placements, and cameras over points and edges."""
    opts = options or BundleOptions()
    ndist = _n_dist(opts)
    npc = CAM_NP + ndist
    skip = set(skip_photos)
    sizes, pts_obs, edge_obs, by_photo = _group_mark_files(
        mark_files, skip, qualify_ids=opts.qualify_ids
    )
    active_ref = reference.active_features() if reference is not None else {}

    point_map = _match_model_points(spec, pts_obs)
    edge_map = _match_model_edges(spec, edge_obs)
    _d0 = spec.initial_dims()
    round_pns = {pn for (pn, _) in model.model_round_limbs(spec, _d0)}
    limb_lookup = {
        model.feature_id(ins, pn, model.LIMB_FEATURE): (ins, pn)
        for ins in spec.instances
        for pn in sorted({k[0] for k in model.model_limbs(spec, _d0)} | round_pns)
    }
    limb_obs = _collect_limb_obs(mark_files, skip, limb_lookup, qualify_ids=opts.qualify_ids, side_lookup=_side_lookup(spec), rim_lookup=_rim_lookup(spec))
    solve_notes: list[str] = []

    if opts.staged_lengths and limb_obs and not edge_map and not _structural_points(spec, point_map) and not active_ref and spec.free_symbols():
        # Outline-only models start badly with the lengths free: fit the poses (and cameras) with every
        # free length fixed at its guess first, then free the lengths from that solution.
        start_dims = dict(initial_dims or spec.initial_dims())
        fixed_spec = dataclasses.replace(
            spec, dims={k: (start_dims[k] if v is None else v) for k, v in spec.dims.items()}
        )
        try:
            first = _solve_model_bundle_once(
                fixed_spec, _without_end_marks(spec, mark_files, opts.qualify_ids), reference=reference, initial_cameras=initial_cameras,
                initial_poses=initial_poses, fix_instance_poses=fix_instance_poses, skip_photos=skip,
                options=dataclasses.replace(opts, staged_lengths=False, reseed_rounds=0), focal_guesses=focal_guesses,
            )
        except (BundleError, ValueError, IndexError, np.linalg.LinAlgError):
            first = None  # the plain solve below still runs
        if first is not None:
            initial_cameras, initial_poses = first.cameras, first.poses
            # the silhouette edges fix each axis but not where the solid sits along it or how long it is:
            # take both from the marked end-face centres where they were seen
            refined, heights = refine_round_ends(
                spec, {**start_dims, **first.dims}, first.poses, first.cameras, pts_obs, point_map,
                limb_obs=limb_obs, limb_lookup=limb_lookup,
            )
            if refined is not first.poses:
                initial_poses = refined
            for pn_, hv in heights.items():
                hp = spec.primitives[pn_].params.get("height")
                if isinstance(hp, str) and spec.dims.get(model._symbol_name(hp)) is None:
                    start_dims[model._symbol_name(hp)] = hv
                    solve_notes.append(
                        f"Length of {pn_!r} started at {hv:.1f} from the marked end-face centres (median over the instances that showed both ends)."
                    )
            initial_dims = {**start_dims, **{k: v for k, v in first.dims.items() if k in spec.angles}}
            solve_notes.extend(n for n in first.notes if "seeded from their outlines" in n)
            solve_notes.append(
                "Started in two stages: poses and cameras first from the silhouette edges alone, with every free "
                f"length held at its guess (silhouette rms {first.limb_rms_px2000 if first.limb_rms_px2000 is not None else float('nan'):.2f} px), "
                "then the lengths freed and the end-face centres and rim points brought in."
            )

    dims_start = dict(initial_dims or spec.initial_dims())
    for _a, _v in spec.angle_defaults().items():
        dims_start.setdefault(_a, _v)
    poses_start: dict[str, tuple[np.ndarray, np.ndarray]] = {
        ins: (
            (np.asarray(initial_poses[ins][0], dtype=float), np.asarray(initial_poses[ins][1], dtype=float))
            if (initial_poses and ins in initial_poses)
            else (np.eye(3), np.zeros(3, dtype=float))
        )
        for ins in spec.instances
    }

    cam_vecs: dict[str, np.ndarray] = {}
    f_starts: dict[str, float] = {}
    ref_posed: set[str] = set()

    if initial_cameras is not None:
        cam_vecs, f_starts, ref_posed = _seed_reference_cameras(
            None, by_photo, pts_obs, sizes, initial_cameras, opts
        )
    elif reference is not None and active_ref:
        # Use point bundle to initialize both reference and non-reference cameras + points
        try:
            pb = solve_point_bundle(
                mark_files, reference=reference, skip_photos=skip, options=opts
            )
            for pid, cr in pb.cameras.items():
                cam_vecs[pid] = cr.as_vec()
                f_starts[pid] = cr.f_start_px
                if cr.from_reference:
                    ref_posed.add(pid)
            if initial_poses is None and pb.points:
                p3 = {fid: pe.xyz for fid, pe in pb.points.items() if fid in point_map}
                if len(p3) >= 3:
                    mf_init = model.fit_model_to_points(spec, p3, n_starts=8)
                    if initial_dims is None:
                        dims_start = mf_init.dims
                    poses_start = mf_init.poses
        except BundleError:
            cam_vecs, f_starts, ref_posed = _seed_reference_cameras(
                reference, by_photo, pts_obs, sizes, None, opts
            )

    if not cam_vecs:
        cam_vecs, dims_est = facade_initial_estimate(
            spec, edge_obs, sizes, instance_poses=poses_start, focal_guesses=focal_guesses
        )
        if initial_dims is None:
            dims_start = dims_est
        f_starts = {pid: float(math.exp(c[6])) for pid, c in cam_vecs.items()}

    if not cam_vecs:
        raise BundleError(
            "Could not initialize any cameras for model bundle"
            + (
                ": a model seen only by round-solid outlines (no edges, points or reference) cannot "
                "estimate its cameras; give approximate cameras as initial_cameras"
                if limb_obs and not edge_map and not _structural_points(spec, point_map) and not active_ref else ""
            )
        )

    posed = sorted(cam_vecs)
    c_idx_map = {pid: i for i, pid in enumerate(posed)}
    posed_sizes = [sizes[pid] for pid in posed]
    sc2000 = [2000.0 / max(sz) for sz in posed_sizes]
    ref_mask = [pid in ref_posed for pid in posed]
    f_arr = np.asarray([f_starts[pid] for pid in posed], dtype=float)

    # Instances seen only by round-solid outlines have no edges or points to start from: seed their
    # poses from the outlines in two or more photographs (cameras taken as given).
    seeded_instances: list[str] = []
    if initial_poses is None and limb_obs:
        edge_pt_instances = {v[0] for v in edge_map.values()} | {v[0] for v in _structural_points(spec, point_map).values()}
        cand = [ins for ins in spec.instances if ins not in edge_pt_instances]
        if cand:
            for _a, _v in spec.angle_defaults().items():
                dims_start.setdefault(_a, _v)
            got = seed_round_instance_poses(spec, dims_start, limb_obs, limb_lookup, cam_vecs, sizes, cand, point_obs=pts_obs, point_map=point_map)
            for ins, pose in got.items():
                poses_start[ins] = pose
                seeded_instances.append(ins)
            if seeded_instances:
                solve_notes.append(
                    "Start poses of " + ", ".join(seeded_instances) + " were seeded from their outlines in two or "
                    "more photographs (multi-start over rotations; cameras taken as given)."
                )

    # Determine which model dimensions are free (fix one if unscaled model-only solve)
    free_all = spec.free_symbols()
    if fix_first_dim_for_scale is None:
        has_metric_anchor = bool(active_ref) or (len(free_all) < len(spec.dims))
        fix_scale_sym = (not has_metric_anchor) and len(free_all) > 0
    else:
        fix_scale_sym = fix_first_dim_for_scale and len(free_all) > 0
    free_syms = free_all[1:] if fix_scale_sym else free_all
    free_angs = spec.free_angles()  # angle symbols (degrees) are fitted linearly, after the log lengths
    nL = len(free_syms)
    len_bounds: tuple[np.ndarray, np.ndarray] | None = None
    nD = nL + len(free_angs)
    scale_scan = initial_cameras is None and not active_ref and not fix_scale_sym and len(free_all) < len(spec.dims)
    ang_prior = [(j, a) for j, a in enumerate(free_angs) if spec.angles[a].prior_sd]

    # If no reference points anchor world frame and instance poses are free, fix instance 0 pose
    has_ref_obs = any(fid in active_ref for pid in posed for fid in pts_obs.get(pid, {}))
    if fix_instance_poses:
        free_insts: list[str] = []
    elif has_ref_obs:
        free_insts = list(spec.instances)
    else:
        free_insts = list(spec.instances[1:])
    inst_idx = {ins: i for i, ins in enumerate(free_insts)}
    nI = len(free_insts)
    nC = len(posed)

    # Gather observations
    ref_pt_terms: list[tuple[int, np.ndarray, np.ndarray]] = []
    mod_pt_terms: list[tuple[int, str, str, str, np.ndarray]] = []
    mod_edge_terms: list[tuple[int, str, str, str, tuple[np.ndarray, np.ndarray]]] = []
    poly_obs = (
        _collect_edge_polys(mark_files, skip, qualify_ids=opts.qualify_ids)
        if (ndist and opts.distortion_straightness) else {}
    )
    mod_poly: dict[int, np.ndarray] = {}  # edge-term index -> all clicked points (3 or more)
    mod_limb_terms: list[tuple[int, str, str, Any]] = []  # Any: an (n, 2) array or a RoundMarks
    limb_warnings: list[str] = []

    for pid in posed:
        ci = c_idx_map[pid]
        for fid, xy in sorted(pts_obs.get(pid, {}).items()):
            if fid in active_ref:
                ref_pt_terms.append((ci, active_ref[fid].xyz, np.asarray(xy, dtype=float)))
            elif fid in point_map:
                ins, pn, ft = point_map[fid]
                mod_pt_terms.append((ci, ins, pn, ft, np.asarray(xy, dtype=float)))
        for eid, seg in sorted(edge_obs.get(pid, {}).items()):
            if eid in edge_map:
                ins, pn, ek = edge_map[eid]
                if eid in poly_obs.get(pid, {}):
                    mod_poly[len(mod_edge_terms)] = poly_obs[pid][eid]
                mod_edge_terms.append((ci, ins, pn, ek, seg))
        for lid, lpts in sorted(limb_obs.get(pid, {}).items()):
            if _mark_usable(lpts):
                ins, pn = limb_lookup[lid]
                mod_limb_terms.append((ci, ins, pn, lpts))
            else:
                limb_warnings.append(
                    f"Outline/horizon {lid!r} in photograph {pid!r} has {len(_mark_points(lpts))} point(s); "
                    "a horizon or outline needs at least 3 (5 or more advised), a straight side at least 2, "
                    "so it was ignored."
                )

    if not (mod_pt_terms or mod_edge_terms or mod_limb_terms):
        raise BundleError("No model point, edge or horizon observations matched spec")
    n_limb_rows = sum(_mark_rows(t[3]) for t in mod_limb_terms)
    n_marks = np.zeros(len(posed), dtype=int)  # marks per camera: points, edges and horizon clicks
    for t in ref_pt_terms:
        n_marks[t[0]] += 1
    for t in mod_pt_terms + mod_edge_terms:
        n_marks[t[0]] += 1
    for t in mod_limb_terms:
        n_marks[t[0]] += len(_mark_points(t[3]))
    k_rep = _k_groups(posed, by_photo, opts)
    k_own = (k_rep == np.arange(len(posed))).astype(float)  # one prior per shared k, on its first camera

    C0 = np.asarray([cam_vecs[pid][:CAM_NP] for pid in posed], dtype=float)
    C0 = np.hstack([C0, np.zeros((len(posed), ndist))])  # k terms start at zero ...
    for i, pid in enumerate(posed):  # ... unless a warm start brings them
        est = (initial_cameras or {}).get(pid)
        if ndist and est is not None:
            C0[i, 9] = float(getattr(est, "k1", 0.0))
            if ndist > 1:
                C0[i, 10] = float(getattr(est, "k2", 0.0))
    C_init = C0.copy()
    for _a, _v in spec.angle_defaults().items():  # an initial estimate may have replaced the table
        dims_start.setdefault(_a, _v)
    D0 = np.asarray([math.log(dims_start[s]) for s in free_syms] + [dims_start[a] for a in free_angs], dtype=float)
    I0 = np.asarray(
        [
            np.concatenate(
                [cv2.Rodrigues(poses_start[ins][0])[0].ravel(), poses_start[ins][1]]
            )
            for ins in free_insts
        ],
        dtype=float,
    ) if nI else np.zeros((0, 6), dtype=float)

    stage_rms: dict[str, tuple[float, float]] = {}
    final_sol = None
    final_dims = dict(dims_start)
    final_poses = dict(poses_start)

    stages = [
        ("A_model_only", np.zeros(nC, dtype=bool)),
        ("B_all_cams_model", np.ones(nC, dtype=bool)),
    ]

    for label, free_cam_mask in stages:
        free_cams = np.where(free_cam_mask)[0]
        fc_map = {int(c): i for i, c in enumerate(free_cams)}
        nfc = len(free_cams)
        cp = npc if label.startswith("B") else CAM_NP  # distortion is free only with all cameras
        kd = cp - CAM_NP

        def unpack(
            vec: np.ndarray,
        ) -> tuple[dict[str, float], dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
            d = dict(dims_start)
            for i, sym in enumerate(free_syms):
                d[sym] = float(math.exp(float(vec[i])))
            for j, a in enumerate(free_angs):
                d[a] = float(vec[nL + j])
            poses = dict(poses_start)
            off_i = nD
            for ins, ii in inst_idx.items():
                pvec = vec[off_i + 6 * ii : off_i + 6 * ii + 6]
                poses[ins] = (cv2.Rodrigues(pvec[:3])[0], pvec[3:6].copy())
            C = C0.copy()
            if nfc:
                C[free_cams, :cp] = vec[nD + 6 * nI :].reshape(nfc, cp)
            if kd:
                C[:, CAM_NP:cp] = C[k_rep, CAM_NP:cp]
            return d, poses, C

        def resid(vec: np.ndarray) -> np.ndarray:
            d, poses, C = unpack(vec)
            pts_local = model.model_points(spec, d) if mod_pt_terms else {}
            ed_local = model.model_edges(spec, d) if mod_edge_terms else {}

            # Precompute per-camera R, C_centre, f, cx, cy once per residual evaluation
            R_cams = [cv2.Rodrigues(C[ci, :3])[0] for ci in range(nC)]
            C_ctrs = [-R_cams[ci].T @ C[ci, 3:6] for ci in range(nC)]
            t_cams = [C[ci, 3:6] for ci in range(nC)]
            f_cams = [math.exp(float(C[ci, 6])) for ci in range(nC)]
            cx_cams = [posed_sizes[ci][0] / 2.0 + float(C[ci, 7]) for ci in range(nC)]
            cy_cams = [posed_sizes[ci][1] / 2.0 + float(C[ci, 8]) for ci in range(nC)]

            def fwd(ci: int, u: float, v: float) -> tuple[float, float]:
                if not kd:
                    return u, v
                w_, h_ = posed_sizes[ci]
                q = distort_px(np.array([[u, v]]), C[ci], w_, h_)[0]
                return float(q[0]), float(q[1])

            def und_seg(ci: int, seg: Any) -> Any:
                if not kd:
                    return seg
                w_, h_ = posed_sizes[ci]
                a = undistort_px(np.asarray(seg, dtype=float).reshape(2, 2), C[ci], w_, h_)
                return (a[0], a[1])

            def und_pts(ci: int, pts: Any) -> Any:
                if not kd:
                    return pts
                w_, h_ = posed_sizes[ci]
                return _undistort_mark(pts, C[ci], w_, h_)

            out: list[float] = []
            # Reference point residuals
            for ci, X_ref, xy_obs in ref_pt_terms:
                Xc = R_cams[ci] @ X_ref + t_cams[ci]
                if Xc[2] <= 1.0:
                    out.extend([1e3 * sc2000[ci], 1e3 * sc2000[ci]])
                else:
                    u = f_cams[ci] * Xc[0] / Xc[2] + cx_cams[ci]
                    v = f_cams[ci] * Xc[1] / Xc[2] + cy_cams[ci]
                    u, v = fwd(ci, u, v)
                    out.extend([(u - float(xy_obs[0])) * sc2000[ci], (v - float(xy_obs[1])) * sc2000[ci]])
            # Model point residuals
            for ci, ins, pn, ft, xy_obs in mod_pt_terms:
                R_i, t_i = poses[ins]
                X_w = R_i @ pts_local[(pn, ft)] + t_i
                Xc = R_cams[ci] @ X_w + t_cams[ci]
                if Xc[2] <= 1.0:
                    out.extend([1e3 * sc2000[ci], 1e3 * sc2000[ci]])
                else:
                    u = f_cams[ci] * Xc[0] / Xc[2] + cx_cams[ci]
                    v = f_cams[ci] * Xc[1] / Xc[2] + cy_cams[ci]
                    u, v = fwd(ci, u, v)
                    out.extend([(u - float(xy_obs[0])) * sc2000[ci], (v - float(xy_obs[1])) * sc2000[ci]])
            # Facade edge residuals
            for ti, (ci, ins, pn, ek, seg) in enumerate(mod_edge_terms):
                R_i, t_i = poses[ins]
                p0_m, p1_m = ed_local[(pn, ek)]
                p0_w = R_i @ p0_m + t_i
                p1_w = R_i @ p1_m + t_i
                if kd and ti in mod_poly:  # end points of the undistorted polyline's own line
                    e2, _ = polyline_fit(und_pts(ci, mod_poly[ti]))
                    seg_use: Any = (e2[0], e2[1])
                else:
                    seg_use = und_seg(ci, seg)
                r1, r2 = facade_edge_residuals_rt(
                    p0_w,
                    p1_w - p0_w,
                    R_cams[ci],
                    C_ctrs[ci],
                    f_cams[ci],
                    cx_cams[ci],
                    cy_cams[ci],
                    seg_use,
                    length_ref_px=opts.edge_length_ref_px,
                )
                out.extend([r1 * sc2000[ci], r2 * sc2000[ci]])
            # Dome horizon (limb) residuals: one pixel residual per clicked point
            if mod_limb_terms:
                limbs_local = model.model_limbs(spec, d)
                round_local = model.model_round_limbs(spec, d)
                for ci, ins, pn, lpts in mod_limb_terms:
                    R_i, t_i = poses[ins]
                    if pn in round_pns:
                        lm = round_local[(pn, model.LIMB_FEATURE)]
                        lw = dict(lm, centre=R_i @ lm["centre"] + t_i, up=R_i @ lm["up"])
                        out.extend(
                            (
                                round_marks_residuals(
                                    R_cams[ci], t_cams[ci], f_cams[ci], cx_cams[ci], cy_cams[ci], lw,
                                    und_pts(ci, lpts),
                                )
                                * sc2000[ci]
                            ).tolist()
                        )
                        continue
                    c_loc, rad, _ = limbs_local[(pn, model.LIMB_FEATURE)]
                    c_w = R_i @ c_loc + t_i
                    for xy in und_pts(ci, lpts):
                        out.append(
                            dome_limb_residual(
                                R_cams[ci], t_cams[ci], f_cams[ci], cx_cams[ci], cy_cams[ci],
                                c_w, rad, xy,
                            )
                            * sc2000[ci]
                        )

            if kd:  # straightness: clicks along one edge must be collinear once undistorted (plumb-line term)
                for ti in sorted(mod_poly):
                    ci = mod_edge_terms[ti][0]
                    _, perp = polyline_fit(und_pts(ci, mod_poly[ti]))
                    out.extend((perp * sc2000[ci]).tolist())

            pri = _camera_priors(C, C_init, f_arr, posed_sizes, ref_mask, False, opts)
            if kd:
                pri.extend((C[:, CAM_NP:cp] / opts.distortion_prior * opts.prior_weight * k_own[:, None]).ravel().tolist())
            for _j, _a in ang_prior:
                pri.append((d[_a] - spec.angles[_a].guess) / spec.angles[_a].prior_sd * opts.prior_weight)
            return np.asarray(out + pri, dtype=float)

        nx = nD + 6 * nI + cp * nfc
        if nx <= 1:  # nothing to fit, or one parameter (scipy's 2-D trust region needs two): next stage
            continue
        n_poly_rows = sum(len(v) for v in mod_poly.values()) if kd else 0
        n_obs_rows = 2 * (len(ref_pt_terms) + len(mod_pt_terms) + len(mod_edge_terms)) + n_limb_rows + n_poly_rows
        nr = n_obs_rows + (3 + kd) * nC + len(ang_prior)
        S = lil_matrix((nr, nx), dtype=int)

        row = 0
        for ci, _, _ in ref_pt_terms:
            if ci in fc_map:
                col = nD + 6 * nI + cp * fc_map[ci]
                S[row : row + 2, col : col + cp] = 1
                _add_k_cols(S, slice(row, row + 2), ci, k_rep, fc_map, nD + 6 * nI, cp)
            row += 2
        for ci, ins, _, _, _ in mod_pt_terms:
            if nD:
                S[row : row + 2, :nD] = 1
            if ins in inst_idx:
                icol = nD + 6 * inst_idx[ins]
                S[row : row + 2, icol : icol + 6] = 1
            if ci in fc_map:
                col = nD + 6 * nI + cp * fc_map[ci]
                S[row : row + 2, col : col + cp] = 1
                _add_k_cols(S, slice(row, row + 2), ci, k_rep, fc_map, nD + 6 * nI, cp)
            row += 2
        for ci, ins, _, _, _ in mod_edge_terms:
            if nD:
                S[row : row + 2, :nD] = 1
            if ins in inst_idx:
                icol = nD + 6 * inst_idx[ins]
                S[row : row + 2, icol : icol + 6] = 1
            if ci in fc_map:
                col = nD + 6 * nI + cp * fc_map[ci]
                S[row : row + 2, col : col + cp] = 1
                _add_k_cols(S, slice(row, row + 2), ci, k_rep, fc_map, nD + 6 * nI, cp)
            row += 2
        for ci, ins, _, lpts in mod_limb_terms:
            n_l = _mark_rows(lpts)
            if nD:
                S[row : row + n_l, :nD] = 1
            if ins in inst_idx:
                icol = nD + 6 * inst_idx[ins]
                S[row : row + n_l, icol : icol + 6] = 1
            if ci in fc_map:
                col = nD + 6 * nI + cp * fc_map[ci]
                S[row : row + n_l, col : col + cp] = 1
                _add_k_cols(S, slice(row, row + n_l), ci, k_rep, fc_map, nD + 6 * nI, cp)
            row += n_l
        if kd:
            for ti in sorted(mod_poly):
                ci, n_p = mod_edge_terms[ti][0], len(mod_poly[ti])
                if ci in fc_map:
                    col = nD + 6 * nI + cp * fc_map[ci]
                    S[row : row + n_p, col : col + cp] = 1
                    _add_k_cols(S, slice(row, row + n_p), ci, k_rep, fc_map, nD + 6 * nI, cp)
                row += n_p
        for ci in range(nC):
            if ci in fc_map:
                col = nD + 6 * nI + cp * fc_map[ci]
                S[row : row + 3, col : col + cp] = 1
            row += 3
        for ci in range(nC):  # k priors, camera by camera (k1[, k2])
            if kd and ci in fc_map:
                col = nD + 6 * nI + cp * fc_map[ci]
                S[row : row + kd, col : col + cp] = 1
            row += kd
        for j, _a in ang_prior:
            S[row, nL + j] = 1
            row += 1
        for j, _a in ang_prior:
            S[row, nL + j] = 1
            row += 1

        if scale_scan and label.startswith("A") and not nfc and nL:
            # No reference sets the scale and a fixed size anchors it: the initial estimate's scale comes
            # from guesses. Rescale the free lengths, instance positions and camera translations together
            # (image unchanged for edges) and keep the factor that fits the anchored size best.
            C_base, D_base, I_base = C0.copy(), D0.copy(), I0.copy()
            best_s, best_cost = 1.0, math.inf
            for s_try in np.exp(np.linspace(math.log(1 / 8.0), math.log(8.0), 33)):
                C0 = C_base.copy()
                C0[:, 3:6] *= s_try
                D_t = D_base.copy()
                D_t[:nL] += math.log(s_try)
                I_t = I_base.copy()
                if nI:
                    I_t[:, 3:6] *= s_try
                r_t = resid(np.concatenate([D_t, I_t.ravel() if nI else np.zeros(0)]))[:n_obs_rows]
                f2 = opts.f_scale**2
                cost = float(np.sum(2.0 * f2 * (np.sqrt(1.0 + r_t**2 / f2) - 1.0)))
                if cost < best_cost:
                    best_s, best_cost = float(s_try), cost
            C0 = C_base.copy()
            C0[:, 3:6] *= best_s
            D0 = D_base.copy()
            D0[:nL] += math.log(best_s)
            I0 = I_base.copy()
            if nI:
                I0[:, 3:6] *= best_s
        if len_bounds is None:  # a free length stays within a factor of its start (after any scale scan)
            lf = math.log(max(opts.length_bound_factor, 1.0 + 1e-9))
            len_bounds = (D0[:nL] - lf, D0[:nL] + lf)
        x0 = np.concatenate(
            [D0, I0.ravel() if nI else np.zeros(0), C0[free_cams, :cp].ravel() if nfc else np.zeros(0)]
        )
        lo_c, hi_c = _camera_bounds([posed_sizes[c] for c in free_cams], opts, kd)
        lo = np.asarray(
            list(len_bounds[0]) + [spec.angles[a].lo for a in free_angs] + [-np.inf] * (6 * nI) + lo_c, dtype=float
        )
        hi = np.asarray(
            list(len_bounds[1]) + [spec.angles[a].hi for a in free_angs] + [np.inf] * (6 * nI) + hi_c, dtype=float
        )

        r0 = resid(x0)
        sol = least_squares(
            resid,
            x0,
            jac_sparsity=S.tocsr(),
            bounds=(lo, hi),
            loss=opts.loss,
            f_scale=opts.f_scale,
            max_nfev=opts.max_nfev,
            x_scale="jac",
            method="trf",
        )
        final_dims, final_poses, C0 = unpack(sol.x)
        D0 = np.asarray([math.log(final_dims[s]) for s in free_syms] + [final_dims[a] for a in free_angs], dtype=float)
        if nI:
            I0 = np.asarray(
                [
                    np.concatenate(
                        [cv2.Rodrigues(final_poses[ins][0])[0].ravel(), final_poses[ins][1]]
                    )
                    for ins in free_insts
                ],
                dtype=float,
            )
        r1 = resid(sol.x)
        rms0 = float(math.sqrt(float(np.mean(r0[:n_obs_rows] ** 2))))
        rms1 = float(math.sqrt(float(np.mean(r1[:n_obs_rows] ** 2))))
        stage_rms[label] = (rms0, rms1)
        final_sol = sol

    # Compute statistical sd and identifiability for free dimensions
    sd_out: dict[str, float] = {}
    warnings: list[str] = []
    if final_sol is not None and final_sol.jac is not None and nD > 0:
        J = (
            final_sol.jac.toarray()
            if hasattr(final_sol.jac, "toarray")
            else np.asarray(final_sol.jac, dtype=float)
        )
        dof = max(len(final_sol.fun) - len(final_sol.x), 1)
        s2 = 2.0 * float(final_sol.cost) / dof
        for i, sym in enumerate(free_syms + free_angs):
            col = J[:, i]
            col_norm = float(np.linalg.norm(col))
            if J.shape[1] > 1:
                other = np.delete(J, i, axis=1)
                coeff, _, _, _ = np.linalg.lstsq(other, col, rcond=None)
                perp_norm = float(np.linalg.norm(col - other @ coeff))
            else:
                perp_norm = col_norm
            kind = "Angle" if sym in spec.angles else "Dimension"
            if col_norm < 1e-8 or perp_norm <= 1e-6 * max(col_norm, 1.0):
                sd_out[sym] = math.inf
                warnings.append(f"{kind} {sym!r} is NOT determined by the bundle.")
            elif sym in spec.angles:  # linear parameter: sd in degrees
                sd_out[sym] = float(math.sqrt(s2) / perp_norm)
                if sd_out[sym] > ANGLE_WEAK_SD_DEG:
                    warnings.append(
                        f"Angle {sym!r} is weakly determined (sd {sd_out[sym]:.1f} deg); "
                        "do not read it as a measurement."
                    )
            else:
                sd_out[sym] = float(final_dims[sym] * math.sqrt(s2) / perp_norm)

    if len_bounds is not None:
        for i, sym in enumerate(free_syms):
            xl = math.log(max(final_dims[sym], 1e-300))
            if xl <= len_bounds[0][i] + 0.02 or xl >= len_bounds[1][i] - 0.02:
                warnings.append(
                    f"Dimension {sym!r} ended at its bound ({math.exp(len_bounds[0][i]):.4g} to "
                    f"{math.exp(len_bounds[1][i]):.4g}, a factor of {opts.length_bound_factor:g} around its start): "
                    "the solve stalled or the size is not determined; do not read the value."
                )
    roll_ins = sorted({limb_lookup[lid][0] for per in limb_obs.values() for lid in per if limb_lookup[lid][1] in round_pns})
    if roll_ins:
        solve_notes.append(
            "Rotation about the axis of a round solid does not change its outline, so it is not observable "
            "(and not needed): " + ", ".join(roll_ins) + "."
        )

    # Held-out known sizes (role "check"): solved from the photographs, never used in the fit
    known_checks: list[dict[str, Any]] = []
    for ksym, ks in spec.known.items():
        if ks.role != "check" or ksym not in final_dims:
            continue
        sd_k = sd_out.get(ksym, math.nan)
        diff = float(final_dims[ksym]) - ks.value
        determined = math.isfinite(sd_k)
        # a check can only pass if the measurement is informative: its sd no larger than the tolerance
        # (or 5 percent of the stated size when the tolerance is zero); otherwise "within 2 sd" is vacuous
        informative = determined and sd_k <= max(ks.tol, 0.05 * ks.value)
        known_checks.append({
            "symbol": ksym, "expected": ks.value, "tol": ks.tol, "source": ks.source,
            "measured": float(final_dims[ksym]), "sd": sd_k, "diff": diff,
            "z": diff / sd_k if determined and sd_k > 0 else None,
            "informative": bool(informative),
            "passed": bool(informative and abs(diff) <= ks.tol + 2.0 * sd_k),
        })
        if not determined:
            warnings.append(f"Check {ksym!r} cannot be evaluated: the size is NOT determined by the bundle.")
        elif not informative:
            warnings.append(
                f"Check {ksym!r} is not informative: its sd {sd_k:.3g} is larger than the tolerance "
                f"{max(ks.tol, 0.05 * ks.value):.3g}, so it cannot confirm the stated {ks.value:g} ({ks.source})."
            )
        elif abs(diff) > ks.tol + 2.0 * sd_k:
            warnings.append(
                f"Check {ksym!r} FAILED: measured {final_dims[ksym]:.2f} vs stated {ks.value:g} "
                f"(tolerance {ks.tol:g}, sd {sd_k:.2f}, source {ks.source})."
            )

    # Per-category final RMS diagnostics
    pts_final = model.model_points(spec, final_dims) if mod_pt_terms else {}
    ed_final = model.model_edges(spec, final_dims) if mod_edge_terms else {}
    pt_err2: list[float] = []
    ed_err2: list[float] = []
    per_cam_err2: dict[int, list[float]] = {ci: [] for ci in range(nC)}

    for ci, X_ref, xy_obs in ref_pt_terms:
        w, h = posed_sizes[ci]
        q, _ = _project_cam_vec(C0[ci], X_ref.reshape(1, 3), w, h)
        q = distort_px(q, C0[ci], w, h) if ndist else q
        d2 = float(np.sum(((q[0] - xy_obs) * sc2000[ci]) ** 2))
        pt_err2.append(d2)
        per_cam_err2[ci].append(d2)
    for ci, ins, pn, ft, xy_obs in mod_pt_terms:
        w, h = posed_sizes[ci]
        R_i, t_i = final_poses[ins]
        X_w = R_i @ pts_final[(pn, ft)] + t_i
        q, _ = _project_cam_vec(C0[ci], X_w.reshape(1, 3), w, h)
        q = distort_px(q, C0[ci], w, h) if ndist else q
        d2 = float(np.sum(((q[0] - xy_obs) * sc2000[ci]) ** 2))
        pt_err2.append(d2)
        per_cam_err2[ci].append(d2)
    straight_err2: list[float] = []
    for ti, (ci, ins, pn, ek, seg) in enumerate(mod_edge_terms):
        w, h = posed_sizes[ci]
        R_i, t_i = final_poses[ins]
        p0_m, p1_m = ed_final[(pn, ek)]
        p0_w = R_i @ p0_m + t_i
        p1_w = R_i @ p1_m + t_i
        if ndist and ti in mod_poly:
            e2, perp = polyline_fit(undistort_px(mod_poly[ti], C0[ci], w, h))
            seg = (e2[0], e2[1])
            straight_err2.extend(((perp * sc2000[ci]) ** 2).tolist())
        elif ndist:
            ud = undistort_px(np.asarray(seg, dtype=float).reshape(2, 2), C0[ci], w, h)
            seg = (ud[0], ud[1])
        r1, r2 = facade_edge_residuals(
            p0_w, p1_w - p0_w, C0[ci], seg, w, h, length_ref_px=opts.edge_length_ref_px
        )
        d2 = float((r1 * sc2000[ci]) ** 2 + (r2 * sc2000[ci]) ** 2)
        ed_err2.append(d2)
        per_cam_err2[ci].append(d2)

    limb_err2: list[float] = []
    n_bad_limb = 0
    if mod_limb_terms:
        limbs_final = model.model_limbs(spec, final_dims)
        round_final = model.model_round_limbs(spec, final_dims)
        for ci, ins, pn, lpts in mod_limb_terms:
            R_i, t_i = final_poses[ins]
            if ndist:
                lpts = _undistort_mark(lpts, C0[ci], *posed_sizes[ci])
            if pn in round_pns:
                lm = round_final[(pn, model.LIMB_FEATURE)]
                lw = dict(lm, centre=R_i @ lm["centre"] + t_i, up=R_i @ lm["up"])
                Rc, tc = cv2.Rodrigues(C0[ci, :3])[0], C0[ci, 3:6]
                rr = round_marks_residuals(
                    Rc, tc, math.exp(float(C0[ci, 6])),
                    posed_sizes[ci][0] / 2.0 + float(C0[ci, 7]),
                    posed_sizes[ci][1] / 2.0 + float(C0[ci, 8]), lw, lpts, with_extent=False,
                ) * sc2000[ci]
                limb_err2.extend((rr * rr).tolist())
                per_cam_err2[ci].extend((rr * rr).tolist())
                continue
            c_loc, rad, up_loc = limbs_final[(pn, model.LIMB_FEATURE)]
            c_w, up_w = R_i @ c_loc + t_i, R_i @ up_loc
            Rc, tc = cv2.Rodrigues(C0[ci, :3])[0], C0[ci, 3:6]
            fc = math.exp(float(C0[ci, 6]))
            cxc = posed_sizes[ci][0] / 2.0 + float(C0[ci, 7])
            cyc = posed_sizes[ci][1] / 2.0 + float(C0[ci, 8])
            for xy in lpts:
                r_px = dome_limb_residual(Rc, tc, fc, cxc, cyc, c_w, rad, xy) * sc2000[ci]
                limb_err2.append(r_px * r_px)
                per_cam_err2[ci].append(r_px * r_px)
                ray = Rc.T @ np.array([(xy[0] - cxc) / fc, (xy[1] - cyc) / fc, 1.0])
                if not model.dome_limb_valid(-Rc.T @ tc, ray, c_w, rad, up_w):
                    n_bad_limb += 1
        if n_bad_limb:
            limb_warnings.append(
                f"{n_bad_limb} horizon point(s) touch the dome below its base plane, so they "
                "probably mark the flat base rim or the ground, not the curved horizon; they "
                "bias the dome fit."
            )
    warnings.extend(limb_warnings)

    k_sds: dict[str, tuple[float, float] | None] = {}
    if ndist and final_sol is not None:
        cov_k = _gn_covariance(final_sol, len(final_sol.fun), len(final_sol.x))
        k_sds, k_warns = _k_report(
            C0, cov_k, nD + 6 * nI, npc, ndist, posed, opts.distortion_prior, n_marks, opts.distortion_min_marks,
            k_rep,
        )
        warnings.extend(k_warns)

    cam_results: dict[str, CameraResult] = {}
    for ci, pid in enumerate(posed):
        w, h = sizes[pid]
        errs = per_cam_err2[ci]
        cam_results[pid] = CameraResult(
            photo_id=pid,
            width=w,
            height=h,
            rvec=C0[ci, :3].copy(),
            t=C0[ci, 3:6].copy(),
            f_px=float(math.exp(float(C0[ci, 6]))),
            f_start_px=float(f_starts[pid]),
            pp_offset=(float(C0[ci, 7]), float(C0[ci, 8])),
            rms_px2000=float(math.sqrt(float(np.mean(errs)))) if errs else 0.0,
            n_obs=len(errs),
            from_reference=(pid in ref_posed),
            k1=float(C0[ci, 9]) if ndist else 0.0,
            k2=float(C0[ci, 10]) if ndist > 1 else 0.0,
            k_sd=k_sds.get(pid),
        )

    for label, err2 in (("outline", limb_err2), ("edge", ed_err2), ("point", pt_err2)):
        if err2:
            rms_x = math.sqrt(float(np.mean(err2)))
            if rms_x > opts.fit_warn_px2000:
                warnings.append(
                    f"The {label} fit is poor (rms {rms_x:.1f} px at the 2000 px scale, above {opts.fit_warn_px2000:g}): "
                    "a mark may be on the wrong feature, an instance may have started in a wrong minimum, or the "
                    "cameras given are too far off. Do not trust the dimensions."
                )
    if limb_err2 and len(roll_ins) > 1:
        rms_i = instance_outline_rms(spec, final_dims, final_poses, cam_results, limb_obs, limb_lookup)
        if len(rms_i) > 1:
            med = float(np.median(list(rms_i.values())))
            bad = sorted(k for k, v in rms_i.items() if v > max(opts.fit_warn_px2000, 3.0 * med))
            if bad:
                warnings.append(
                    "Instance(s) " + ", ".join(f"{k} ({rms_i[k]:.1f} px)" for k in bad)
                    + " still fit far worse than the others: check their marks and identity."
                )
    return ModelBundleResult(
        dims=final_dims,
        sd=sd_out,
        poses=final_poses,
        cameras=cam_results,
        stage_rms_px2000=stage_rms,
        point_rms_px2000=float(math.sqrt(float(np.mean(pt_err2)))) if pt_err2 else None,
        edge_rms_px2000=float(math.sqrt(float(np.mean(ed_err2)))) if ed_err2 else None,
        warnings=warnings,
        limb_rms_px2000=float(math.sqrt(float(np.mean(limb_err2)))) if limb_err2 else None,
        straightness_rms_px2000=float(math.sqrt(float(np.mean(straight_err2)))) if straight_err2 else None,
        checks=known_checks,
        notes=solve_notes,
    )
