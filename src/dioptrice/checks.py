"""Independent checks, leave-one-out diagnostics, and residual/outlier reports.

Every known dimension held out of the bundle solve can be checked against the
solved 3D points (with full cross-covariance standard deviations) and geometric
determinacy indicators (view count and maximum ray intersection angle).

Honest limits:
- Reported standard deviations reflect the Gauss-Newton statistical covariance
  of the solve; narrow ray angles (``min_ray_angle_deg``) can cause actual
  depth errors much larger than statistical ``sd_mm`` and are warned separately.
- Does not inspect raw images or re-detect marks; outlier hunting operates on
  reprojection residuals from the solved cameras and points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from dioptrice import bundle, marks, refobj
from dioptrice.bundle import BundleOptions, ModelBundleResult, PointBundleResult
from dioptrice.marks import MarkFile
from dioptrice.refobj import ReferenceObject


@dataclass(frozen=True)
class CheckSpec:
    """One known pairwise distance held out of the solve as an independent check."""

    name: str
    point_a: str
    point_b: str
    expected_mm: float
    tolerance_mm: float | None = None
    source: str = "stated"
    tier: str = "A"


@dataclass
class CheckResult:
    """Evaluation of a single independent distance check."""

    name: str
    point_a: str
    point_b: str
    measured_mm: float | None
    expected_mm: float
    sd_mm: float | None
    error_mm: float | None
    z_score: float | None
    passed: bool | None
    source: str
    tier: str
    tolerance_mm: float | None = None
    n_views: tuple[int, int] | None = None
    min_ray_angle_deg: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PhotoResidual:
    """Per-photograph summary from a bundle result."""

    photo_id: str
    rms_px2000: float
    n_obs: int
    f_px: float
    f_start_px: float
    pp_offset: tuple[float, float]
    from_reference: bool
    is_outlier: bool
    reasons: list[str] = field(default_factory=list)
    k1: float = 0.0
    k2: float = 0.0


@dataclass(frozen=True)
class ObservationResidual:
    """One individual point click residual in 2000-px image scale."""

    photo_id: str
    feature_id: str
    error_px2000: float
    error_px: float
    dx_px: float
    dy_px: float


@dataclass
class LeaveOneOutResult:
    """Sensitivity of checks when leaving one photograph out at a time."""

    dropped_photo: str
    check_deltas_mm: dict[str, float]
    overall_rms_px2000: float


def checks_from_reference(
    reference: ReferenceObject,
    pairs: Sequence[tuple[str, str, str]] | None = None,
) -> list[CheckSpec]:
    """Build ``CheckSpec`` items from held-out features of a ``ReferenceObject``."""
    held = reference.heldout_features()
    if not held:
        return []
    out: list[CheckSpec] = []
    if pairs is not None:
        for name, a, b in pairs:
            if a in reference.features and b in reference.features:
                fa, fb = reference.features[a], reference.features[b]
                expected = float(np.linalg.norm(fa.xyz - fb.xyz))
                tol = (
                    (fa.tolerance_mm or 0.0) + (fb.tolerance_mm or 0.0)
                    if (fa.tolerance_mm is not None or fb.tolerance_mm is not None)
                    else None
                )
                out.append(
                    CheckSpec(
                        name=name,
                        point_a=a,
                        point_b=b,
                        expected_mm=expected,
                        tolerance_mm=tol,
                        source=fa.source.value,
                    )
                )
        return out

    keys = sorted(held)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            fa, fb = held[a], held[b]
            out.append(
                CheckSpec(
                    name=f"{a} to {b}",
                    point_a=a,
                    point_b=b,
                    expected_mm=float(np.linalg.norm(fa.xyz - fb.xyz)),
                    source=fa.source.value,
                )
            )
    return out


def evaluate_checks(
    bundle_result: PointBundleResult,
    checks: Sequence[CheckSpec],
    *,
    max_sigmas: float = 3.5,
    min_ray_angle_deg: float = 5.0,
) -> list[CheckResult]:
    """Compare solved distances against independent held-out check lengths."""
    results: list[CheckResult] = []
    for spec in checks:
        d_res = bundle_result.distance(spec.point_a, spec.point_b)
        if d_res is None:
            results.append(
                CheckResult(
                    name=spec.name,
                    point_a=spec.point_a,
                    point_b=spec.point_b,
                    measured_mm=None,
                    expected_mm=spec.expected_mm,
                    sd_mm=None,
                    error_mm=None,
                    z_score=None,
                    passed=None,
                    source=spec.source,
                    tier=spec.tier,
                    tolerance_mm=spec.tolerance_mm,
                    warnings=["One or both endpoints were not solved in the bundle."],
                )
            )
            continue

        measured, sd = d_res
        err = measured - spec.expected_mm
        z = (abs(err) / sd) if (sd is not None and sd > 0.0) else None
        pa = bundle_result.points[spec.point_a]
        pb = bundle_result.points[spec.point_b]
        n_views = (pa.n_views, pb.n_views)
        min_ang = min(pa.max_ray_angle_deg, pb.max_ray_angle_deg)

        warns: list[str] = []
        if min_ang < min_ray_angle_deg:
            warns.append(
                f"Narrow ray angle ({min_ang:.1f} deg); statistical sd may understate error."
            )

        passed = True
        if spec.tolerance_mm is not None:
            passed = passed and (abs(err) <= spec.tolerance_mm)
        if z is not None:
            passed = passed and (z <= max_sigmas)

        results.append(
            CheckResult(
                name=spec.name,
                point_a=spec.point_a,
                point_b=spec.point_b,
                measured_mm=measured,
                expected_mm=spec.expected_mm,
                sd_mm=sd,
                error_mm=err,
                z_score=z,
                passed=passed,
                source=spec.source,
                tier=spec.tier,
                tolerance_mm=spec.tolerance_mm,
                n_views=n_views,
                min_ray_angle_deg=min_ang,
                warnings=warns,
            )
        )
    return results


def camera_residual_report(
    result: PointBundleResult | ModelBundleResult,
    *,
    outlier_sigma: float = 2.5,
    min_outlier_px2000: float = 3.0,
    max_f_drift_log: float = 0.5,
) -> list[PhotoResidual]:
    """Summarize per-photograph residuals sorted worst-first and flag outliers."""
    cams = list(result.cameras.values())
    if not cams:
        return []
    med_rms = float(np.median([c.rms_px2000 for c in cams]))
    thresh = max(min_outlier_px2000, outlier_sigma * max(med_rms, 0.5))

    rows: list[PhotoResidual] = []
    for c in sorted(cams, key=lambda cam: (-cam.rms_px2000, cam.photo_id)):
        reasons: list[str] = []
        if c.rms_px2000 > thresh:
            reasons.append(f"rms {c.rms_px2000:.1f} px > {thresh:.1f} px threshold")
        if c.f_start_px > 0.0 and abs(math.log(c.f_px / c.f_start_px)) > max_f_drift_log:
            reasons.append(f"focal shifted {c.f_start_px:.0f} -> {c.f_px:.0f} px")
        rows.append(
            PhotoResidual(
                photo_id=c.photo_id,
                rms_px2000=c.rms_px2000,
                n_obs=c.n_obs,
                f_px=c.f_px,
                f_start_px=c.f_start_px,
                pp_offset=c.pp_offset,
                from_reference=c.from_reference,
                is_outlier=bool(reasons),
                reasons=reasons,
                k1=c.k1,
                k2=c.k2,
            )
        )
    return rows


def observation_outliers(
    bundle_result: PointBundleResult,
    mark_files: Sequence[MarkFile],
    *,
    reference: ReferenceObject | None = None,
    top_k: int = 15,
    threshold_px2000: float | None = None,
    qualify_ids: bool = False,
) -> list[ObservationResidual]:
    """Rank individual point observations by 2000-px-scaled reprojection error."""
    active_ref = reference.active_features() if reference is not None else {}
    obs_list: list[ObservationResidual] = []

    for mf in mark_files:
        cam = bundle_result.cameras.get(mf.photo_id)
        if cam is None:
            continue
        sc2000 = 2000.0 / max(cam.width, cam.height)
        for fid, pm in mf.points.items():
            lookup_id = marks.scoped_feature_id(mf.feature_set, fid) if qualify_ids else fid
            if lookup_id in active_ref:
                X = active_ref[lookup_id].xyz
            elif lookup_id in bundle_result.points:
                X = bundle_result.points[lookup_id].xyz
            else:
                continue
            q, z = refobj.project_pinhole(
                X.reshape(1, 3),
                cam.rvec,
                cam.t,
                cam.f_px,
                cam.width,
                cam.height,
                cam.pp_offset,
            )
            if cam.k1 or cam.k2:  # observed pixels carry the camera's radial terms
                q = bundle.distort_px(
                    q, np.array([0, 0, 0, 0, 0, 0, 0, *cam.pp_offset, cam.k1, cam.k2]), cam.width, cam.height
                )
            if z[0] <= 0.0:
                dx, dy = 1e3, 1e3
            else:
                dx = float(q[0, 0] - pm.x)
                dy = float(q[0, 1] - pm.y)
            err_px = float(math.hypot(dx, dy))
            err_2000 = err_px * sc2000
            if threshold_px2000 is not None and err_2000 < threshold_px2000:
                continue
            obs_list.append(
                ObservationResidual(
                    photo_id=mf.photo_id,
                    feature_id=lookup_id,
                    error_px2000=err_2000,
                    error_px=err_px,
                    dx_px=dx,
                    dy_px=dy,
                )
            )

    obs_list.sort(key=lambda r: (-r.error_px2000, r.photo_id, r.feature_id))
    return obs_list[:top_k] if top_k > 0 else obs_list


def leave_one_out_checks(
    mark_files: Sequence[MarkFile],
    checks: Sequence[CheckSpec],
    *,
    reference: ReferenceObject | None = None,
    photo_ids: Iterable[str] | None = None,
    skip_photos: Iterable[str] = (),
    options: BundleOptions | None = None,
) -> list[LeaveOneOutResult]:
    """Re-solve with each photograph omitted and report check sensitivity (mm)."""
    base = bundle.solve_point_bundle(
        mark_files, reference=reference, skip_photos=skip_photos, options=options
    )
    base_dist = {
        c.name: (res[0] if (res := base.distance(c.point_a, c.point_b)) else None)
        for c in checks
    }

    candidates = (
        sorted(set(photo_ids)) if photo_ids is not None else sorted(base.cameras)
    )
    base_skip = set(skip_photos)
    out: list[LeaveOneOutResult] = []
    for pid in candidates:
        try:
            sub = bundle.solve_point_bundle(
                mark_files,
                reference=reference,
                skip_photos=base_skip | {pid},
                options=options,
            )
        except bundle.BundleError:
            continue
        deltas: dict[str, float] = {}
        for c in checks:
            d0 = base_dist.get(c.name)
            d1_pair = sub.distance(c.point_a, c.point_b)
            if d0 is not None and d1_pair is not None:
                deltas[c.name] = float(d1_pair[0] - d0)
        out.append(
            LeaveOneOutResult(
                dropped_photo=pid,
                check_deltas_mm=deltas,
                overall_rms_px2000=sub.overall_rms_px2000,
            )
        )
    return out


def format_report(
    bundle_result: PointBundleResult,
    check_results: Sequence[CheckResult],
    photo_residuals: Sequence[PhotoResidual],
    worst_observations: Sequence[ObservationResidual] = (),
) -> str:
    """Format independent checks, camera residuals, and warnings as Markdown."""
    lines: list[str] = [
        f"Bundle RMS: {bundle_result.overall_rms_px2000:.2f} px (2000 px scale), "
        f"{len(bundle_result.cameras)} cameras, {len(bundle_result.points)} points.",
        "",
        "## Independent checks",
    ]
    if not check_results:
        lines.append("No independent checks supplied.")
    else:
        for cr in check_results:
            if cr.measured_mm is None:
                lines.append(f"- **{cr.name}**: not solved (expected {cr.expected_mm:.1f} mm)")
                continue
            sd_str = f" +- {cr.sd_mm:.1f}" if cr.sd_mm is not None else ""
            z_str = f", {cr.z_score:.1f} sigma" if cr.z_score is not None else ""
            status = "PASS" if cr.passed else "CHECK"
            lines.append(
                f"- **{cr.name}** [{status}, {cr.source}/{cr.tier}]: "
                f"{cr.measured_mm:.1f}{sd_str} mm vs {cr.expected_mm:.1f} mm "
                f"(err {cr.error_mm:+.1f} mm{z_str})"
            )
            for w in cr.warnings:
                lines.append(f"  - warning: {w}")

    lines.extend(["", "## Per-photograph residuals (worst first)"])
    for pr in photo_residuals[:12]:
        tag = " [OUTLIER]" if pr.is_outlier else ""
        src = "ref" if pr.from_reference else "PnP"
        lines.append(
            f"- `{pr.photo_id}` ({src}): rms {pr.rms_px2000:.2f} px, "
            f"f {pr.f_start_px:.0f} -> {pr.f_px:.0f} px, "
            f"pp ({pr.pp_offset[0]:+.0f}, {pr.pp_offset[1]:+.0f}), "
            + (f"k1 {pr.k1:+.4f}" + (f" k2 {pr.k2:+.4f}" if pr.k2 else "") + ", " if (pr.k1 or pr.k2) else "")
            +
            f"{pr.n_obs} obs{tag}"
        )

    if worst_observations:
        lines.extend(["", "## Worst individual clicks"])
        for ob in worst_observations[:10]:
            lines.append(
                f"- `{ob.photo_id}` `{ob.feature_id}`: {ob.error_px2000:.2f} px (2000 px scale)"
            )

    if bundle_result.warnings:
        lines.extend(["", "## Undetermined / weak geometry"])
        for w in bundle_result.warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"
