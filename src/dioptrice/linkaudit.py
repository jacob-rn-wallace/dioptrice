"""Audit of edge links: find marks that probably point at the wrong model edge.

Mark identity is the main failure mode of this method: a mark clicked on one edge but linked to
another (an opposite corner, a mirrored side) bends the whole solution while the solver reports
a confident answer. After a model bundle this module

- computes every straight-edge mark's residual at the solution (``audit_edge_links``),
- flags the marks that fit far worse than the rest and says which other model edge each one
  would fit instead (a relabelling suggestion), and
- optionally re-solves without the flagged marks, round by round (``solve_with_audit``), and
  reports exactly what it excluded so the user can check those links.

Limits: only straight-edge marks are audited (horizon marks are not); a wrong link that happens
to fit the solution (a parallel edge a few pixels away) cannot be detected from the image data;
if more than a fraction of the marks are wrong the fit itself is unreliable and the audit says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from dioptrice import bundle, marks, model
from dioptrice.marks import EdgeMark, MarkFile


@dataclass
class LinkAudit:
    """One straight-edge mark and how well it fits at the solution (2000 px scale)."""

    photo_id: str
    edge_id: str
    rms_px2000: float
    flagged: bool = False
    fits_instead: str | None = None  # model edge id that fits this mark clearly better, if any
    fits_instead_rms_px2000: float | None = None


@dataclass
class AuditedSolve:
    """Result of ``solve_with_audit``: the final fit plus what was excluded and why."""

    result: bundle.ModelBundleResult
    excluded: list[LinkAudit] = field(default_factory=list)  # flagged and removed, over all rounds
    remaining: list[LinkAudit] = field(default_factory=list)  # audit of the final fit
    rounds: int = 0
    restored: int = 0  # marks dropped early that fit well under the settled solution and were put back
    first_result: bundle.ModelBundleResult | None = None  # the fit before any exclusion
    warnings: list[str] = field(default_factory=list)


def _cam_vec(cr: bundle.CameraResult) -> np.ndarray:
    return np.array([*cr.rvec, *cr.t, math.log(cr.f_px), *cr.pp_offset], dtype=float)


def _edge_world(spec: model.ModelSpec, res: bundle.ModelBundleResult) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World endpoints of every model edge at the solution, keyed by mark id."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    local = model.model_edges(spec, res.dims)
    for ins in spec.instances:
        R, t = res.poses[ins]
        for (pn, ek), (p0, p1) in local.items():
            out[model.feature_id(ins, pn, ek)] = (R @ p0 + t, R @ p1 + t)
    return out


def _rms(cr: bundle.CameraResult, p0: np.ndarray, p1: np.ndarray, seg: tuple[np.ndarray, np.ndarray]) -> float:
    r1, r2 = bundle.facade_edge_residuals(p0, p1 - p0, _cam_vec(cr), seg, cr.width, cr.height, length_ref_px=100.0)
    return math.sqrt(r1 * r1 + r2 * r2) * 2000.0 / max(cr.width, cr.height)


def audit_edge_links(
    spec: model.ModelSpec,
    mark_files: Sequence[MarkFile],
    res: bundle.ModelBundleResult,
    *,
    min_flag_px2000: float = 8.0,
    flag_factor: float = 6.0,
    alt_factor: float = 0.25,
) -> list[LinkAudit]:
    """Residual of every straight-edge mark; flag those far above the typical fit.

    A mark is flagged when its residual exceeds ``min_flag_px2000`` and ``flag_factor`` times the
    median residual. For a flagged mark the best alternative model edge is reported when it fits
    at under ``alt_factor`` of the assigned residual (and below ``min_flag_px2000``). The
    alternative may be an edge the photograph cannot actually show; the user must check.
    """
    world = _edge_world(spec, res)
    rows: list[LinkAudit] = []
    for mf in mark_files:
        cr = res.cameras.get(mf.photo_id)
        if cr is None:
            continue
        for eid, em in mf.edges.items():
            if eid not in world:  # horizon marks and unknown ids
                continue
            rows.append(LinkAudit(mf.photo_id, eid, _rms(cr, *world[eid], em.endpoints())))
    if not rows:
        return rows
    med = float(np.median([r.rms_px2000 for r in rows]))
    cut = max(min_flag_px2000, flag_factor * med)
    by_photo = {mf.photo_id: mf for mf in mark_files}
    for r in rows:
        if r.rms_px2000 <= cut:
            continue
        r.flagged = True
        cr = res.cameras[r.photo_id]
        seg = by_photo[r.photo_id].edges[r.edge_id].endpoints()
        best = min(
            ((_rms(cr, *pts, seg), eid) for eid, pts in world.items() if eid != r.edge_id),
            default=None,
        )
        if best is not None and best[0] < min(min_flag_px2000, alt_factor * r.rms_px2000):
            r.fits_instead, r.fits_instead_rms_px2000 = best[1], best[0]
    return rows


def _without(mark_files: Iterable[MarkFile], drop: set[tuple[str, str]]) -> list[MarkFile]:
    out = []
    for mf in mark_files:
        keep = {k: v for k, v in mf.edges.items() if (mf.photo_id, k) not in drop}
        out.append(
            MarkFile(
                photo_id=mf.photo_id, feature_set=mf.feature_set, width=mf.width, height=mf.height,
                camera=mf.camera, hardware=mf.hardware, points=dict(mf.points), edges=keep,
                states=dict(mf.states), point_states=dict(mf.point_states),
                edge_states={k: v for k, v in mf.edge_states.items() if k in keep or k not in mf.edges},
                metadata=dict(mf.metadata), path=mf.path,
            )
        )
    return out


def audit_and_resolve(
    spec: model.ModelSpec,
    mark_files: Sequence[MarkFile],
    first: bundle.ModelBundleResult,
    resolve: Any,
    *,
    max_rounds: int = 5,
    max_drop_fraction: float = 0.15,
    worst_fraction: float = 0.5,
) -> AuditedSolve:
    """Audit a finished fit, drop the worst suspect links and re-solve until none is flagged.

    ``resolve(files, previous_result)`` re-solves with the remaining marks (warm-started from
    ``previous_result``). Each round removes only the worst flagged marks (those with at least
    ``worst_fraction`` of the largest residual), because a few wrong links bend the fit so that
    good marks look bad too. In total never more than ``max_drop_fraction`` of the straight-edge
    marks are removed; beyond that the data are too contaminated to trust and a warning says so.
    """
    files = list(mark_files)
    res = first
    out = AuditedSolve(result=res, first_result=first)
    n_edge = sum(1 for mf in files for e in mf.edges if e.startswith(f"{spec.instances[0]}_") and not e.endswith("_limb"))
    dropped: set[tuple[str, str]] = set()
    audit = audit_edge_links(spec, files, res)
    for _ in range(max_rounds):
        out.remaining = audit
        flagged = [a for a in audit if a.flagged]
        if not flagged:
            break
        budget = int(max_drop_fraction * n_edge) - len(dropped)
        if budget <= 0:
            out.warnings.append(
                f"More than {int(100 * max_drop_fraction)}% of the straight-edge links look wrong "
                f"({len(dropped) + len(flagged)} of {n_edge}): the fit cannot be trusted. Check the links."
            )
            break
        flagged.sort(key=lambda a: -a.rms_px2000)
        worst = flagged[0].rms_px2000
        take = [a for a in flagged if a.rms_px2000 >= worst_fraction * worst][:budget]
        for a in take:
            dropped.add((a.photo_id, a.edge_id))
        out.excluded.extend(take)
        files = _without(mark_files, dropped)
        res = resolve(files, res)
        audit = audit_edge_links(spec, files, res)
        out.rounds += 1
    # Restoration: marks dropped while the fit was still bent may fit well under the settled solution.
    if dropped:
        world = _edge_world(spec, res)
        by_key = {(mf.photo_id, k): (mf, e) for mf in mark_files for k, e in mf.edges.items()}
        med = float(np.median([a.rms_px2000 for a in audit])) if audit else 0.0
        cut = max(8.0, 6.0 * med)
        back = set()
        for a in out.excluded:
            mf, em = by_key[(a.photo_id, a.edge_id)]
            cr = res.cameras.get(a.photo_id)
            if cr is not None and a.edge_id in world and _rms(cr, *world[a.edge_id], em.endpoints()) <= cut:
                back.add((a.photo_id, a.edge_id))
        if back:
            dropped -= back
            out.excluded = [a for a in out.excluded if (a.photo_id, a.edge_id) not in back]
            files = _without(mark_files, dropped)
            res = resolve(files, res)
            audit = audit_edge_links(spec, files, res)
            out.restored = len(back)
    out.remaining = audit
    out.result = res
    if any(a.flagged for a in audit):
        out.warnings.append(
            f"{sum(a.flagged for a in audit)} link(s) still fit badly after {out.rounds} round(s); check them."
        )
    return out


def solve_with_audit(
    spec: model.ModelSpec,
    mark_files: Sequence[MarkFile],
    *,
    solve: Any = None,
    max_rounds: int = 5,
    max_drop_fraction: float = 0.15,
    worst_fraction: float = 0.5,
    **solve_kwargs: Any,
) -> AuditedSolve:
    """Solve with ``bundle.solve_model_bundle`` (or ``solve``), then audit and re-solve (see above)."""
    solve = solve or bundle.solve_model_bundle
    first = solve(spec, list(mark_files), **solve_kwargs)

    def resolve(files: list[MarkFile], prev: bundle.ModelBundleResult) -> bundle.ModelBundleResult:
        # a warm start needs far fewer iterations than the first solve
        kw = dict(solve_kwargs, initial_dims=prev.dims, initial_cameras=prev.cameras)
        kw.setdefault("options", bundle.BundleOptions(max_nfev=30))
        return solve(spec, files, **kw)

    return audit_and_resolve(
        spec, mark_files, first, resolve,
        max_rounds=max_rounds, max_drop_fraction=max_drop_fraction, worst_fraction=worst_fraction,
    )
