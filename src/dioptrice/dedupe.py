"""Duplicate photograph detection (same picture at another resolution or crop).

Combines two detectors:
1. Mark-based similarity (Umeyama 2D similarity between shared placed points,
   with tight rotation, residual, and spatial-spread checks).
2. Image-based SIFT + RANSAC similarity (``cv2.estimateAffinePartial2D`` on
   downscaled working copies, converted back to original-pixel scale).

Grouping rules (from ``docs/EXOMARS-LESSONS.md`` #5):
- Chooses the canonical copy by a caller-supplied ``source_priority`` rank
  (lower rank wins; e.g., original sources rank 0, re-posted copies rank 1+),
  breaking ties by larger pixel area ``width * height``.
- Enforces **direct** pairwise verification against the canonical photograph so
  transitive chaining of weak matches cannot merge distinct scenes.

Honest limits:
- Detects rescaled, recompressed, and cropped duplicates; does not detect
  heavily rotated (> 3 deg) or perspective-warped re-photographs of a screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import os
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np

from dioptrice import marks
from dioptrice.marks import MarkFile


@dataclass(frozen=True)
class DuplicateMatch:
    """Pairwise evidence that two photographs depict the same original frame."""

    photo_a: str
    photo_b: str
    method: str
    scale_b_over_a: float
    rotation_deg: float
    evidence: str


@dataclass(frozen=True)
class DuplicateCopy:
    """One non-canonical duplicate copy to skip during bundle adjustment."""

    photo_id: str
    size: tuple[int, int]
    evidence: list[str] = field(default_factory=list)


@dataclass
class DuplicateGroup:
    """One canonical photograph and its directly verified duplicate copies."""

    canonical: str
    canonical_size: tuple[int, int]
    copies: list[DuplicateCopy] = field(default_factory=list)


def fit_similarity_2d(
    src_xy: np.ndarray, dst_xy: np.ndarray
) -> tuple[float, float, float]:
    """Fit least-squares 2D similarity ``dst ~ s * R @ src + t`` (Umeyama).

    Returns ``(scale, rotation_deg, rms_px)``.
    """
    P = np.asarray(src_xy, dtype=float)
    Q = np.asarray(dst_xy, dtype=float)
    if len(P) < 2:
        raise ValueError("Need at least 2 point pairs for 2D similarity")
    mp = P.mean(axis=0)
    mq = Q.mean(axis=0)
    A = P - mp
    B = Q - mq
    denom = float(np.sum(A * A)) / len(P)
    if denom <= 1e-12:
        return 1.0, 0.0, float(np.sqrt(np.mean(np.sum((Q - mq) ** 2, axis=1))))

    U, S, Vt = np.linalg.svd((B.T @ A) / len(P))
    det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    R = U @ np.diag([1.0, det_sign]) @ Vt
    scale = float(np.sum(S * np.array([1.0, det_sign])) / denom)
    t = mq - scale * (R @ mp)
    pred = scale * (P @ R.T) + t
    rms = float(math.sqrt(float(np.mean(np.sum((pred - Q) ** 2, axis=1)))))
    rot_deg = float(math.degrees(math.atan2(R[1, 0], R[0, 0])))
    return scale, rot_deg, rms


def detect_mark_duplicates(
    mark_files: Sequence[MarkFile],
    *,
    min_common: int = 5,
    max_rot_deg: float = 2.0,
    max_rms_ext_frac: float = 0.006,
    max_rms_dim_frac: float = 0.002,
    min_spread_frac: float = 0.05,
    scale_bounds: tuple[float, float] = (0.05, 20.0),
) -> dict[tuple[str, str], DuplicateMatch]:
    """Detect duplicate photographs from shared marked point geometry."""
    pts_by_photo: dict[str, dict[str, tuple[float, float]]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for mf in mark_files:
        if mf.size is not None:
            sizes[mf.photo_id] = mf.size
        pmap = pts_by_photo.setdefault(mf.photo_id, {})
        for fid, pm in mf.points.items():
            pmap[marks.scoped_feature_id(mf.feature_set, fid)] = (float(pm.x), float(pm.y))

    stems = sorted(pid for pid in pts_by_photo if pid in sizes)
    matches: dict[tuple[str, str], DuplicateMatch] = {}
    for a, b in itertools.combinations(stems, 2):
        common = sorted(set(pts_by_photo[a]) & set(pts_by_photo[b]))
        if len(common) < min_common:
            continue
        pa = np.asarray([pts_by_photo[a][k] for k in common], dtype=float)
        pb = np.asarray([pts_by_photo[b][k] for k in common], dtype=float)
        spread = float(np.max(np.ptp(pa, axis=0))) / max(sizes[a])
        if spread <= min_spread_frac:
            continue
        ext_b = float(np.max(np.ptp(pb, axis=0)))
        long_dim = float(max(max(sizes[a]), max(sizes[b])))
        s, rot, rms = fit_similarity_2d(pa, pb)
        if (
            abs(rot) < max_rot_deg
            and rms < max_rms_ext_frac * ext_b
            and rms < max_rms_dim_frac * long_dim
            and scale_bounds[0] < s < scale_bounds[1]
        ):
            matches[(a, b)] = DuplicateMatch(
                photo_a=a,
                photo_b=b,
                method="marks",
                scale_b_over_a=s,
                rotation_deg=rot,
                evidence=f"{len(common)} common points, rms {rms:.2f} px, rotation {rot:.1f} deg",
            )
    return matches


def detect_image_duplicates(
    image_paths: Mapping[str, str | os.PathLike[str]],
    *,
    work_max_dim: int = 1000,
    n_features: int = 2500,
    ratio_thresh: float = 0.75,
    min_good_matches: int = 40,
    min_inliers: int = 60,
    min_inlier_ratio: float = 0.5,
    ransac_px: float = 3.0,
    max_rot_deg: float = 3.0,
    scale_bounds: tuple[float, float] = (0.05, 20.0),
) -> tuple[dict[tuple[str, str], DuplicateMatch], dict[str, tuple[int, int]]]:
    """Detect duplicate/cropped/resized images with SIFT + RANSAC 2D similarity."""
    sift = cv2.SIFT_create(nfeatures=n_features)
    feats: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    img_sizes: dict[str, tuple[int, int]] = {}

    for pid in sorted(image_paths):
        im = cv2.imread(str(image_paths[pid]), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        h, w = im.shape[:2]
        img_sizes[pid] = (w, h)
        sc = min(work_max_dim / max(w, h), 1.0)
        im_work = (
            cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            if sc < 1.0
            else im
        )
        kp, desc = sift.detectAndCompute(im_work, None)
        if desc is not None and len(kp) > 30:
            pts = np.asarray([k.pt for k in kp], dtype=np.float32)
            feats[pid] = (pts, desc, sc)

    bf = cv2.BFMatcher()
    matches: dict[tuple[str, str], DuplicateMatch] = {}
    for a, b in itertools.combinations(sorted(feats), 2):
        pts_a, desc_a, sc_a = feats[a]
        pts_b, desc_b, sc_b = feats[b]
        knn = bf.knnMatch(desc_a, desc_b, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < ratio_thresh * m[1].distance]
        if len(good) < min_good_matches:
            continue
        src = pts_a[[m.queryIdx for m in good]]
        dst = pts_b[[m.trainIdx for m in good]]
        T, inl = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_px,
            maxIters=4000,
        )
        if T is None or inl is None:
            continue
        n_inl = int(np.sum(inl))
        s_work = float(math.hypot(float(T[0, 0]), float(T[1, 0])))
        rot = float(math.degrees(math.atan2(float(T[1, 0]), float(T[0, 0]))))
        s_orig = s_work * (sc_a / sc_b)
        if (
            n_inl >= min_inliers
            and (n_inl / len(good)) >= min_inlier_ratio
            and abs(rot) < max_rot_deg
            and scale_bounds[0] < s_orig < scale_bounds[1]
        ):
            matches[(a, b)] = DuplicateMatch(
                photo_a=a,
                photo_b=b,
                method="images",
                scale_b_over_a=s_orig,
                rotation_deg=rot,
                evidence=f"{n_inl} agreeing matches of {len(good)}, rotation {rot:.1f} deg",
            )
    return matches, img_sizes


def find_duplicates(
    *,
    mark_files: Sequence[MarkFile] = (),
    image_paths: Mapping[str, str | os.PathLike[str]] | None = None,
    source_priority: Callable[[str], int] | None = None,
    use_images: bool = True,
    min_common_marks: int = 5,
    min_inliers: int = 60,
    min_good_matches: int = 40,
) -> list[DuplicateGroup]:
    """Cluster duplicate photographs and select canonical originals.

    Canonical selection prefers smaller ``source_priority(photo_id)`` first
    (default 0 for all photos), then more pixels ``width * height``, then
    lexicographic ``photo_id``. Only copies with a direct pairwise match to the
    chosen canonical copy are included in each group.
    """
    sizes: dict[str, tuple[int, int]] = {}
    for mf in mark_files:
        if mf.size is not None:
            sizes[mf.photo_id] = mf.size

    mark_matches = (
        detect_mark_duplicates(mark_files, min_common=min_common_marks)
        if mark_files
        else {}
    )
    img_matches: dict[tuple[str, str], DuplicateMatch] = {}
    if use_images and image_paths:
        img_matches, img_sizes = detect_image_duplicates(
            image_paths, min_good_matches=min_good_matches, min_inliers=min_inliers
        )
        for pid, sz in img_sizes.items():
            sizes.setdefault(pid, sz)

    all_ids = sorted(set(sizes) | ({mf.photo_id for mf in mark_files}))
    pairs: dict[tuple[str, str], list[DuplicateMatch]] = {}

    if use_images and image_paths:
        for k, m in img_matches.items():
            pairs.setdefault(k, []).append(m)
        for k, m in mark_matches.items():
            if k in pairs or k[0] not in image_paths or k[1] not in image_paths:
                pairs.setdefault(k, []).append(m)
    else:
        for k, m in mark_matches.items():
            pairs.setdefault(k, []).append(m)

    parent = {pid: pid for pid in all_ids}

    def root(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if a in parent and b in parent:
            parent[root(a)] = root(b)

    clusters: dict[str, list[str]] = {}
    for pid in all_ids:
        clusters.setdefault(root(pid), []).append(pid)

    prio_fn = source_priority or (lambda _pid: 0)
    groups: list[DuplicateGroup] = []

    for members in clusters.values():
        if len(members) < 2:
            continue
        members.sort(
            key=lambda pid: (
                prio_fn(pid),
                -(sizes.get(pid, (0, 0))[0] * sizes.get(pid, (0, 0))[1]),
                pid,
            )
        )
        canonical = members[0]
        copies: list[DuplicateCopy] = []
        for cand in members[1:]:
            key = (canonical, cand) if (canonical, cand) in pairs else (cand, canonical)
            if key not in pairs:
                continue
            ev = [f"{m.method}: {m.evidence}" for m in pairs[key]]
            copies.append(
                DuplicateCopy(
                    photo_id=cand,
                    size=sizes.get(cand, (0, 0)),
                    evidence=ev,
                )
            )
        if copies:
            groups.append(
                DuplicateGroup(
                    canonical=canonical,
                    canonical_size=sizes.get(canonical, (0, 0)),
                    copies=copies,
                )
            )

    groups.sort(key=lambda g: g.canonical)
    return groups


def duplicate_photo_ids(groups: Sequence[DuplicateGroup]) -> set[str]:
    """Return all non-canonical copy photo IDs to exclude from solves."""
    return {c.photo_id for g in groups for c in g.copies}


def canonical_map(groups: Sequence[DuplicateGroup]) -> dict[str, str]:
    """Return ``{copy_photo_id: canonical_photo_id}`` mapping."""
    return {c.photo_id: g.canonical for g in groups for c in g.copies}
