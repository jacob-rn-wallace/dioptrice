"""Local HTTP backend for the Facade-inspired Dioptrice Workbench.

Coordinates project images, mark directories (saved relative to
``project_root``), reference objects, parametric primitive models, live bundle
solves (Facade two-step initial estimate, point bundle, and model bundle), and
exact 2D wireframe reprojection back onto source photographs.

Honest limits:
- Binds only to ``127.0.0.1`` with no user authentication; intended for
  single-user local interactive sessions only.
- Static geometry/camera forms are inspectable in Phase 1; interactive constraint
  editing and per-parameter lock checkboxes are planned for Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlparse
import webbrowser

import cv2
import numpy as np

from dioptrice import bundle, checks, marks, model, refobj, studio_bridge
from dioptrice.bundle import BundleError, BundleOptions
from dioptrice.checks import CheckSpec
from dioptrice.marker.server import marks_filename, resolve_output_dir, write_mark_json
from dioptrice.marks import MarkError, MarkFile
from dioptrice.model import ModelError, ModelSpec
from dioptrice.refobj import ReferenceObject

# Static files of the Dioptrice Studio front end (plain HTML, CSS and JS, no build step).
STUDIO_DIR = Path(__file__).resolve().parent / "studio"
_STUDIO_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".json": "application/json",
}

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_SKIP_IMAGE_DIRS = frozenset({"coverage-thumbs", "thumbs", "work", "renders"})
_SAFE_BLOCK_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


@dataclass
class WorkbenchConfig:
    """Configuration for a running Dioptrice Workbench session."""

    project_root: Path
    title: str
    default_set: str
    image_paths: dict[str, Path] = field(default_factory=dict)
    marks_dirs: dict[str, Path] = field(default_factory=dict)
    spec: ModelSpec | None = None
    model_path: Path | None = None
    reference: ReferenceObject | None = None
    check_specs: list[CheckSpec] = field(default_factory=list)
    skip_photos: set[str] = field(default_factory=set)
    solve_out: Path | None = None


def discover_images(
    image_dir: Path,
    *,
    allowed_stems: set[str] | None = None,
    skip_dirs: Sequence[str] = tuple(sorted(_SKIP_IMAGE_DIRS)),
) -> dict[str, Path]:
    """Find non-derived images under ``image_dir`` keyed by filename stem."""
    out: dict[str, Path] = {}
    if not image_dir.is_dir():
        return out
    skip_set = set(skip_dirs)
    for p in sorted(image_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in _IMAGE_EXTS:
            continue
        rel_dirs = p.relative_to(image_dir).parts[:-1]
        if any(part.startswith(".") or part in skip_set for part in rel_dirs):
            continue
        if allowed_stems is not None and p.stem not in allowed_stems:
            continue
        out.setdefault(p.stem, p)
    return out


def discover_mark_dirs(
    project_root: Path,
    explicit_paths: Sequence[str | os.PathLike[str]] = (),
    *,
    default_set: str,
) -> dict[str, Path]:
    """Resolve ``{feature_set: dir}`` from explicit paths or ``*-marks`` folders."""
    out: dict[str, Path] = {}
    for raw in explicit_paths:
        p = Path(raw)
        resolved = p if p.is_absolute() else (project_root / p).resolve()
        fset = resolved.name[:-6] if resolved.name.endswith("-marks") else resolved.name
        out[fset] = resolved
    if not explicit_paths:
        for child in sorted(project_root.iterdir()):
            if child.is_dir() and child.name.endswith("-marks"):
                out[child.name[:-6]] = child
    if default_set not in out:
        out[default_set] = resolve_output_dir(project_root, default_set)
    return out


def _euler_deg_from_R(R: np.ndarray) -> list[float]:
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy > 1e-6:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        ry = math.atan2(-float(R[2, 0]), sy)
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        ry = math.atan2(-float(R[2, 0]), sy)
        rz = 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def _clip_segment_near(
    p0_cam: np.ndarray, p1_cam: np.ndarray, z_min: float = 10.0
) -> tuple[np.ndarray, np.ndarray] | None:
    z0, z1 = float(p0_cam[2]), float(p1_cam[2])
    if z0 < z_min and z1 < z_min:
        return None
    a, b = p0_cam.copy(), p1_cam.copy()
    if z0 < z_min:
        t = (z_min - z0) / (z1 - z0)
        a = a + t * (b - a)
    elif z1 < z_min:
        t = (z_min - z1) / (z0 - z1)
        b = b + t * (a - b)
    return a, b


def _project_cam_pts(
    pts_cam: np.ndarray, f_px: float, w: int, h: int, pp_offset: tuple[float, float]
) -> np.ndarray:
    cx = w / 2.0 + float(pp_offset[0])
    cy = h / 2.0 + float(pp_offset[1])
    u = cx + f_px * (pts_cam[:, 0] / pts_cam[:, 2])
    v = cy + f_px * (pts_cam[:, 1] / pts_cam[:, 2])
    return np.column_stack([u, v])


def _serialize_model_geometry(
    spec: ModelSpec,
    dims: Mapping[str, float],
    poses: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    frames = model.primitive_frames(spec, dims)
    inst_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ins in spec.instances:
        if poses and ins in poses:
            norm = model._normalize_pose(poses[ins])
            assert norm is not None
            inst_poses[ins] = norm
        else:
            inst_poses[ins] = (np.eye(3), np.zeros(3, dtype=float))

    faces_out: list[dict[str, Any]] = []
    edges_out: list[dict[str, Any]] = []
    points_out: list[dict[str, Any]] = []
    limbs_out: list[dict[str, Any]] = []
    round_out: list[dict[str, Any]] = []

    box_quad_idx = (
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    )

    for ins in spec.instances:
        Ri, ti = inst_poses[ins]
        for pname, prim in spec.primitives.items():
            Rp, tp = frames[pname]
            Rw = Ri @ Rp
            tw = Ri @ tp + ti
            s = model.primitive_size(spec, dims, pname)

            if prim.kind == "box":
                hx, hy, hz = s[0] / 2.0, s[1] / 2.0, s[2] / 2.0
                corners_loc = np.array(
                    [
                        [sx * hx, sy * hy, sz * hz]
                        for sx in (-1.0, 1.0)
                        for sy in (-1.0, 1.0)
                        for sz in (-1.0, 1.0)
                    ],
                    dtype=float,
                )
                corners_w = (Rw @ corners_loc.T).T + tw
                for q in box_quad_idx:
                    faces_out.append(
                        {
                            "instance": ins,
                            "primitive": pname,
                            "pts": [[round(float(c), 3) for c in corners_w[idx]] for idx in q],
                        }
                    )
            elif prim.kind == "cylinder":
                n_seg = 16
                rx, ry, hz = s[0] / 2.0, s[1] / 2.0, s[2] / 2.0
                ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
                bot_loc = np.column_stack([rx * np.cos(ang), ry * np.sin(ang), np.full(n_seg, -hz)])
                top_loc = np.column_stack([rx * np.cos(ang), ry * np.sin(ang), np.full(n_seg, hz)])
                bot_w = (Rw @ bot_loc.T).T + tw
                top_w = (Rw @ top_loc.T).T + tw
                faces_out.append(
                    {
                        "instance": ins,
                        "primitive": pname,
                        "pts": [[round(float(c), 3) for c in pt] for pt in reversed(bot_w)],
                    }
                )
                faces_out.append(
                    {
                        "instance": ins,
                        "primitive": pname,
                        "pts": [[round(float(c), 3) for c in pt] for pt in top_w],
                    }
                )
                for k in range(n_seg):
                    kn = (k + 1) % n_seg
                    faces_out.append(
                        {
                            "instance": ins,
                            "primitive": pname,
                            "pts": [
                                [round(float(c), 3) for c in bot_w[k]],
                                [round(float(c), 3) for c in bot_w[kn]],
                                [round(float(c), 3) for c in top_w[kn]],
                                [round(float(c), 3) for c in top_w[k]],
                            ],
                        }
                    )
            else:
                # wedge, pyramid, bay, dome: faces come from the model module
                for poly in model.primitive_faces(spec, dims, pname):
                    poly_w = (Rw @ poly.T).T + tw
                    faces_out.append(
                        {
                            "instance": ins,
                            "primitive": pname,
                            "pts": [[round(float(c), 3) for c in pt] for pt in poly_w],
                        }
                    )

        ed_map = model.model_edges(spec, dims, pose=inst_poses[ins])
        for (pn, ek), (p0, p1) in sorted(ed_map.items()):
            fid = model.feature_id(ins, pn, ek)
            edges_out.append(
                {
                    "id": fid,
                    "instance": ins,
                    "primitive": pn,
                    "feature": ek,
                    "label": model.feature_label(spec, ins, pn, ek),
                    "p0": [round(float(v), 3) for v in p0],
                    "p1": [round(float(v), 3) for v in p1],
                }
            )
        for (pn, _), (c_w, r_w, up_w) in sorted(
            model.model_limbs(spec, dims, pose=inst_poses[ins]).items()
        ):
            limbs_out.append(
                {
                    "id": model.feature_id(ins, pn, model.LIMB_FEATURE),
                    "instance": ins,
                    "primitive": pn,
                    "label": model.feature_label(spec, ins, pn, model.LIMB_FEATURE),
                    "kind": "dome",
                    "centre": [round(float(v), 3) for v in c_w],
                    "radius": round(float(r_w), 3),
                    "up": [round(float(v), 6) for v in up_w],
                }
            )
        for (pn, _), lm in sorted(model.model_round_limbs(spec, dims, pose=inst_poses[ins]).items()):
            round_out.append(
                {
                    "id": model.feature_id(ins, pn, model.LIMB_FEATURE),
                    "side_ids": [model.feature_id(ins, pn, sf) for sf in model.SIDE_FEATURES],
                    # a point on the circular edge of each end face that has one (a cone's tip has none)
                    "rim_ids": [
                        model.feature_id(ins, pn, rf)
                        for rf, rad in zip(model.RIM_FEATURES, (float(lm["r1"]), float(lm["r0"])))
                        if rad > 1e-9
                    ],
                    "instance": ins,
                    "primitive": pn,
                    "label": model.feature_label(spec, ins, pn, model.SIDE_FEATURES[0]),
                    "kind": "round",
                    "centre": [round(float(v), 3) for v in lm["centre"]],
                    "up": [round(float(v), 6) for v in lm["up"]],
                    "height": round(float(lm["height"]), 3),
                    "r0": round(float(lm["r0"]), 3),
                    "r1": round(float(lm["r1"]), 3),
                }
            )
        pt_map = model.model_points(spec, dims, pose=inst_poses[ins])
        for (pn, ft), p in sorted(pt_map.items()):
            fid = model.feature_id(ins, pn, ft)
            points_out.append(
                {
                    "id": fid,
                    "instance": ins,
                    "primitive": pn,
                    "feature": ft,
                    "label": model.feature_label(spec, ins, pn, ft),
                    "xyz": [round(float(v), 3) for v in p],
                }
            )

    symbol_refs: dict[str, int] = {sym: 0 for sym in spec.dims}
    children: dict[str, list[str]] = {pn: [] for pn in spec.primitives}
    for pn, p in spec.primitives.items():
        parent = p.attach.to if p.attach is not None else (p.place.to if p.place else None)
        if parent in children:
            children[parent].append(pn)
        refs = list(p.size[:2] if p.kind == "cylinder" else p.size) + list(p.params.values())
        if p.place is not None:
            refs += [a.offset for a in p.place.axes.values()]
        for s in refs:
            if isinstance(s, str) and s in symbol_refs:
                symbol_refs[s] += 1

    return {
        "name": spec.name,
        "dims": {k: float(v) for k, v in dims.items()},
        "spec_dims": {k: (float(v) if v is not None else None) for k, v in spec.dims.items()},
        "guess": {k: float(v) for k, v in spec.guess.items()},
        "symbol_refs": symbol_refs,
        "free_symbols": spec.free_symbols(),
        "instances": list(spec.instances),
        "primitives": {
            pn: {
                "type": p.kind,
                "size": list(p.size),
                "params": dict(p.params),
                "place": _place_to_dict(p.place),
                "children": children[pn],
                "attach": (
                    {
                        "to": p.attach.to,
                        "parent_face": p.attach.parent_face,
                        "self_face": p.attach.self_face,
                        "twist_deg": p.attach.twist_deg,
                    }
                    if p.attach
                    else None
                ),
            }
            for pn, p in spec.primitives.items()
        },
        "faces": faces_out,
        "edges": edges_out,
        "points": points_out,
        "limbs": limbs_out,
        "round_solids": round_out,
    }


def _limb_prims(spec: ModelSpec, dims: Mapping[str, float]) -> list[tuple[str, str]]:
    """``(primitive, group word)`` of every dome, whose curved silhouette edge is marked with the Silhouette tool."""
    return [(pn, "silhouette edge") for (pn, _) in model.model_limbs(spec, dims)]


def _round_prims(spec: ModelSpec, dims: Mapping[str, float]) -> list[str]:
    """Cylinders and cones: each is marked through its two straight silhouette sides (edge marks)."""
    return [pn for (pn, _) in model.model_round_limbs(spec, dims)]


def _place_to_dict(place: model.PlaceRelation | None) -> dict[str, Any] | None:
    if place is None:
        return None
    out: dict[str, Any] = {"to": place.to}
    for ax, a in place.axes.items():
        entry: dict[str, Any] = {"offset": a.offset}
        if a.self_bound is not None:
            entry["self"], entry["parent"] = a.self_bound, a.parent_bound
        out[ax] = entry
    if place.rotated_bbox:
        out["rotated_bbox"] = True
    return out


def _angle_to_dict(a: model.AngleSpec) -> Any:
    if a.value is not None:
        return float(a.value)
    out: dict[str, Any] = {"guess": a.guess, "min": a.lo, "max": a.hi}
    if a.prior_sd is not None:
        out["prior_sd"] = a.prior_sd
    return out


def _spec_to_dict(spec: ModelSpec) -> dict[str, Any]:
    prims_out: dict[str, Any] = {}
    for pn, p in spec.primitives.items():
        entry: dict[str, Any] = {"type": p.kind}
        if p.params:
            entry["params"] = dict(p.params)
        else:
            entry["size"] = [p.size[0], p.size[2]] if p.kind == "cylinder" else list(p.size)
        if p.place is not None:
            entry["place"] = _place_to_dict(p.place)
        if p.words:
            entry["words"] = {ax: list(pair) for ax, pair in p.words.items()}
        if p.attach is not None:
            entry["attach"] = {
                "to": p.attach.to,
                "parent_face": p.attach.parent_face,
                "self_face": p.attach.self_face,
                "twist_deg": p.attach.twist_deg,
            }
        if p.rotate is not None:
            entry["rotate"] = {"axis": p.rotate.axis, "angle": p.rotate.angle, "pivot": p.rotate.pivot}
        prims_out[pn] = entry
    extra: dict[str, Any] = {}
    if spec.angles:
        extra["angles"] = {k: _angle_to_dict(v) for k, v in spec.angles.items()}
    if spec.known:
        extra["known"] = {
            k: {"value": v.value, "tol": v.tol, "source": v.source, "role": v.role} for k, v in spec.known.items()
        }
    return {
        **extra,
        "name": spec.name,
        "dims": {k: (float(v) if v is not None else None) for k, v in spec.dims.items()},
        "guess": {k: float(v) for k, v in spec.guess.items()},
        "primitives": prims_out,
        "instances": list(spec.instances),
        "features": [[pn, ft] for pn, ft in spec.features],
    }


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _camera_dict(cr: bundle.CameraResult) -> dict[str, Any]:
    R = cr.R
    centre = (-R.T @ np.asarray(cr.t, dtype=float)).ravel()
    return {
        "rvec": [float(v) for v in cr.rvec],
        "t": [float(v) for v in cr.t],
        "centre": [float(v) for v in centre],
        "euler_deg": _euler_deg_from_R(R),
        "f_px": float(cr.f_px),
        "f_start_px": float(cr.f_start_px),
        "pp_offset": [float(cr.pp_offset[0]), float(cr.pp_offset[1])],
        "rms_px2000": float(cr.rms_px2000),
        "n_obs": int(cr.n_obs),
        "width": int(cr.width),
        "height": int(cr.height),
        "from_reference": bool(cr.from_reference),
    }


class _WorkbenchState:
    def __init__(self, config: WorkbenchConfig, initial_solve: dict[str, Any] | None = None):
        self.config = config
        self.lock = threading.RLock()
        self.latest_solve: dict[str, Any] | None = initial_solve

    def load_all_marks(self) -> dict[str, dict[str, MarkFile]]:
        by_set: dict[str, dict[str, MarkFile]] = {}
        for fset, mdir in sorted(self.config.marks_dirs.items()):
            loaded = marks.load_mark_directory(mdir, feature_set=fset)
            if loaded:
                by_set[fset] = loaded
        return by_set

    def _feature_sets_payload(
        self, marks_by_set: Mapping[str, Mapping[str, MarkFile]]
    ) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {}
        if self.config.spec is not None:
            mset = model.generate_marker_set(self.config.spec)
            entries = list(mset["features"])
            seen_ids = {f[0] for f in entries}
            ed_3d = model.model_edges(self.config.spec, self.config.spec.initial_dims())
            for ins in self.config.spec.instances:
                for idx, ((pn, ek), _) in enumerate(sorted(ed_3d.items())):
                    eid = model.feature_id(ins, pn, ek)
                    if eid not in seen_ids:
                        entries.append(
                            [
                                eid,
                                f"{ins}:{pn} edges",
                                model.feature_label(self.config.spec, ins, pn, ek),
                                [20.0 + (idx % 6) * 40.0, 25.0 + (idx // 6) * 20.0],
                            ]
                        )
            for ins in self.config.spec.instances:
                for pn, word in _limb_prims(self.config.spec, self.config.spec.initial_dims()):
                    lid = model.feature_id(ins, pn, model.LIMB_FEATURE)
                    if lid not in seen_ids:
                        entries.append(
                            [
                                lid,
                                f"{ins}:{pn} {word}",
                                model.feature_label(self.config.spec, ins, pn, model.LIMB_FEATURE),
                                [20.0, 15.0],
                            ]
                        )
                lim0 = {pn_: lm_ for (pn_, _), lm_ in model.model_round_limbs(self.config.spec, self.config.spec.initial_dims()).items()}
                for pn in _round_prims(self.config.spec, self.config.spec.initial_dims()):
                    for k, sf in enumerate(model.SIDE_FEATURES):
                        sid = model.feature_id(ins, pn, sf)
                        if sid not in seen_ids:
                            entries.append(
                                [
                                    sid,
                                    f"{ins}:{pn} silhouette edges",
                                    model.feature_label(self.config.spec, ins, pn, sf),
                                    [20.0 + 12.0 * k, 15.0],
                                ]
                            )
                    for k, rf in enumerate(model.RIM_FEATURES):
                        rad = float(lim0[pn]["r1"] if rf == "rim+y" else lim0[pn]["r0"])
                        rid = model.feature_id(ins, pn, rf)
                        if rad > 1e-9 and rid not in seen_ids:
                            entries.append(
                                [
                                    rid,
                                    f"{ins}:{pn} end rims",
                                    model.feature_label(self.config.spec, ins, pn, rf),
                                    [20.0 + 12.0 * k, 30.0],
                                ]
                            )
            out[self.config.default_set] = entries
        if self.config.reference is not None:
            active = self.config.reference.active_features()
            if active:
                ref_list = []
                pts = sorted(active.items())
                for idx, (fid, feat) in enumerate(pts):
                    sx = 20.0 + (idx % 6) * 40.0
                    sy = 25.0 + (idx // 6) * 30.0
                    ref_list.append([fid, feat.plane_id or "ref", fid, [sx, sy]])
                out.setdefault("ref", ref_list)

        for fset, pm in marks_by_set.items():
            seen: dict[str, tuple[str, bool]] = {}
            for mf in pm.values():
                for fid, st in mf.states.items():
                    grp = (
                        mf.edges[fid].group
                        if fid in mf.edges and mf.edges[fid].group
                        else mf.points[fid].group
                        if fid in mf.points and mf.points[fid].group
                        else fset
                    )
                    is_ed = fid in mf.edge_states
                    seen.setdefault(fid, (grp or fset, is_ed))
            if fset not in out and seen:
                entries = []
                for idx, (fid, (grp, _)) in enumerate(sorted(seen.items())):
                    sx = 20.0 + (idx % 6) * 40.0
                    sy = 25.0 + (idx // 6) * 30.0
                    entries.append([fid, grp, fid, [sx, sy]])
                out[fset] = entries

        out.setdefault(self.config.default_set, [])
        return out

    def _current_model_payload(self) -> dict[str, Any] | None:
        if self.config.spec is None:
            return None
        dims = self.config.spec.initial_dims()
        poses: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        if self.latest_solve:
            s_dims = self.latest_solve.get("dims")
            if isinstance(s_dims, Mapping):
                dims = {k: float(v) for k, v in s_dims.items()}
            s_poses = self.latest_solve.get("poses")
            if isinstance(s_poses, Mapping):
                poses = {}
                for ins, p in s_poses.items():
                    if isinstance(p, Mapping) and "rvec" in p and "t" in p:
                        R_i, _ = cv2.Rodrigues(np.asarray(p["rvec"], dtype=float).reshape(3))
                        poses[ins] = (
                            R_i,
                            np.asarray(p["t"], dtype=float),
                        )
        return _serialize_model_geometry(self.config.spec, dims, poses)

    def project_payload(self) -> dict[str, Any]:
        with self.lock:
            marks_by_set = self.load_all_marks()
            solve = self.latest_solve
            cams = (solve or {}).get("cameras", {})
            photo_sets: dict[str, list[str]] = {}
            for fset, pm in marks_by_set.items():
                for pid in pm:
                    photo_sets.setdefault(pid, []).append(fset)

            all_pids = sorted(
                set(self.config.image_paths) | set(photo_sets) | set(cams)
            )
            photos = []
            for pid in all_pids:
                c = cams.get(pid)
                photos.append(
                    {
                        "id": pid,
                        "has_image": pid in self.config.image_paths,
                        "sets": sorted(photo_sets.get(pid, [])),
                        "posed": c is not None,
                        "rms_px2000": c["rms_px2000"] if c else None,
                        "from_reference": c["from_reference"] if c else None,
                        "n_obs": c["n_obs"] if c else 0,
                        "skipped": pid in self.config.skip_photos,
                    }
                )

            ref_payload = None
            if self.config.reference is not None:
                active = self.config.reference.active_features()
                ref_payload = {
                    "name": self.config.reference.name,
                    "points": {
                        fid: {
                            "xyz": [float(v) for v in feat.xyz],
                            "plane": feat.plane_id,
                        }
                        for fid, feat in sorted(active.items())
                    },
                }

            all_edge_ids: set[str] = set()
            if self.config.spec is not None:
                ed_3d = model.model_edges(self.config.spec, self.config.spec.initial_dims())
                for ins in self.config.spec.instances:
                    for pn, ek in ed_3d:
                        all_edge_ids.add(model.feature_id(ins, pn, ek))
                    for pn, _w in _limb_prims(self.config.spec, self.config.spec.initial_dims()):
                        all_edge_ids.add(model.feature_id(ins, pn, model.LIMB_FEATURE))
                    for pn in _round_prims(self.config.spec, self.config.spec.initial_dims()):
                        all_edge_ids.add(model.feature_id(ins, pn, model.LIMB_FEATURE))  # an older whole-outline mark
                        for sf in model.SIDE_FEATURES:
                            all_edge_ids.add(model.feature_id(ins, pn, sf))
            for pm in marks_by_set.values():
                for mf in pm.values():
                    all_edge_ids.update(mf.edge_states)

            return {
                "title": self.config.title,
                "project_root": str(self.config.project_root),
                "default_set": self.config.default_set,
                "photos": photos,
                "feature_sets": self._feature_sets_payload(marks_by_set),
                "edge_ids": sorted(all_edge_ids),
                "model": self._current_model_payload(),
                "reference": ref_payload,
                "solve": solve,
            }

    def reproject_photo(self, photo_id: str) -> dict[str, Any]:
        with self.lock:
            solve = self.latest_solve
            if not solve or photo_id not in solve.get("cameras", {}):
                return {"photo": photo_id, "posed": False, "edges": [], "points": []}
            cam = solve["cameras"][photo_id]
            rvec = np.asarray(cam["rvec"], dtype=float)
            t = np.asarray(cam["t"], dtype=float)
            R, _ = cv2.Rodrigues(rvec)
            f_px = float(cam["f_px"])
            w, h = int(cam["width"]), int(cam["height"])
            pp = (float(cam["pp_offset"][0]), float(cam["pp_offset"][1]))

            edges_2d: list[dict[str, Any]] = []
            pts_2d: list[dict[str, Any]] = []

            mod_geom = self._current_model_payload()
            if mod_geom is not None:
                for ed in mod_geom["edges"]:
                    p0 = R @ np.asarray(ed["p0"], dtype=float) + t
                    p1 = R @ np.asarray(ed["p1"], dtype=float) + t
                    clipped = _clip_segment_near(p0, p1)
                    if clipped is None:
                        continue
                    q = _project_cam_pts(np.vstack(clipped), f_px, w, h, pp)
                    edges_2d.append(
                        {
                            "id": ed["id"],
                            "x1": round(float(q[0, 0]), 2),
                            "y1": round(float(q[0, 1]), 2),
                            "x2": round(float(q[1, 0]), 2),
                            "y2": round(float(q[1, 1]), 2),
                        }
                    )
                for pt in mod_geom["points"]:
                    pc = R @ np.asarray(pt["xyz"], dtype=float) + t
                    if float(pc[2]) < 10.0:
                        continue
                    q = _project_cam_pts(pc.reshape(1, 3), f_px, w, h, pp)
                    pts_2d.append(
                        {
                            "id": pt["id"],
                            "x": round(float(q[0, 0]), 2),
                            "y": round(float(q[0, 1]), 2),
                            "kind": "model",
                        }
                    )

            for fid, xyz in solve.get("points", {}).items():
                pc = R @ np.asarray(xyz, dtype=float) + t
                if float(pc[2]) < 10.0:
                    continue
                q = _project_cam_pts(pc.reshape(1, 3), f_px, w, h, pp)
                pts_2d.append(
                    {
                        "id": fid,
                        "x": round(float(q[0, 0]), 2),
                        "y": round(float(q[0, 1]), 2),
                        "kind": "point",
                    }
                )

            if self.config.reference is not None:
                for fid, feat in sorted(self.config.reference.active_features().items()):
                    pc = R @ np.asarray(feat.xyz, dtype=float) + t
                    if float(pc[2]) < 10.0:
                        continue
                    q = _project_cam_pts(pc.reshape(1, 3), f_px, w, h, pp)
                    pts_2d.append(
                        {
                            "id": fid,
                            "x": round(float(q[0, 0]), 2),
                            "y": round(float(q[0, 1]), 2),
                            "kind": "ref",
                        }
                    )

            sides_2d: list[dict[str, Any]] = []
            for rs in (mod_geom or {}).get("round_solids", []):
                # the two straight silhouette sides of a cylinder or cone (exact tangent planes through the camera)
                lim = {k: (np.asarray(rs[k], dtype=float) if k in ("centre", "up") else rs[k])
                       for k in ("centre", "up", "height", "r0", "r1")}
                pred = bundle.round_side_lines(R, t, f_px, w / 2.0 + pp[0], h / 2.0 + pp[1], lim)
                segs = []
                if pred is not None:
                    for _line, ends in pred:
                        segs.append([round(float(ends[0, 0]), 2), round(float(ends[0, 1]), 2),
                                     round(float(ends[1, 0]), 2), round(float(ends[1, 1]), 2)])
                rims = []  # the circular edge of each end face, so rim points can be placed on it
                up_ = lim["up"]
                a_ = np.cross(up_, [0.0, 0.0, 1.0] if abs(up_[2]) < 0.9 else [1.0, 0.0, 0.0])
                a_ /= np.linalg.norm(a_)
                b_ = np.cross(up_, a_)
                th_ = np.linspace(0.0, 2.0 * math.pi, 73)
                for end_, rad_ in ((1, lim["r1"]), (-1, lim["r0"])):
                    if rad_ <= 1e-9:
                        continue
                    c_ = lim["centre"] + end_ * 0.5 * lim["height"] * up_
                    ring = c_ + rad_ * (np.outer(np.cos(th_), a_) + np.outer(np.sin(th_), b_))
                    pc = ring @ R.T + t
                    if np.all(pc[:, 2] > 10.0):
                        q = _project_cam_pts(pc, f_px, w, h, pp)
                        rims.append([[round(float(x), 2), round(float(y), 2)] for x, y in q])
                sides_2d.append({"id": rs["id"], "side_ids": rs["side_ids"], "segments": segs, "rims": rims})
            limbs_2d: list[dict[str, Any]] = []
            for lb in (mod_geom or {}).get("limbs", []):
                cam_c = -R.T @ t
                runs = model.dome_horizon_runs(
                    cam_c,
                    np.asarray(lb["centre"], dtype=float),
                    float(lb["radius"]),
                    np.asarray(lb["up"], dtype=float),
                )
                polylines = []
                for run in runs:
                    pc = (R @ run.T).T + t
                    pc = pc[pc[:, 2] > 10.0]
                    if len(pc) >= 2:
                        q = _project_cam_pts(pc, f_px, w, h, pp)
                        polylines.append([[round(float(a), 2), round(float(b), 2)] for a, b in q])
                limbs_2d.append({"id": lb["id"], "runs": polylines})

            return {
                "photo": photo_id,
                "posed": True,
                "edges": edges_2d,
                "points": pts_2d,
                "limbs": limbs_2d,
                "sides": sides_2d,
            }

    def run_solve(
        self,
        *,
        mode: str = "auto",
        qualify_ids: bool = False,
        min_views: int = 2,
    ) -> dict[str, Any]:
        with self.lock:
            marks_by_set = self.load_all_marks()
            all_mfs: list[MarkFile] = [
                mf for fset_map in marks_by_set.values() for mf in fset_map.values()
            ]
            valid_mfs = marks.filter_marks(all_mfs, require_size=True)
            if not valid_mfs:
                raise ValueError("No sized mark files available to solve")

            resolved_mode = mode
            if resolved_mode == "auto":
                resolved_mode = "model" if self.config.spec is not None else "point"

            opts = BundleOptions(qualify_ids=qualify_ids, min_views=min_views)
            payload: dict[str, Any] = {"mode": resolved_mode}

            if resolved_mode == "facade_init":
                if self.config.spec is None:
                    raise ValueError("ModelSpec is required for facade_init mode")
                skip = set(self.config.skip_photos)
                sizes, _, edge_obs, _ = bundle._group_mark_files(
                    valid_mfs, skip, qualify_ids=opts.qualify_ids
                )
                cam_vecs, dims_est = bundle.facade_initial_estimate(
                    self.config.spec, edge_obs, sizes
                )
                if not cam_vecs:
                    raise BundleError(
                        "Initial Facade estimate found no cameras with >= 3 model edges"
                    )
                cams_out: dict[str, Any] = {}
                for pid, cv_vec in cam_vecs.items():
                    w, h = sizes[pid]
                    rvec = np.asarray(cv_vec[:3], dtype=float)
                    t = np.asarray(cv_vec[3:6], dtype=float)
                    f_px = float(math.exp(float(cv_vec[6])))
                    R, _ = cv2.Rodrigues(rvec)
                    cams_out[pid] = {
                        "rvec": [float(v) for v in rvec],
                        "t": [float(v) for v in t],
                        "centre": [float(v) for v in (-R.T @ t)],
                        "euler_deg": _euler_deg_from_R(R),
                        "f_px": f_px,
                        "f_start_px": f_px,
                        "pp_offset": [float(cv_vec[7]), float(cv_vec[8])],
                        "rms_px2000": 0.0,
                        "n_obs": len(edge_obs.get(pid, {})),
                        "width": w,
                        "height": h,
                        "from_reference": False,
                    }
                payload.update(
                    {
                        "overall_rms_px2000": None,
                        "dims": {k: float(v) for k, v in dims_est.items()},
                        "sd": {},
                        "poses": {
                            ins: {"rvec": [0.0, 0.0, 0.0], "t": [0.0, 0.0, 0.0]}
                            for ins in self.config.spec.instances
                        },
                        "cameras": cams_out,
                        "points": {},
                        "checks": [],
                        "warnings": [],
                    }
                )
            elif resolved_mode == "model":
                if self.config.spec is None:
                    raise ValueError("ModelSpec is required for model solve mode")
                mb = bundle.solve_model_bundle(
                    self.config.spec,
                    valid_mfs,
                    reference=self.config.reference,
                    skip_photos=self.config.skip_photos,
                    options=opts,
                )
                payload.update(
                    {
                        "overall_rms_px2000": mb.point_rms_px2000
                        if mb.point_rms_px2000 is not None
                        else mb.edge_rms_px2000,
                        "point_rms_px2000": mb.point_rms_px2000,
                        "edge_rms_px2000": mb.edge_rms_px2000,
                        "limb_rms_px2000": mb.limb_rms_px2000,
                        "dims": {k: float(v) for k, v in mb.dims.items()},
                        "sd": {
                            k: (float(v) if math.isfinite(v) else None)
                            for k, v in mb.sd.items()
                        },
                        "poses": {
                            ins: {
                                "rvec": [
                                    float(v)
                                    for v in cv2.Rodrigues(np.asarray(R_i, dtype=float))[0].ravel()
                                ],
                                "t": [float(v) for v in np.asarray(t_i, dtype=float).ravel()],
                            }
                            for ins, (R_i, t_i) in mb.poses.items()
                        },
                        "cameras": {
                            pid: _camera_dict(cr) for pid, cr in mb.cameras.items()
                        },
                        "points": {},
                        "checks": [],
                        "warnings": list(mb.warnings),
                    }
                )
            elif resolved_mode == "point":
                pb = bundle.solve_point_bundle(
                    valid_mfs,
                    reference=self.config.reference,
                    skip_photos=self.config.skip_photos,
                    options=opts,
                )
                chk_results = (
                    checks.evaluate_checks(pb, self.config.check_specs)
                    if self.config.check_specs
                    else []
                )
                outliers = checks.observation_outliers(
                    pb, valid_mfs, reference=self.config.reference, qualify_ids=qualify_ids
                )
                payload.update(
                    {
                        "overall_rms_px2000": float(pb.overall_rms_px2000),
                        "overall_component_rms_px2000": float(
                            pb.overall_component_rms_px2000
                        ),
                        "cameras": {
                            pid: _camera_dict(cr) for pid, cr in pb.cameras.items()
                        },
                        "points": {
                            k: [float(v) for v in pe.xyz] for k, pe in pb.points.items()
                        },
                        "checks": [
                            {
                                "name": cr.name,
                                "measured_mm": cr.measured_mm,
                                "expected_mm": cr.expected_mm,
                                "sd_mm": cr.sd_mm,
                                "error_mm": cr.error_mm,
                                "z_score": cr.z_score,
                                "tolerance_mm": cr.tolerance_mm,
                                "passed": cr.passed,
                            }
                            for cr in chk_results
                        ],
                        "outliers": [
                            {
                                "photo": ob.photo_id,
                                "feature": ob.feature_id,
                                "error_px2000": ob.error_px2000,
                            }
                            for ob in outliers[:10]
                        ],
                        "warnings": list(pb.warnings),
                    }
                )
            else:
                raise ValueError(f"Unsupported solve mode {mode!r}")

            self.latest_solve = payload
            if self.config.solve_out is not None:
                _write_json_atomic(self.config.solve_out, payload)
        return self.project_payload()

    def _persist_spec(self, spec: ModelSpec) -> None:
        self.config.spec = spec
        if self.config.model_path is None:
            self.config.model_path = self.config.project_root / "model.json"
        _write_json_atomic(self.config.model_path, _spec_to_dict(spec))

    def add_block(
        self,
        *,
        name: str,
        kind: str = "box",
        parent: str | None = None,
        parent_face: str = "f+z",
        self_face: str = "f-z",
        twist_deg: float = 0.0,
    ) -> dict[str, Any]:
        with self.lock:
            clean = name.strip()
            if not _SAFE_BLOCK_RE.match(clean):
                raise ValueError("Block name must start with a letter and use [A-Za-z0-9_-]")
            if kind not in ("box", "cylinder"):
                raise ValueError(f"Unsupported block kind {kind!r}")

            if self.config.spec is None:
                data: dict[str, Any] = {
                    "name": self.config.default_set or "model",
                    "dims": {},
                    "guess": {},
                    "primitives": {},
                    "instances": ["OBJ"],
                    "features": [],
                }
            else:
                data = _spec_to_dict(self.config.spec)

            if clean in data["primitives"]:
                raise ValueError(f"Block {clean!r} already exists")

            def _fresh_sym(suffix: str, default_val: float) -> str:
                sym = f"{clean}_{suffix}"
                idx = 1
                while sym in data["dims"]:
                    sym = f"{clean}_{suffix}_{idx}"
                    idx += 1
                data["dims"][sym] = None
                data["guess"][sym] = default_val
                return sym

            is_root = len(data["primitives"]) == 0
            if kind == "box":
                size_syms = [
                    _fresh_sym("w", 160.0 if is_root else 90.0),
                    _fresh_sym("d", 120.0 if is_root else 90.0),
                    _fresh_sym("h", 90.0 if is_root else 70.0),
                ]
                block_feats = [[clean, c] for c in ("c---", "c+--", "c-+-", "c++-", "c--+", "c+-+", "c-++", "c+++")]
            else:
                size_syms = [
                    _fresh_sym("d", 80.0 if is_root else 60.0),
                    _fresh_sym("h", 120.0 if is_root else 90.0),
                ]
                block_feats = [[clean, c] for c in ("r-x+z", "r+x+z", "r-y+z", "r+y+z", "f+z")]

            prim_entry: dict[str, Any] = {"type": kind, "size": size_syms}
            if not is_root:
                target_parent = parent or next(iter(data["primitives"]))
                if target_parent not in data["primitives"]:
                    raise ValueError(f"Parent block {target_parent!r} does not exist")
                prim_entry["attach"] = {
                    "to": target_parent,
                    "parent_face": parent_face,
                    "self_face": self_face,
                    "twist_deg": float(twist_deg),
                }

            data["primitives"][clean] = prim_entry
            data["features"].extend(block_feats)
            new_spec = model.parse_model_spec(data)
            self._persist_spec(new_spec)
            self.latest_solve = None
        return self.project_payload()

    def delete_block(self, name: str) -> dict[str, Any]:
        with self.lock:
            if self.config.spec is None:
                raise ValueError("No model is loaded")
            data = _spec_to_dict(self.config.spec)
            prims = data["primitives"]
            if name not in prims:
                raise ValueError(f"Unknown block {name!r}")
            if len(prims) <= 1:
                raise ValueError("Cannot delete the sole root block")
            removed = prims.pop(name)
            removed_attach = removed.get("attach")
            for p in prims.values():
                att = p.get("attach")
                if att and att.get("to") == name:
                    if removed_attach is not None:
                        att["to"] = removed_attach["to"]
                    else:
                        del p["attach"]
            data["features"] = [f for f in data["features"] if f[0] != name]
            referenced = {
                s
                for p in prims.values()
                for s in p["size"]
                if isinstance(s, str)
            }
            data["dims"] = {k: v for k, v in data["dims"].items() if k in referenced}
            data["guess"] = {k: v for k, v in data["guess"].items() if k in referenced}
            new_spec = model.parse_model_spec(data)
            self._persist_spec(new_spec)
            self.latest_solve = None
        return self.project_payload()

    def update_block(
        self,
        *,
        name: str,
        attach: Mapping[str, Any] | None = None,
        slot_updates: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        with self.lock:
            if self.config.spec is None:
                raise ValueError("No model is loaded")
            data = _spec_to_dict(self.config.spec)
            prims = data["primitives"]
            if name not in prims:
                raise ValueError(f"Unknown block {name!r}")
            prim = prims[name]

            if attach is not None and prim.get("attach") is not None:
                prim["attach"] = {
                    "to": str(attach.get("to", prim["attach"]["to"])),
                    "parent_face": str(attach.get("parent_face", prim["attach"]["parent_face"])),
                    "self_face": str(attach.get("self_face", prim["attach"]["self_face"])),
                    "twist_deg": float(attach.get("twist_deg", prim["attach"].get("twist_deg", 0.0))),
                }

            for upd in slot_updates:
                idx = upd.get("slot_index")
                if idx is not None:
                    slot_i = int(idx)
                    if slot_i < 0 or slot_i >= len(prim["size"]):
                        raise ValueError(f"Invalid size slot index {slot_i}")
                    old_sym = str(prim["size"][slot_i])
                    new_sym = str(upd.get("symbol", old_sym)).strip() or old_sym
                    if not _SAFE_BLOCK_RE.match(new_sym):
                        raise ValueError(f"Invalid symbol name {new_sym!r}")
                    if new_sym != old_sym:
                        prim["size"][slot_i] = new_sym
                        if new_sym not in data["dims"]:
                            data["dims"][new_sym] = data["dims"].get(old_sym)
                            data["guess"][new_sym] = float(data["guess"].get(old_sym, 100.0))
                    sym = new_sym
                else:
                    sym = str(upd.get("symbol", "")).strip()
                    if sym not in data["dims"]:
                        raise ValueError(f"Unknown symbol {sym!r}")

                if "value" in upd and upd["value"] is not None:
                    val = float(upd["value"])
                    if val <= 0.0:
                        raise ValueError("Dimension value must be positive")
                    data["guess"][sym] = val
                    if data["dims"].get(sym) is not None:
                        data["dims"][sym] = val
                if "locked" in upd:
                    if bool(upd["locked"]):
                        data["dims"][sym] = float(data["guess"][sym])
                    else:
                        data["dims"][sym] = None

            referenced = {
                s for p in prims.values() for s in p["size"] if isinstance(s, str)
            }
            data["dims"] = {k: v for k, v in data["dims"].items() if k in referenced}
            data["guess"] = {k: v for k, v in data["guess"].items() if k in referenced}

            new_spec = model.parse_model_spec(data)
            self._persist_spec(new_spec)
            self.latest_solve = None
        return self.project_payload()

    def link_mark(
        self,
        *,
        photo: str,
        set_name: str,
        from_id: str,
        to_id: str,
    ) -> dict[str, Any]:
        with self.lock:
            mdir = self.config.marks_dirs.get(set_name)
            fname = marks_filename(set_name, photo)
            if mdir is None or not fname:
                raise ValueError("Invalid photo or feature set")
            target = mdir / fname
            if not target.is_file():
                raise ValueError(f"No saved mark file for photo {photo!r} in set {set_name!r}")
            raw = json.loads(target.read_text(encoding="utf-8"))
            raw.setdefault("tool", "dioptrice_marker v1")
            moved = False
            for sec in ("edges", "points"):
                mapping = raw.get(sec)
                if isinstance(mapping, dict) and from_id in mapping:
                    entry = mapping.pop(from_id)
                    mapping[to_id] = entry
                    moved = True
                    break
            if not moved:
                raise ValueError(f"Feature {from_id!r} not found in marks for {photo!r}")
            write_mark_json(self.config.project_root, mdir, set_name, photo, raw)
        return {"linked": [from_id, to_id], "project": self.project_payload()}


def _render_workbench_html(config: WorkbenchConfig) -> bytes:
    tpl_path = Path(__file__).with_name("workbench.html")
    raw = tpl_path.read_text(encoding="utf-8")
    return raw.replace("/*TITLE*/", config.title).encode("utf-8")


def create_workbench_server(
    *,
    project_root: str | os.PathLike[str],
    image_dir: str | os.PathLike[str] | None = None,
    marks_paths: Sequence[str | os.PathLike[str]] = (),
    model_path: str | os.PathLike[str] | None = None,
    ref_path: str | os.PathLike[str] | None = None,
    check_specs: Sequence[CheckSpec] = (),
    skip_photos: Sequence[str] = (),
    bundle_path: str | os.PathLike[str] | None = None,
    solve_out: str | os.PathLike[str] | None = None,
    set_name: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8770,
) -> tuple[ThreadingHTTPServer, WorkbenchConfig]:
    """Create a bound local Facade-style workbench HTTP server without blocking."""
    root = Path(project_root).resolve()
    spec = model.load_model_spec(model_path) if model_path is not None else None
    ref = refobj.load_reference_object(ref_path) if ref_path is not None else None
    resolved_set = set_name or (spec.name if spec is not None else "default")

    marks_dirs = discover_mark_dirs(root, marks_paths, default_set=resolved_set)
    img_paths = discover_images(Path(image_dir).resolve()) if image_dir else {}

    specs: list[CheckSpec] = list(check_specs)
    if ref is not None:
        specs.extend(checks.checks_from_reference(ref))

    initial_solve: dict[str, Any] | None = None
    if bundle_path is not None:
        bp = Path(bundle_path)
        if bp.is_file():
            initial_solve = json.loads(bp.read_text(encoding="utf-8"))

    title = f"Dioptrice Workbench — {spec.name}" if spec is not None else "Dioptrice Workbench"
    config = WorkbenchConfig(
        project_root=root,
        title=title,
        default_set=resolved_set,
        image_paths=img_paths,
        marks_dirs=marks_dirs,
        spec=spec,
        reference=ref,
        check_specs=specs,
        skip_photos=set(skip_photos),
        model_path=Path(model_path).resolve() if model_path is not None else None,
        solve_out=Path(solve_out).resolve() if solve_out is not None else None,
    )
    state = _WorkbenchState(config, initial_solve=initial_solve)
    html_bytes = _render_workbench_html(config)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes = b"", ct: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _send_json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(200, html_bytes, "text/html; charset=utf-8")
                return
            if parsed.path in ("/studio", "/studio/") or parsed.path.startswith("/studio/"):
                rel = parsed.path[len("/studio/"):] or "index.html"
                target = (STUDIO_DIR / rel).resolve()
                ctype = _STUDIO_TYPES.get(target.suffix.lower())
                try:
                    target.relative_to(STUDIO_DIR.resolve())
                    inside = True
                except ValueError:
                    inside = False
                if not inside or ctype is None or not target.is_file():
                    self._send_json(404, {"error": "not found"})
                    return
                self._send(200, target.read_bytes(), ctype)
                return
            if parsed.path == "/api/project":
                self._send_json(200, state.project_payload())
                return
            if parsed.path == "/api/image":
                pid = qs.get("photo", [""])[0]
                img_p = state.config.image_paths.get(pid)
                if img_p is None or not img_p.is_file():
                    self._send_json(404, {"error": "image not found"})
                    return
                ct = "image/png" if img_p.suffix.lower() == ".png" else "image/jpeg"
                self._send(200, img_p.read_bytes(), ct)
                return
            if parsed.path == "/api/marks":
                pid = qs.get("photo", [""])[0]
                fset = qs.get("set", [state.config.default_set])[0]
                mdir = state.config.marks_dirs.get(fset)
                fname = marks_filename(fset, pid)
                if mdir is None or not fname:
                    self._send_json(400, {"error": "bad photo or set"})
                    return
                target = mdir / fname
                if not target.is_file():
                    self._send(404, b"{}")
                    return
                self._send(200, target.read_bytes())
                return
            if parsed.path == "/api/reproject":
                pid = qs.get("photo", [""])[0]
                self._send_json(200, state.reproject_photo(pid))
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return

            if parsed.path == "/api/marks":
                pid = str(body.get("photo", ""))
                fset = str(body.get("set") or state.config.default_set)
                data = body.get("data")
                out_dir = state.config.marks_dirs.setdefault(
                    fset, resolve_output_dir(state.config.project_root, fset)
                )
                try:
                    rel = write_mark_json(
                        state.config.project_root, out_dir, fset, pid, data
                    )
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"saved": rel})
                return

            if parsed.path == "/api/studio/solve":
                try:
                    self._send_json(200, studio_bridge.solve_studio_project(body))
                except (ValueError, KeyError, BundleError, MarkError) as exc:
                    # BridgeError and ModelError are ValueErrors; a KeyError means a malformed payload
                    self._send_json(400, {"error": f"{type(exc).__name__}: {exc}"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/solve":
                try:
                    updated = state.run_solve(
                        mode=str(body.get("mode", "auto")),
                        qualify_ids=bool(body.get("qualify_ids", False)),
                        min_views=int(body.get("min_views", 2)),
                    )
                except (ValueError, BundleError, MarkError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return
                self._send_json(200, updated)
                return

            if parsed.path == "/api/model/add_block":
                try:
                    updated = state.add_block(
                        name=str(body.get("name", "")),
                        kind=str(body.get("kind", "box")),
                        parent=body.get("parent"),
                        parent_face=str(body.get("parent_face", "f+z")),
                        self_face=str(body.get("self_face", "f-z")),
                        twist_deg=float(body.get("twist_deg", 0.0)),
                    )
                except (ValueError, ModelError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, updated)
                return

            if parsed.path == "/api/model/delete_block":
                try:
                    updated = state.delete_block(str(body.get("name", "")))
                except (ValueError, ModelError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, updated)
                return

            if parsed.path == "/api/model/update":
                try:
                    updated = state.update_block(
                        name=str(body.get("name", "")),
                        attach=body.get("attach"),
                        slot_updates=body.get("slot_updates") or (),
                    )
                except (ValueError, ModelError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, updated)
                return

            if parsed.path == "/api/marks/link":
                try:
                    res = state.link_mark(
                        photo=str(body.get("photo", "")),
                        set_name=str(body.get("set") or state.config.default_set),
                        from_id=str(body.get("from_id", "")),
                        to_id=str(body.get("to_id", "")),
                    )
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, res)
                return

            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    return server, config


def serve_workbench(
    *,
    project_root: str | os.PathLike[str],
    image_dir: str | os.PathLike[str] | None = None,
    marks_paths: Sequence[str | os.PathLike[str]] = (),
    model_path: str | os.PathLike[str] | None = None,
    ref_path: str | os.PathLike[str] | None = None,
    check_specs: Sequence[CheckSpec] = (),
    skip_photos: Sequence[str] = (),
    bundle_path: str | os.PathLike[str] | None = None,
    solve_out: str | os.PathLike[str] | None = None,
    set_name: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8770,
    open_browser: bool = True,
) -> None:
    """Start the local Facade-style workbench server and block until Ctrl-C."""
    server, config = create_workbench_server(
        project_root=project_root,
        image_dir=image_dir,
        marks_paths=marks_paths,
        model_path=model_path,
        ref_path=ref_path,
        check_specs=check_specs,
        skip_photos=skip_photos,
        bundle_path=bundle_path,
        solve_out=solve_out,
        set_name=set_name,
        host=host,
        port=port,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"Dioptrice workbench at {url} ; root {config.project_root}")
    print(f"Dioptrice Studio (new interface, demo pavilion) at {url}studio/")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
