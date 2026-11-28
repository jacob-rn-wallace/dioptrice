"""Parametric primitive models, marker feature-set generation, and 3D point fitting.

Design follows section 5.2 of the Facade thesis (see ``docs/FACADE-NOTES.md``):
blocks have scalar dimensions referencing named symbolic variables (shared
symbols enforce equality/symmetry), and are arranged in a tree by ``attach``
relations so world positions and edges depend on only a small vector of model
unknowns.

Coordinate frames:
- Primitive local frame: box centred on its local origin ``(0, 0, 0)`` with
  extents ``[-sx/2, +sx/2] x [-sy/2, +sy/2] x [-sz/2, +sz/2]`` in millimetres.
- Model root frame: local frame of the root primitive(s) (primitives without
  an ``attach`` link).
- Instance placement ``(R, t)`` maps model root frame into the target/reference
  frame via ``X_world = R @ X_model + t`` (millimetres).

Honest limits:
- Box and cylinder primitives with face-to-face ``attach`` and shared-symbol
  equality relations only so far; cones, spheres, and ``coaxial`` / ``point_on``
  relations are not implemented yet.
- Symmetric boxes leave point labels as the only way to tell opposite corners
  apart; label wording in the spec must be unambiguous.
- Dimensions unconstrained by the observed points (for example, a depth seen
  from one side only) produce a large or infinite statistical standard deviation
  and trigger a warning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
_BOX_CORNERS = tuple(
    f"c{sx}{sy}{sz}"
    for sx in ("-", "+")
    for sy in ("-", "+")
    for sz in ("-", "+")
)


class ModelError(ValueError):
    """Raised when a primitive model specification or fit request is invalid."""


@dataclass(frozen=True)
class AttachRelation:
    """Face-to-face attachment of a child primitive onto a parent primitive."""

    to: str
    parent_face: str
    self_face: str
    twist_deg: float = 0.0


@dataclass(frozen=True)
class PrimitiveSpec:
    """One named parametric primitive in a model."""

    name: str
    kind: str
    size: tuple[str | float, str | float, str | float]
    words: dict[str, tuple[str, str]] = field(default_factory=dict)
    attach: AttachRelation | None = None


@dataclass
class ModelSpec:
    """Complete parametric primitive model specification."""

    name: str
    dims: dict[str, float | None]
    guess: dict[str, float]
    primitives: dict[str, PrimitiveSpec]
    instances: list[str]
    features: list[tuple[str, str]]

    def free_symbols(self) -> list[str]:
        """Return ordered names of unknown (``None``) dimension symbols."""
        return [k for k, v in self.dims.items() if v is None]

    def initial_dims(self) -> dict[str, float]:
        """Return a concrete dimension table using fixed values and guesses."""
        out: dict[str, float] = {}
        for k, v in self.dims.items():
            if v is not None:
                out[k] = float(v)
            elif k in self.guess:
                out[k] = float(self.guess[k])
            else:
                raise ModelError(f"Free dimension {k!r} has no initial guess")
        return out


@dataclass
class ModelFitResult:
    """Result of fitting a ``ModelSpec`` to solved 3D points."""

    dims: dict[str, float]
    sd: dict[str, float]
    poses: dict[str, tuple[np.ndarray, np.ndarray]]
    rms_mm: float
    weighted_rms: float
    n_points: int
    residuals_mm: dict[str, float]
    warnings: list[str] = field(default_factory=list)


def _validate_face_name(face: str) -> None:
    if (
        len(face) != 3
        or face[0] != "f"
        or face[1] not in ("+", "-")
        or face[2] not in _AXIS_INDEX
    ):
        raise ModelError(f"Invalid face name {face!r}; expected e.g. 'f+x' or 'f-z'")


def _validate_feature_name(kind: str, feat: str) -> None:
    if kind not in ("box", "cylinder"):
        raise NotImplementedError(
            f"Primitive type {kind!r} is not implemented yet (boxes and cylinders only)"
        )
    if feat.startswith("f"):
        _validate_face_name(feat)
        return
    if kind == "box":
        if len(feat) == 4 and feat[0] == "c" and all(c in "+-" for c in feat[1:]):
            return
    elif kind == "cylinder":
        if (
            len(feat) == 5
            and feat[0] == "r"
            and feat[1] in "+-"
            and feat[2] in ("x", "y")
            and feat[3] in "+-"
            and feat[4] == "z"
        ):
            return
    raise ModelError(f"Invalid {kind} feature {feat!r}")


def parse_model_spec(data: Mapping[str, Any]) -> ModelSpec:
    """Parse an in-memory JSON-compatible dictionary into a validated ``ModelSpec``."""
    if not isinstance(data, Mapping):
        raise ModelError("Model spec must be a JSON object")
    name = str(data.get("name") or "model")
    raw_dims = data.get("dims")
    if not isinstance(raw_dims, Mapping):
        raise ModelError("Model spec must define 'dims'")
    dims: dict[str, float | None] = {
        str(k): (None if v is None else float(v)) for k, v in raw_dims.items()
    }
    raw_guess = data.get("guess") or {}
    guess: dict[str, float] = {str(k): float(v) for k, v in raw_guess.items()}

    raw_prims = data.get("primitives")
    if not isinstance(raw_prims, Mapping) or not raw_prims:
        raise ModelError("Model spec must define non-empty 'primitives'")

    primitives: dict[str, PrimitiveSpec] = {}
    for pname, pdata in raw_prims.items():
        if not isinstance(pdata, Mapping):
            raise ModelError(f"Primitive {pname!r} must be an object")
        kind = str(pdata.get("type", "box"))
        if kind not in ("box", "cylinder"):
            raise NotImplementedError(
                f"Primitive type {kind!r} on {pname!r} is not implemented yet (boxes and cylinders only)"
            )
        size_raw = pdata.get("size")
        if kind == "cylinder" and isinstance(size_raw, (list, tuple)) and len(size_raw) == 2:
            # [diameter, height] -> (diameter, diameter, height) along local (x, y, z)
            size_raw = [size_raw[0], size_raw[0], size_raw[1]]
        if not isinstance(size_raw, (list, tuple)) or len(size_raw) != 3:
            raise ModelError(f"Primitive {pname!r} ({kind}) must define 3-element 'size'")
        size: tuple[str | float, str | float, str | float] = tuple(
            s if isinstance(s, str) else float(s) for s in size_raw  # type: ignore[assignment]
        )
        for s in size:
            if isinstance(s, str) and s not in dims:
                raise ModelError(f"Primitive {pname!r} references unknown symbol {s!r}")

        words: dict[str, tuple[str, str]] = {}
        for ax, pair in (pdata.get("words") or {}).items():
            if ax not in _AXIS_INDEX or len(pair) != 2:
                raise ModelError(f"Invalid words entry {ax!r} on primitive {pname!r}")
            words[ax] = (str(pair[0]), str(pair[1]))

        attach_raw = pdata.get("attach")
        attach: AttachRelation | None = None
        if attach_raw is not None:
            _validate_face_name(str(attach_raw["parent_face"]))
            _validate_face_name(str(attach_raw["self_face"]))
            attach = AttachRelation(
                to=str(attach_raw["to"]),
                parent_face=str(attach_raw["parent_face"]),
                self_face=str(attach_raw["self_face"]),
                twist_deg=float(attach_raw.get("twist_deg", 0.0)),
            )

        primitives[str(pname)] = PrimitiveSpec(
            name=str(pname), kind=kind, size=size, words=words, attach=attach
        )

    instances = [str(i) for i in (data.get("instances") or [name])]
    features_raw = data.get("features") or []
    features: list[tuple[str, str]] = []
    for item in features_raw:
        if len(item) != 2:
            raise ModelError(f"Feature entry must be [primitive, feature], got {item!r}")
        pn, ft = str(item[0]), str(item[1])
        if pn not in primitives:
            raise ModelError(f"Feature references unknown primitive {pn!r}")
        _validate_feature_name(primitives[pn].kind, ft)
        features.append((pn, ft))

    spec = ModelSpec(
        name=name,
        dims=dims,
        guess=guess,
        primitives=primitives,
        instances=instances,
        features=features,
    )
    # Validate tree acyclicity and guesses upfront
    primitive_frames(spec, spec.initial_dims())
    return spec


def load_model_spec(source: str | os.PathLike[str] | Mapping[str, Any]) -> ModelSpec:
    """Load a ``ModelSpec`` from a JSON file path or mapping."""
    if isinstance(source, Mapping):
        return parse_model_spec(source)
    path = Path(source)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return parse_model_spec(data)


def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return a 3x3 rotation matrix mapping unit direction ``a`` to ``b``."""
    ua = np.asarray(a, dtype=float)
    ub = np.asarray(b, dtype=float)
    ua = ua / np.linalg.norm(ua)
    ub = ub / np.linalg.norm(ub)
    v = np.cross(ua, ub)
    c = float(ua @ ub)
    nv = float(np.linalg.norm(v))
    if nv < 1e-9:
        if c > 0.0:
            return np.eye(3)
        axis = np.eye(3)[int(np.argmin(np.abs(ua)))]
        perp = axis - ua * float(ua @ axis)
        perp /= np.linalg.norm(perp)
        return cv2.Rodrigues(math.pi * perp)[0]
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=float,
    )
    return np.eye(3) + vx + (vx @ vx) / (1.0 + c)


def face_vector(face: str) -> np.ndarray:
    """Return the outward unit normal of face ``f[+-][xyz]`` in primitive coordinates."""
    _validate_face_name(face)
    out = np.zeros(3, dtype=float)
    out[_AXIS_INDEX[face[2]]] = 1.0 if face[1] == "+" else -1.0
    return out


def primitive_size(spec: ModelSpec, dims: Mapping[str, float], prim_name: str) -> np.ndarray:
    """Evaluate the numeric ``(sx, sy, sz)`` dimensions of ``prim_name`` in mm."""
    prim = spec.primitives[prim_name]
    return np.asarray(
        [dims[v] if isinstance(v, str) else float(v) for v in prim.size],
        dtype=float,
    )


def primitive_frames(
    spec: ModelSpec, dims: Mapping[str, float]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute ``(R, t)`` mapping each primitive's local frame to the model root frame."""
    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    visiting: set[str] = set()

    def resolve(name: str) -> tuple[np.ndarray, np.ndarray]:
        if name in frames:
            return frames[name]
        if name in visiting:
            raise ModelError(f"Cyclic attach relation involving {name!r}")
        prim = spec.primitives.get(name)
        if prim is None:
            raise ModelError(f"Unknown primitive {name!r}")
        if prim.attach is None:
            frames[name] = (np.eye(3), np.zeros(3, dtype=float))
            return frames[name]

        visiting.add(name)
        rel = prim.attach
        Rp, tp = resolve(rel.to)
        visiting.remove(name)

        sp = primitive_size(spec, dims, rel.to)
        sc = primitive_size(spec, dims, name)
        fp = face_vector(rel.parent_face)
        fs = face_vector(rel.self_face)

        # In parent's local frame, child's self_face outward normal points along -fp
        Rl = rot_between(fs, -fp)
        twist_rad = math.radians(rel.twist_deg)
        Rt = cv2.Rodrigues(fp * twist_rad)[0]
        R_loc = Rt @ Rl
        cen_p = fp * sp / 2.0
        cen_c = R_loc @ (fs * sc / 2.0)
        t_loc = cen_p - cen_c
        frames[name] = (Rp @ R_loc, Rp @ t_loc + tp)
        return frames[name]

    for pname in spec.primitives:
        resolve(pname)
    return frames


def feature_local(
    spec: ModelSpec, dims: Mapping[str, float], prim_name: str, feat: str
) -> np.ndarray:
    """Return local 3D coordinates (mm) of feature ``feat`` on ``prim_name``."""
    s = primitive_size(spec, dims, prim_name)
    if feat.startswith("c"):
        return np.asarray(
            [(1.0 if feat[1 + i] == "+" else -1.0) * s[i] / 2.0 for i in range(3)],
            dtype=float,
        )
    if feat.startswith("r"):
        # Cylinder rim cardinal point r[+-][xy][+-]z
        r_sign = 1.0 if feat[1] == "+" else -1.0
        ax = _AXIS_INDEX[feat[2]]
        z_sign = 1.0 if feat[3] == "+" else -1.0
        out = np.zeros(3, dtype=float)
        out[ax] = r_sign * s[ax] / 2.0
        out[2] = z_sign * s[2] / 2.0
        return out
    return face_vector(feat) * s / 2.0


def _normalize_pose(
    pose: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate and normalize ``pose = (R_or_rvec, t)`` into ``(3x3 R, 3-vec t)``."""
    if pose is None:
        return None
    rot_raw = np.asarray(pose[0], dtype=float)
    t = np.asarray(pose[1], dtype=float).reshape(-1)
    if t.shape != (3,):
        raise ModelError(f"Pose translation must have 3 elements, got shape {np.asarray(pose[1]).shape}")
    if rot_raw.shape == (3, 3):
        R = rot_raw
    elif rot_raw.shape in ((3,), (3, 1), (1, 3)):
        R = cv2.Rodrigues(rot_raw.reshape(3))[0]
    else:
        raise ModelError(
            f"Pose rotation must be a (3, 3) matrix or (3,) Rodrigues vector, got shape {rot_raw.shape}"
        )
    return R, t


def model_points(
    spec: ModelSpec,
    dims: Mapping[str, float],
    pose: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Evaluate 3D coordinates (mm) for every ``(primitive, feature)`` in ``spec``.

    ``pose`` may be ``(R_3x3, t_3)`` or ``(rvec_3, t_3)``.
    """
    norm_pose = _normalize_pose(pose)
    frames = primitive_frames(spec, dims)
    out: dict[tuple[str, str], np.ndarray] = {}
    for pn, ft in spec.features:
        R, t = frames[pn]
        X = R @ feature_local(spec, dims, pn, ft) + t
        out[(pn, ft)] = X if norm_pose is None else norm_pose[0] @ X + norm_pose[1]
    return out


def model_edges(
    spec: ModelSpec,
    dims: Mapping[str, float],
    pose: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Evaluate 3D segment endpoints (mm) for box edges and cylinder meridian lines.

    ``pose`` may be ``(R_3x3, t_3)`` or ``(rvec_3, t_3)``.
    """
    norm_pose = _normalize_pose(pose)
    frames = primitive_frames(spec, dims)
    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    def xform(R: np.ndarray, t: np.ndarray, local: np.ndarray) -> np.ndarray:
        X = R @ local + t
        return X if norm_pose is None else norm_pose[0] @ X + norm_pose[1]

    for pn, prim in spec.primitives.items():
        R, t = frames[pn]
        if prim.kind == "box":
            corners = {c: xform(R, t, feature_local(spec, dims, pn, c)) for c in _BOX_CORNERS}
            for sy in ("-", "+"):
                for sz in ("-", "+"):
                    out[(pn, f"ex_{sy}{sz}")] = (corners[f"c-{sy}{sz}"], corners[f"c+{sy}{sz}"])
            for sx in ("-", "+"):
                for sz in ("-", "+"):
                    out[(pn, f"ey_{sx}{sz}")] = (corners[f"c{sx}-{sz}"], corners[f"c{sx}+{sz}"])
            for sx in ("-", "+"):
                for sy in ("-", "+"):
                    out[(pn, f"ez_{sx}{sy}")] = (corners[f"c{sx}{sy}-"], corners[f"c{sx}{sy}+"])
        elif prim.kind == "cylinder":
            for ax in ("x", "y"):
                for sg in ("-", "+"):
                    p0 = xform(R, t, feature_local(spec, dims, pn, f"r{sg}{ax}-z"))
                    p1 = xform(R, t, feature_local(spec, dims, pn, f"r{sg}{ax}+z"))
                    out[(pn, f"ez_{sg}{ax}")] = (p0, p1)
    return out


def encode_feature(feat: str) -> str:
    """Encode ``+`` and ``-`` as ``p`` and ``m`` for marker IDs."""
    return feat.replace("+", "p").replace("-", "m")


def feature_id(instance: str, prim_name: str, feat: str) -> str:
    """Format the canonical marker feature ID ``<INSTANCE>_<PRIMITIVE>_<feat>``."""
    return f"{instance}_{prim_name.upper()}_{encode_feature(feat)}"


def feature_label(spec: ModelSpec, instance: str, prim_name: str, feat: str) -> str:
    """Generate an explicit human-readable marking prompt from primitive ``words``."""
    words = spec.primitives[prim_name].words

    def word(ax: str, sign: str) -> str:
        pair = words.get(ax)
        if pair is None:
            return f"{sign}{ax}"
        return pair[1] if sign == "+" else pair[0]

    if feat.startswith("c"):
        parts = ", ".join(word(ax, feat[1 + i]) for i, ax in enumerate("xyz"))
        return (
            f"{instance} {prim_name}: the CORNER at ({parts}): "
            "click the very corner of the block"
        )
    if feat.startswith("r"):
        return (
            f"{instance} {prim_name}: the RIM point on the {word(feat[2], feat[1])} side "
            f"at the {word('z', feat[3])} end"
        )
    return (
        f"{instance} {prim_name}: the CENTRE of the face on the "
        f"{word(feat[2], feat[1])} side: click the middle of that face"
    )


def generate_marker_set(
    spec: ModelSpec, out_path: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    """Generate a marker feature-set dictionary (labels and oblique schematic) for ``spec``."""
    dims0 = spec.initial_dims()
    pts_model = model_points(spec, dims0)
    ang = np.radians([-25.0, 0.0, 35.0])
    Rv = (
        cv2.Rodrigues(np.array([ang[0], 0.0, 0.0]))[0]
        @ cv2.Rodrigues(np.array([0.0, 0.0, ang[2]]))[0]
    )
    proj_pts: dict[tuple[str, str, str], np.ndarray] = {}
    for ins in spec.instances:
        for key, xyz in pts_model.items():
            v = Rv @ xyz
            proj_pts[(ins, key[0], key[1])] = np.array([v[0], -v[2]], dtype=float)

    arr = np.asarray(list(proj_pts.values()), dtype=float)
    lo, hi = arr.min(axis=0), arr.max(axis=0)
    span_x = max(float(hi[0] - lo[0]), 1e-6)
    span_y = max(float(hi[1] - lo[1]), 1e-6)
    scale = min(110.0 / span_x, 100.0 / span_y)
    mid = 0.5 * (lo + hi)

    features: list[list[Any]] = []
    slot = 260.0 / max(len(spec.instances), 1)
    for idx, ins in enumerate(spec.instances):
        for pn, ft in spec.features:
            q = proj_pts[(ins, pn, ft)]
            x = slot * idx + slot / 2.0 + (q[0] - mid[0]) * scale * 0.9
            y = 55.0 + (q[1] - mid[1]) * scale * 0.9
            features.append(
                [
                    feature_id(ins, pn, ft),
                    f"{spec.name} ({ins})",
                    feature_label(spec, ins, pn, ft),
                    [int(round(x)), int(round(y))],
                ]
            )

    payload = {
        "title": f"{spec.name} marker (generated from the primitive model {spec.name})",
        "features": features,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
            fh.write("\n")
    return payload


def _kabsch_pose(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(R, t)`` minimizing ``sum ||R @ src[i] + t - dst[i]||^2``."""
    ma = src.mean(axis=0)
    mb = dst.mean(axis=0)
    U, _, Vt = np.linalg.svd((src - ma).T @ (dst - mb))
    det_sign = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, det_sign]) @ U.T
    t = mb - R @ ma
    return R, t


def fit_model_to_points(
    spec: ModelSpec,
    points_3d: Mapping[str, np.ndarray],
    sd_3d: Mapping[str, Sequence[float]] | None = None,
    *,
    n_starts: int = 24,
    default_sd_mm: float = 3.0,
) -> ModelFitResult:
    """Fit unknown model dimensions and instance placements to solved 3D points."""
    free = spec.free_symbols()
    dims0 = spec.initial_dims()
    keys = [
        (ins, pn, ft)
        for ins in spec.instances
        for pn, ft in spec.features
        if feature_id(ins, pn, ft) in points_3d
    ]
    if not keys:
        raise ModelError("No model feature IDs found in points_3d")

    target_arr = np.asarray([points_3d[feature_id(*k)] for k in keys], dtype=float)
    weights = np.asarray(
        [
            1.0 / np.asarray(sd_3d[feature_id(*k)], dtype=float)
            if (sd_3d and feature_id(*k) in sd_3d)
            else np.full(3, 1.0 / default_sd_mm, dtype=float)
            for k in keys
        ],
        dtype=float,
    )

    n_free = len(free)

    def unpack(vec: np.ndarray) -> tuple[dict[str, float], dict[str, tuple[np.ndarray, np.ndarray]]]:
        d = dict(dims0)
        for i, sym in enumerate(free):
            d[sym] = float(math.exp(float(vec[i])))
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for j, ins in enumerate(spec.instances):
            off = n_free + 6 * j
            R = cv2.Rodrigues(vec[off : off + 3])[0]
            t = vec[off + 3 : off + 6].copy()
            poses[ins] = (R, t)
        return d, poses

    def resid(vec: np.ndarray) -> np.ndarray:
        d, poses = unpack(vec)
        M = model_points(spec, d)
        pred = np.asarray(
            [poses[ins][0] @ M[(pn, ft)] + poses[ins][1] for ins, pn, ft in keys],
            dtype=float,
        )
        return ((pred - target_arr) * weights).ravel()

    best_sol = None
    best_cost = math.inf
    for seed_idx in range(max(n_starts, 1)):
        rng = np.random.default_rng(seed_idx)
        x_free = [
            math.log(dims0[k]) + (0.0 if seed_idx == 0 else float(rng.normal(0.0, 0.3)))
            for k in free
        ]
        d_seed = dict(dims0)
        for i, sym in enumerate(free):
            d_seed[sym] = math.exp(x_free[i])
        M_seed = model_points(spec, d_seed)

        x0 = list(x_free)
        for ins in spec.instances:
            sub = [(pn, ft) for i2, pn, ft in keys if i2 == ins]
            if len(sub) < 3:
                x0.extend([0.0] * 6)
                continue
            src = np.asarray([M_seed[k] for k in sub], dtype=float)
            dst = np.asarray(
                [points_3d[feature_id(ins, pn, ft)] for pn, ft in sub], dtype=float
            )
            R0, t0 = _kabsch_pose(src, dst)
            x0.extend(cv2.Rodrigues(R0)[0].ravel().tolist())
            x0.extend(t0.ravel().tolist())

        try:
            sol = least_squares(
                resid,
                np.asarray(x0, dtype=float),
                loss="soft_l1",
                f_scale=2.0,
                max_nfev=300,
            )
        except Exception:
            continue
        rms_w = float(math.sqrt(float(np.mean(sol.fun**2))))
        if rms_w < best_cost:
            best_cost = rms_w
            best_sol = sol

    if best_sol is None:
        raise ModelError("Nonlinear point fit failed across all starting seeds")

    dims_fit, poses_fit = unpack(best_sol.x)
    M_fit = model_points(spec, dims_fit)
    res_mm: dict[str, float] = {}
    sq_mm: list[float] = []
    for ins, pn, ft in keys:
        fid = feature_id(ins, pn, ft)
        pred = poses_fit[ins][0] @ M_fit[(pn, ft)] + poses_fit[ins][1]
        err = float(np.linalg.norm(pred - points_3d[fid]))
        res_mm[fid] = err
        sq_mm.append(err * err)

    J = best_sol.jac
    dof = max(len(best_sol.fun) - len(best_sol.x), 1)
    s2 = 2.0 * best_sol.cost / dof
    sd_out: dict[str, float] = {}
    warnings: list[str] = []
    for i, sym in enumerate(free):
        col = J[:, i]
        col_norm = float(np.linalg.norm(col))
        if J.shape[1] > 1:
            other_cols = np.delete(J, i, axis=1)
            coeff, _, _, _ = np.linalg.lstsq(other_cols, col, rcond=None)
            perp_norm = float(np.linalg.norm(col - other_cols @ coeff))
        else:
            perp_norm = col_norm

        if col_norm < 1e-8 or perp_norm <= 1e-6 * max(col_norm, 1.0):
            sd_out[sym] = math.inf
            warnings.append(f"Dimension {sym!r} is NOT determined by the observed points.")
        else:
            # 1 / perp_norm^2 equals (J^T J)^-1[i, i] for full-rank columns
            sd_val = float(dims_fit[sym] * math.sqrt(s2) / perp_norm)
            sd_out[sym] = sd_val
            if sd_val / max(dims_fit[sym], 1e-9) > 0.25:
                warnings.append(
                    f"Dimension {sym!r} is weakly constrained (sd {sd_val:.1f} vs {dims_fit[sym]:.1f} mm)."
                )

    return ModelFitResult(
        dims=dims_fit,
        sd=sd_out,
        poses=poses_fit,
        rms_mm=float(math.sqrt(float(np.mean(sq_mm)))),
        weighted_rms=best_cost,
        n_points=len(keys),
        residuals_mm=res_mm,
        warnings=warnings,
    )
