"""Parametric primitive models, marker feature-set generation, and 3D point fitting.

Design follows section 5.2 of the Facade thesis (see ``docs/FACADE-NOTES.md``):
blocks have scalar dimensions referencing named symbolic variables (shared
symbols enforce equality/symmetry), and are arranged in a tree by ``attach``
relations so world positions and edges depend on only a small vector of model
unknowns.

Primitives: ``box``, ``cylinder`` (axis along local z), ``wedge`` (gable
prism, ridge along local x), ``pyramid``, ``bay`` (six-sided plan prism) and
``dome`` (a HALF SPHERE, flat base down). The dome has no edges: it is observed
through its horizon (limb), the outline where the surface curves out of view,
marked as several points on one polyline (see ``model_limbs``).

Relations (a primitive has at most one):
- ``attach``: face-to-face contact (a box or cylinder face onto a parent face).
- ``place``: Facade's bounding-box relation (thesis 5.2). Per axis, a bound of
  the child (MIN, CTR or MAX of its extent) is set equal to a bound of the
  parent, plus an optional offset (mm, a number or a symbol); an axis without
  bounds is simply translated by its offset from the parent's centre. Offsets
  given as free symbols are solved like any other dimension.

Coordinate frames:
- Primitive local frame: the primitive's bounding box is centred on the local
  origin ``(0, 0, 0)`` with extents ``[-sx/2, +sx/2] x [-sy/2, +sy/2] x
  [-sz/2, +sz/2]`` in millimetres (``primitive_size`` returns ``(sx, sy, sz)``
  for every kind). Wedge, pyramid, bay and dome stand on their ``-y`` face.
- Model root frame: local frame of the root primitive(s) (primitives without
  an ``attach`` or ``place`` link).
- Instance placement ``(R, t)`` maps model root frame into the target/reference
  frame via ``X_world = R @ X_model + t`` (millimetres).

Honest limits:
- ``place`` is axis-aligned with its parent (no twirl or free rotation yet).
- Cones, full spheres, ``coaxial`` and ``point_on`` relations are not
  implemented yet.
- A dome is a hemisphere only: the horizon points must lie on the curved
  surface, not on the flat base rim; ``dome_limb_valid`` flags those that do not.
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
import re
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
class AxisPlace:
    """One axis of a ``PlaceRelation``.

    ``self_bound`` and ``parent_bound`` are both ``None`` (axis only translated
    by ``offset`` from the parent's centre) or both one of MIN, CTR, MAX.
    ``offset`` is millimetres: a number or a dimension symbol name.
    """

    self_bound: str | None = None
    parent_bound: str | None = None
    offset: str | float = 0.0


@dataclass(frozen=True)
class PlaceRelation:
    """Facade bounding-box relation of a child primitive to a parent primitive."""

    to: str
    axes: dict[str, AxisPlace] = field(default_factory=dict)
    rotated_bbox: bool = False


@dataclass(frozen=True)
class AngleSpec:
    """An angle symbol in degrees: fixed (``value``) or free (``value is None``).

    A free angle starts at ``guess``, is bounded to ``[lo, hi]`` and may carry a Gaussian
    prior of ``prior_sd`` degrees centred on ``guess``. Angles are fitted linearly (lengths
    are fitted in log space), so zero and negative angles are fine.
    """

    value: float | None = None
    guess: float = 0.0
    lo: float = -180.0
    hi: float = 180.0
    prior_sd: float | None = None


@dataclass(frozen=True)
class KnownSize:
    """A stated size of a dimension symbol, with its tolerance and source.

    ``role="anchor"``: the symbol is fixed at ``value`` and sets the scale (it is no longer
    solved). ``role="check"``: the symbol is solved from the photographs and compared with
    ``value`` afterwards; it never enters the fit. One symbol cannot be both, so a size is never
    used to anchor and to check at once.
    """

    value: float
    tol: float
    source: str
    role: str


@dataclass(frozen=True)
class RotateRelation:
    """Single-axis rotation of a primitive about one of its own axes (Facade's twirl).

    Applied after ``attach`` / ``place``: the primitive turns by ``angle`` (degrees, a number
    or an angle symbol) about its local ``axis`` through ``pivot``: ``"centre"`` (its
    bounding-box centre) or a face name such as ``"f-y"`` (a hinge on that face). Primitives
    attached to or placed on a rotated primitive follow it, but a ``place`` relation uses
    its parent's unrotated local extents.
    """

    axis: str
    angle: str | float
    pivot: str = "centre"


@dataclass(frozen=True)
class PrimitiveSpec:
    """One named parametric primitive in a model.

    ``size`` is the 3-element extent for box, cylinder, wedge and pyramid and
    is empty for bay and dome, which use ``params`` (bay: x0, z0, x1, z1, y;
    dome: radius).
    """

    name: str
    kind: str
    size: tuple[str | float, ...]
    words: dict[str, tuple[str, str]] = field(default_factory=dict)
    attach: AttachRelation | None = None
    params: dict[str, str | float] = field(default_factory=dict)
    place: PlaceRelation | None = None
    rotate: RotateRelation | None = None


@dataclass
class ModelSpec:
    """Complete parametric primitive model specification."""

    name: str
    dims: dict[str, float | None]
    guess: dict[str, float]
    primitives: dict[str, PrimitiveSpec]
    instances: list[str]
    features: list[tuple[str, str]]
    angles: dict[str, AngleSpec] = field(default_factory=dict)
    known: dict[str, KnownSize] = field(default_factory=dict)

    def free_angles(self) -> list[str]:
        """Ordered names of unknown angle symbols (degrees)."""
        return [k for k, v in self.angles.items() if v.value is None]

    def angle_defaults(self) -> dict[str, float]:
        """Fixed angle values, and the guess of every free angle (degrees)."""
        return {k: (v.guess if v.value is None else float(v.value)) for k, v in self.angles.items()}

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


_KINDS = ("box", "cylinder", "wedge", "pyramid", "bay", "dome", "cone")
_PARAM_KINDS: dict[str, tuple[str, ...]] = {
    "bay": ("x0", "z0", "x1", "z1", "y"),
    "dome": ("radius",),
    "cone": ("radius", "top_radius", "height"),  # frustum; top_radius 0 is a full cone
}
_UPRIGHT_CYLINDER_PARAMS = ("radius", "height")  # a cylinder given ``params`` stands on its -y face
_BOUNDS = ("MIN", "CTR", "MAX")
LIMB_FEATURE = "limb"
# A cylinder or cone is observed by its two straight silhouette sides (the edges seen at its left and
# right, not the end rims): two edge marks per photograph, in either order.
SIDE_FEATURES = ("side1", "side2")
# A point on the circular edge (rim) of the +y (top) or -y (bottom) end face of a cylinder or cone. Which point
# of the rim does not matter: it is scored by its distance to the end face's projected circle.
RIM_FEATURES = ("rim+y", "rim-y")
# A cylinder or cone is marked with six features: the two silhouette edges (SIDE_FEATURES), the centres of
# the two end faces (the point features f+y and f-y, added automatically) and one rim point on each end.
# A cone's pointed end has neither a centre nor a rim to mark: the two silhouette edges meet at its tip.
ROUND_END_FACES = ("f+y", "f-y")

# Named vertices (local frame) and edges (vertex index pairs) of the faceted
# kinds. Edge keys are ``e<k>`` with k the position in the edge table.
_VERTEX_NAMES: dict[str, tuple[str, ...]] = {
    "wedge": ("c---", "c+--", "c+-+", "c--+", "k-", "k+"),
    "pyramid": ("c---", "c+--", "c+-+", "c--+", "apex"),
    "bay": tuple(f"p{i}" for i in range(6)) + tuple(f"q{i}" for i in range(6)),
}
_EDGE_TABLE: dict[str, tuple[tuple[int, int], ...]] = {
    "wedge": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (0, 4), (3, 4), (1, 5), (2, 5)),
    "pyramid": ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
    "bay": tuple((i, (i + 1) % 6) for i in range(6))
    + tuple((6 + i, 6 + (i + 1) % 6) for i in range(6))
    + tuple((i, 6 + i) for i in range(6)),
}
_FACE_TABLE: dict[str, tuple[tuple[int, ...], ...]] = {
    "wedge": ((0, 3, 2, 1), (0, 1, 5, 4), (3, 4, 5, 2), (0, 4, 3), (1, 2, 5)),
    "pyramid": ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
    "bay": ((5, 4, 3, 2, 1, 0), (6, 7, 8, 9, 10, 11))
    + tuple((i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)),
}


def _validate_feature_name(kind: str, feat: str) -> None:
    if kind not in _KINDS:
        raise NotImplementedError(
            f"Primitive type {kind!r} is not implemented yet (implemented: {', '.join(_KINDS)})"
        )
    if feat.startswith("f"):
        _validate_face_name(feat)
        return
    if kind in _VERTEX_NAMES:
        if feat in _VERTEX_NAMES[kind]:
            return
    elif kind == "dome":
        if feat == "apex":
            return
    elif kind == "box":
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
    known: dict[str, KnownSize] = {}
    for kname, kd in (data.get("known") or {}).items():
        kname = str(kname)
        if kname not in dims:
            raise ModelError(f"'known' names unknown dimension {kname!r}")
        if not isinstance(kd, Mapping) or "value" not in kd:
            raise ModelError(f"'known' entry {kname!r} needs a 'value'")
        role = str(kd.get("role", "anchor"))
        if role not in ("anchor", "check"):
            raise ModelError(f"'known' entry {kname!r}: role must be 'anchor' or 'check'")
        val, tol = float(kd["value"]), float(kd.get("tol", 0.0))
        if val <= 0.0 or tol < 0.0:
            raise ModelError(f"'known' entry {kname!r}: value must be positive and tol not negative")
        if role == "anchor":
            if dims[kname] is not None and abs(dims[kname] - val) > 1e-9 * max(1.0, val):
                raise ModelError(f"{kname!r} is anchored at {val:g} but 'dims' fixes it at {dims[kname]:g}")
            dims[kname] = val
        elif dims[kname] is not None:
            raise ModelError(
                f"{kname!r} is fixed in 'dims', so it cannot also be a held-out check "
                "(a size is never used to anchor and to check)"
            )
        known[kname] = KnownSize(val, tol, str(kd.get("source", "stated")), role)

    raw_guess = data.get("guess") or {}
    guess: dict[str, float] = {str(k): float(v) for k, v in raw_guess.items()}

    angles: dict[str, AngleSpec] = {}
    for aname, a in (data.get("angles") or {}).items():
        aname = str(aname)
        if aname in dims:
            raise ModelError(f"Angle {aname!r} has the same name as a dimension")
        if isinstance(a, (int, float)):
            angles[aname] = AngleSpec(value=float(a))
        elif isinstance(a, Mapping):
            if a.get("value") is not None:
                angles[aname] = AngleSpec(value=float(a["value"]))
            else:
                lo, hi = float(a.get("min", -180.0)), float(a.get("max", 180.0))
                g = float(a.get("guess", 0.0))
                if not (lo < hi and lo <= g <= hi):
                    raise ModelError(f"Angle {aname!r}: need min < max and min <= guess <= max")
                sd = a.get("prior_sd")
                if sd is not None and float(sd) <= 0.0:
                    raise ModelError(f"Angle {aname!r}: prior_sd must be positive")
                angles[aname] = AngleSpec(None, g, lo, hi, None if sd is None else float(sd))
        else:
            raise ModelError(f"Angle {aname!r} must be a number or an object")

    raw_prims = data.get("primitives")
    if not isinstance(raw_prims, Mapping) or not raw_prims:
        raise ModelError("Model spec must define non-empty 'primitives'")

    primitives: dict[str, PrimitiveSpec] = {}
    for pname, pdata in raw_prims.items():
        if not isinstance(pdata, Mapping):
            raise ModelError(f"Primitive {pname!r} must be an object")
        kind = str(pdata.get("type", "box"))
        if kind not in _KINDS:
            raise NotImplementedError(
                f"Primitive type {kind!r} on {pname!r} is not implemented yet "
                f"(implemented: {', '.join(_KINDS)})"
            )

        def _sym_or_num(v: Any, what: str) -> str | float:
            if isinstance(v, str):
                if _symbol_name(v) not in dims:
                    raise ModelError(f"Primitive {pname!r} references unknown symbol {v!r} ({what})")
                return v
            return float(v)

        size: tuple[str | float, ...] = ()
        params: dict[str, str | float] = {}
        upright_cyl = kind == "cylinder" and "params" in pdata
        if kind in _PARAM_KINDS or upright_cyl:
            raw_params = pdata.get("params")
            need = _PARAM_KINDS[kind] if kind in _PARAM_KINDS else _UPRIGHT_CYLINDER_PARAMS
            if not isinstance(raw_params, Mapping) or set(raw_params) != set(need):
                raise ModelError(
                    f"Primitive {pname!r} ({kind}) must define 'params' with exactly {list(need)}"
                )
            params = {k: _sym_or_num(raw_params[k], k) for k in need}
        else:
            size_raw = pdata.get("size")
            if kind == "cylinder" and isinstance(size_raw, (list, tuple)) and len(size_raw) == 2:
                # [diameter, height] -> (diameter, diameter, height) along local (x, y, z)
                size_raw = [size_raw[0], size_raw[0], size_raw[1]]
            if not isinstance(size_raw, (list, tuple)) or len(size_raw) != 3:
                raise ModelError(f"Primitive {pname!r} ({kind}) must define 3-element 'size'")
            size = tuple(_sym_or_num(s, "size") for s in size_raw)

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

        rotate: RotateRelation | None = None
        rot_raw = pdata.get("rotate")
        if rot_raw is not None:
            if not isinstance(rot_raw, Mapping) or rot_raw.get("axis") not in _AXIS_INDEX or "angle" not in rot_raw:
                raise ModelError(f"'rotate' on {pname!r} needs 'axis' (x, y or z) and 'angle'")
            ang = rot_raw["angle"]
            if isinstance(ang, str):
                if ang not in angles:
                    raise ModelError(f"'rotate' on {pname!r} references unknown angle {ang!r}")
            else:
                ang = float(ang)
            pivot = str(rot_raw.get("pivot", "centre"))
            if pivot != "centre":
                _validate_face_name(pivot)
            rotate = RotateRelation(axis=str(rot_raw["axis"]), angle=ang, pivot=pivot)

        place: PlaceRelation | None = None
        place_raw = pdata.get("place")
        if place_raw is not None:
            if attach is not None:
                raise ModelError(f"Primitive {pname!r} has both 'attach' and 'place'")
            if not isinstance(place_raw, Mapping) or "to" not in place_raw:
                raise ModelError(f"'place' on {pname!r} must be an object with 'to'")
            axes: dict[str, AxisPlace] = {}
            for ax in "xyz":
                a = place_raw.get(ax)
                if a is None:
                    continue
                if isinstance(a, (list, tuple)):  # shorthand [self_bound, parent_bound]
                    a = {"self": a[0], "parent": a[1]}
                if not isinstance(a, Mapping):
                    raise ModelError(f"'place' axis {ax!r} on {pname!r} must be an object or pair")
                sb, pb = a.get("self"), a.get("parent")
                if (sb is None) != (pb is None):
                    raise ModelError(
                        f"'place' axis {ax!r} on {pname!r}: give both 'self' and 'parent' or neither"
                    )
                for b in (sb, pb):
                    if b is not None and b not in _BOUNDS:
                        raise ModelError(f"Bound {b!r} on {pname!r} must be one of {_BOUNDS}")
                axes[ax] = AxisPlace(
                    self_bound=None if sb is None else str(sb),
                    parent_bound=None if pb is None else str(pb),
                    offset=_sym_or_num(a.get("offset", 0.0), "offset"),
                )
            rotated_bbox = bool(place_raw.get("rotated_bbox", False))
            if rotated_bbox:
                if rotate is None:
                    raise ModelError(f"'place' on {pname!r}: rotated_bbox needs a 'rotate' on the same primitive")
                if kind not in ("box", "wedge", "pyramid") and not (kind in ("cylinder", "cone") and params):
                    raise ModelError(
                        f"'place' on {pname!r}: rotated_bbox is implemented for box, wedge, pyramid, "
                        f"cylinder and cone (not {kind!r})"
                    )
            place = PlaceRelation(to=str(place_raw["to"]), axes=axes, rotated_bbox=rotated_bbox)

        primitives[str(pname)] = PrimitiveSpec(
            name=str(pname),
            kind=kind,
            size=size,
            words=words,
            attach=attach,
            params=params,
            place=place,
            rotate=rotate,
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
        if is_round_upright(primitives[pn]) and not ft.startswith("f"):
            raise ModelError(
                f"{pn!r} ({primitives[pn].kind}): only face-centre features f[+-][xyz] exist; "
                "its outline is observed through horizon points"
            )
        features.append((pn, ft))

    def fixed_zero(v: Any) -> bool:
        if isinstance(v, str):
            m = _SCALED.match(v)
            name = m.group(2) if m else v
            return dims.get(name) is not None and float(dims[name]) == 0.0
        return float(v) == 0.0

    for pn, prim in primitives.items():
        if not is_round_upright(prim):
            continue
        # The centres of a cylinder's or cone's two end faces are features. A cone's pointed end is not: its two
        # silhouette edges meet at the tip, so marking it as well would add nothing.
        tip = {"f+y": fixed_zero(prim.params.get("top_radius", prim.params["radius"])),
               "f-y": fixed_zero(prim.params["radius"])}
        for ft in ROUND_END_FACES:
            if not tip[ft] and (pn, ft) not in features:
                features.append((pn, ft))

    spec = ModelSpec(
        name=name,
        dims=dims,
        guess=guess,
        primitives=primitives,
        instances=instances,
        features=features,
        angles=angles,
        known=known,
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


_SCALED = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*\*\s*([A-Za-z_]\w*)\s*$")


def _symbol_name(v: str) -> str:
    """Dimension symbol referenced by ``v``: ``"w"`` or a scaled form such as ``"2*w"``."""
    m = _SCALED.match(v)
    return m.group(2) if m else v


def _num(dims: Mapping[str, float], v: str | float) -> float:
    """Numeric value of a size: a number, a symbol name, or ``"k*symbol"`` (k a number)."""
    if isinstance(v, str):
        m = _SCALED.match(v)
        return float(m.group(1)) * float(dims[m.group(2)]) if m else float(dims[v])
    return float(v)


def primitive_params(
    spec: ModelSpec, dims: Mapping[str, float], prim_name: str
) -> dict[str, float]:
    """Evaluate the numeric ``params`` of a bay or dome primitive (empty for other kinds)."""
    prim = spec.primitives[prim_name]
    return {k: _num(dims, v) for k, v in prim.params.items()}


def primitive_size(spec: ModelSpec, dims: Mapping[str, float], prim_name: str) -> np.ndarray:
    """Evaluate the bounding-box extents ``(sx, sy, sz)`` of ``prim_name`` in mm.

    For a bay the extents are ``(2 max(x0, x1), y, z0 + z1)``; for a dome of
    radius ``r`` they are ``(2 r, r, 2 r)`` (a half sphere standing on its
    ``-y`` face). Other kinds return their ``size``.
    """
    prim = spec.primitives[prim_name]
    if prim.kind == "bay":
        p = primitive_params(spec, dims, prim_name)
        return np.array([2.0 * max(p["x0"], p["x1"]), p["y"], p["z0"] + p["z1"]], dtype=float)
    if prim.kind == "dome":
        r = primitive_params(spec, dims, prim_name)["radius"]
        return np.array([2.0 * r, r, 2.0 * r], dtype=float)
    if is_round_upright(prim):
        p = primitive_params(spec, dims, prim_name)
        r = max(p["radius"], p.get("top_radius", 0.0))
        return np.array([2.0 * r, p["height"], 2.0 * r], dtype=float)
    return np.asarray([_num(dims, v) for v in prim.size], dtype=float)


def is_round_upright(prim: PrimitiveSpec) -> bool:
    """True for a cone or a cylinder given ``params``: round solids that stand on their -y face."""
    return prim.kind == "cone" or (prim.kind == "cylinder" and bool(prim.params))


def _bound(extent: float, which: str) -> float:
    """Position of MIN / CTR / MAX of a centred extent."""
    return -0.5 * extent if which == "MIN" else (0.5 * extent if which == "MAX" else 0.0)


def _rotation_of(
    spec: ModelSpec, dims: Mapping[str, float], name: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(R_theta, pivot)`` of a primitive's own ``rotate`` in its local frame, or ``None``."""
    rel = spec.primitives[name].rotate
    if rel is None:
        return None
    ang = rel.angle
    deg = (float(dims[ang]) if ang in dims else spec.angle_defaults()[ang]) if isinstance(ang, str) else float(ang)
    axis = np.zeros(3, dtype=float)
    axis[_AXIS_INDEX[rel.axis]] = 1.0
    Rth = cv2.Rodrigues(axis * math.radians(deg))[0]
    piv = np.zeros(3, dtype=float)
    if rel.pivot != "centre":
        piv = face_vector(rel.pivot) * primitive_size(spec, dims, name) / 2.0
    return Rth, piv


def rotated_extent(
    spec: ModelSpec, dims: Mapping[str, float], name: str, Rth: np.ndarray, piv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned bounds ``(lo, hi)`` of a primitive turned by ``Rth`` about ``piv``.

    In the primitive's own centred frame, before it is placed. Exact for boxes, wedges and
    pyramids (their vertices) and for upright round solids (their end circles). Not
    implemented for bays and domes.
    """
    prim = spec.primitives[name]
    if is_round_upright(prim):
        p = primitive_params(spec, dims, name)
        r0, r1, h = p["radius"], p.get("top_radius", p["radius"]), p["height"]
        n = Rth @ np.array([0.0, 1.0, 0.0])
        e = np.sqrt(np.clip(1.0 - n * n, 0.0, 1.0))  # half extent of a unit circle along each axis
        cb = Rth @ (np.array([0.0, -0.5 * h, 0.0]) - piv) + piv
        ct = Rth @ (np.array([0.0, 0.5 * h, 0.0]) - piv) + piv
        return np.minimum(cb - r0 * e, ct - r1 * e), np.maximum(cb + r0 * e, ct + r1 * e)
    if prim.kind == "box":
        h = primitive_size(spec, dims, name) / 2.0
        verts = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    elif prim.kind in ("wedge", "pyramid"):
        verts = np.vstack(primitive_faces(spec, dims, name))
    else:
        raise ModelError(f"rotated_bbox is not implemented for {prim.kind!r} ({name!r})")
    q = (verts - piv) @ Rth.T + piv
    return q.min(axis=0), q.max(axis=0)


def primitive_frames(
    spec: ModelSpec, dims: Mapping[str, float]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute ``(R, t)`` mapping each primitive's local frame to the model root frame."""
    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    visiting: set[str] = set()

    def finish(name: str, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply the primitive's own ``rotate`` (if any) and store its frame."""
        rot = _rotation_of(spec, dims, name)
        if rot is not None:
            Rth, piv = rot
            t = t + R @ (piv - Rth @ piv)
            R = R @ Rth
        frames[name] = (R, t)
        return frames[name]

    def resolve(name: str) -> tuple[np.ndarray, np.ndarray]:
        if name in frames:
            return frames[name]
        if name in visiting:
            raise ModelError(f"Cyclic attach relation involving {name!r}")
        prim = spec.primitives.get(name)
        if prim is None:
            raise ModelError(f"Unknown primitive {name!r}")
        if prim.place is not None:
            visiting.add(name)
            Rp, tp = resolve(prim.place.to)
            visiting.remove(name)
            sp = primitive_size(spec, dims, prim.place.to)
            sc = primitive_size(spec, dims, name)
            t_loc = np.zeros(3, dtype=float)
            lo = hi = None
            if prim.place.rotated_bbox:  # bounds of the turned shape (the Studio's twirl)
                Rth, piv = _rotation_of(spec, dims, name)
                lo, hi = rotated_extent(spec, dims, name, Rth, piv)
            for i, ax in enumerate("xyz"):
                a = prim.place.axes.get(ax)
                if a is None:
                    continue
                off = _num(dims, a.offset)
                if a.self_bound is not None and a.parent_bound is not None:
                    if lo is not None:
                        sb = {"MIN": lo[i], "MAX": hi[i], "CTR": 0.5 * (lo[i] + hi[i])}[a.self_bound]
                    else:
                        sb = _bound(sc[i], a.self_bound)
                    t_loc[i] = _bound(sp[i], a.parent_bound) - sb + off
                else:
                    t_loc[i] = off
            return finish(name, Rp, Rp @ t_loc + tp)
        if prim.attach is None:
            return finish(name, np.eye(3), np.zeros(3, dtype=float))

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
        return finish(name, Rp @ R_loc, Rp @ t_loc + tp)

    for pname in spec.primitives:
        resolve(pname)
    return frames


def feature_local(
    spec: ModelSpec, dims: Mapping[str, float], prim_name: str, feat: str
) -> np.ndarray:
    """Return local 3D coordinates (mm) of feature ``feat`` on ``prim_name``."""
    s = primitive_size(spec, dims, prim_name)
    kind = spec.primitives[prim_name].kind
    if kind == "bay" and feat[0] in "pq" and feat[1:].isdigit():
        p = primitive_params(spec, dims, prim_name)
        zf = p["z0"] + p["z1"]
        plan = (
            (-p["x0"], 0.0),
            (p["x0"], 0.0),
            (p["x0"], p["z0"]),
            (p["x1"], zf),
            (-p["x1"], zf),
            (-p["x0"], p["z0"]),
        )
        x, zq = plan[int(feat[1:])]
        return np.array([x, (-0.5 if feat[0] == "p" else 0.5) * p["y"], zq - 0.5 * zf], dtype=float)
    if kind in ("wedge", "pyramid") and feat in ("k-", "k+", "apex"):
        x = 0.0 if feat == "apex" else (-0.5 * s[0] if feat == "k-" else 0.5 * s[0])
        return np.array([x, 0.5 * s[1], 0.0], dtype=float)
    if kind == "dome" and feat == "apex":
        return np.array([0.0, 0.5 * s[1], 0.0], dtype=float)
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
        elif prim.kind == "cylinder" and not prim.params:
            for ax in ("x", "y"):
                for sg in ("-", "+"):
                    p0 = xform(R, t, feature_local(spec, dims, pn, f"r{sg}{ax}-z"))
                    p1 = xform(R, t, feature_local(spec, dims, pn, f"r{sg}{ax}+z"))
                    out[(pn, f"ez_{sg}{ax}")] = (p0, p1)
        elif prim.kind in _EDGE_TABLE:
            names = _VERTEX_NAMES[prim.kind]
            verts = [xform(R, t, feature_local(spec, dims, pn, nm)) for nm in names]
            for k, (i, j) in enumerate(_EDGE_TABLE[prim.kind]):
                out[(pn, f"e{k}")] = (verts[i], verts[j])
    return out


def primitive_faces(
    spec: ModelSpec, dims: Mapping[str, float], prim_name: str, *, dome_segments: int = 24,
    dome_rings: int = 6,
) -> list[np.ndarray]:
    """Return the faces of a wedge, pyramid, bay or dome as ``(n, 3)`` arrays in the local frame.

    Intended for display and export; box and cylinder faces are built by the
    callers that need them. Dome faces are a tessellation of the half sphere for
    drawing only (the model itself treats the dome as a true sphere).
    """
    prim = spec.primitives[prim_name]
    kind = prim.kind
    if is_round_upright(prim):
        p = primitive_params(spec, dims, prim_name)
        r0, r1, h = p["radius"], p.get("top_radius", p["radius"]), p["height"]
        th = np.linspace(0.0, 2.0 * math.pi, dome_segments, endpoint=False)
        bot = np.array([[r0 * math.cos(t), -0.5 * h, r0 * math.sin(t)] for t in th])
        top = np.array([[r1 * math.cos(t), 0.5 * h, r1 * math.sin(t)] for t in th])
        n = dome_segments
        out: list[np.ndarray] = [bot[::-1]]
        if r1 > 1e-12:
            out.append(top)
        for i in range(n):
            j = (i + 1) % n
            quad = np.array([bot[i], bot[j], top[j], top[i]])
            out.append(quad if r1 > 1e-12 else np.array([bot[i], bot[j], top[0]]))
        return out
    if kind in _FACE_TABLE:
        verts = np.array(
            [feature_local(spec, dims, prim_name, nm) for nm in _VERTEX_NAMES[kind]], dtype=float
        )
        return [verts[list(f)] for f in _FACE_TABLE[kind]]
    if kind == "dome":
        r = primitive_params(spec, dims, prim_name)["radius"]
        c = np.array([0.0, -0.5 * r, 0.0])
        faces: list[np.ndarray] = []
        th = np.linspace(0.0, 2.0 * math.pi, dome_segments, endpoint=False)
        phi = np.linspace(0.0, 0.5 * math.pi, dome_rings + 1)

        def pt(ph: float, t: float) -> np.ndarray:
            return c + r * np.array([math.cos(ph) * math.cos(t), math.sin(ph), math.cos(ph) * math.sin(t)])

        for ri in range(dome_rings):
            for si in range(dome_segments):
                t0, t1 = th[si], th[(si + 1) % dome_segments]
                faces.append(np.array([pt(phi[ri], t0), pt(phi[ri], t1), pt(phi[ri + 1], t1), pt(phi[ri + 1], t0)]))
        faces.append(np.array([pt(0.0, t) for t in th[::-1]]))
        return faces
    return []


def dome_sphere(
    spec: ModelSpec,
    dims: Mapping[str, float],
    prim_name: str,
    frames: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return ``(centre, radius, up)`` of a dome's sphere in the model root frame (mm).

    The hemisphere is the part of the sphere on the ``up`` side of the plane
    through ``centre`` (the flat base).
    """
    if spec.primitives[prim_name].kind != "dome":
        raise ModelError(f"{prim_name!r} is not a dome")
    fr = frames if frames is not None else primitive_frames(spec, dims)
    R, t = fr[prim_name]
    r = primitive_params(spec, dims, prim_name)["radius"]
    return R @ np.array([0.0, -0.5 * r, 0.0]) + t, r, R @ np.array([0.0, 1.0, 0.0])


def model_limbs(
    spec: ModelSpec,
    dims: Mapping[str, float],
    pose: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[tuple[str, str], tuple[np.ndarray, float, np.ndarray]]:
    """Evaluate ``(centre, radius, up)`` (mm) for every dome, keyed ``(primitive, "limb")``.

    A dome's observable outline is its horizon, the limb of the sphere seen from
    each camera. ``pose`` may be ``(R_3x3, t_3)`` or ``(rvec_3, t_3)``.
    """
    norm_pose = _normalize_pose(pose)
    frames = primitive_frames(spec, dims)
    out: dict[tuple[str, str], tuple[np.ndarray, float, np.ndarray]] = {}
    for pn, prim in spec.primitives.items():
        if prim.kind != "dome":
            continue
        c, r, up = dome_sphere(spec, dims, pn, frames)
        if norm_pose is not None:
            c = norm_pose[0] @ c + norm_pose[1]
            up = norm_pose[0] @ up
        out[(pn, LIMB_FEATURE)] = (c, r, up)
    return out


def dome_horizon_runs(
    cam_centre: np.ndarray,
    centre: np.ndarray,
    radius: float,
    up: np.ndarray,
    *,
    n: int = 120,
) -> list[np.ndarray]:
    """3D points of the hemisphere's horizon as seen from ``cam_centre``, as polyline runs.

    The horizon of a sphere is a circle; only the part on the ``up`` side of the
    base plane belongs to the dome, which can split the circle into one or two
    runs. Returns an empty list when the camera is inside the sphere.
    """
    v = np.asarray(cam_centre, dtype=float) - centre
    D = float(np.linalg.norm(v))
    if D <= radius * 1.001:
        return []
    w = v / D
    p0 = centre + w * radius * radius / D
    rho = radius * math.sqrt(1.0 - radius * radius / (D * D))
    a = np.cross(w, [0.0, 0.0, 1.0] if abs(w[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(w, a)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = np.array([p0 + rho * (math.cos(t) * a + math.sin(t) * b) for t in th])
    ok = ((ring - centre) @ up) >= 0.0
    if ok.all():
        return [np.vstack([ring, ring[:1]])]
    if not ok.any():
        return []
    start = int(np.argmax(~ok))  # rotate so the ring begins at a hidden sample
    ring, ok = np.roll(ring, -start, axis=0), np.roll(ok, -start)
    runs: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    for p, good in zip(ring, ok):
        if good:
            cur.append(p)
        elif cur:
            runs.append(np.array(cur))
            cur = []
    if cur:
        runs.append(np.array(cur))
    return runs


def model_round_limbs(
    spec: ModelSpec,
    dims: Mapping[str, float],
    pose: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Outline data of every upright cylinder and cone, keyed ``(primitive, "limb")``.

    Each value has ``centre`` (bounding-box centre, mm), ``up`` (unit axis), ``height``,
    ``r0`` (bottom radius) and ``r1`` (top radius). The solid is the convex hull of the
    bottom circle (at ``centre - up * height / 2``) and the top circle; its silhouette in
    an image is the hull of the two projected circles.
    """
    norm_pose = _normalize_pose(pose)
    frames = primitive_frames(spec, dims)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for pn, prim in spec.primitives.items():
        if not is_round_upright(prim):
            continue
        p = primitive_params(spec, dims, pn)
        R, t = frames[pn]
        c, up = t.copy(), R @ np.array([0.0, 1.0, 0.0])
        if norm_pose is not None:
            c = norm_pose[0] @ c + norm_pose[1]
            up = norm_pose[0] @ up
        out[(pn, LIMB_FEATURE)] = {
            "centre": c,
            "up": up,
            "height": p["height"],
            "r0": p["radius"],
            "r1": p.get("top_radius", p["radius"]),
        }
    return out


def round_outline_points(limb: Mapping[str, Any], n: int = 128) -> np.ndarray:
    """Points on the bottom and top circles of a round solid, shape ``(2 n, 3)`` (model frame)."""
    up = np.asarray(limb["up"], dtype=float)
    a = np.cross(up, [0.0, 0.0, 1.0] if abs(up[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = np.outer(np.cos(th), a) + np.outer(np.sin(th), b)
    c = np.asarray(limb["centre"], dtype=float)
    h = float(limb["height"])
    return np.vstack(
        [c - 0.5 * h * up + limb["r0"] * ring, c + 0.5 * h * up + limb["r1"] * ring]
    )


def dome_limb_valid(
    cam_centre: np.ndarray,
    ray_dir: np.ndarray,
    centre: np.ndarray,
    radius: float,
    up: np.ndarray,
    *,
    tol_frac: float = 0.02,
) -> bool:
    """Whether a marked horizon ray touches the HEMISPHERE (not the cut-off lower half).

    The ray ``cam_centre + s * ray_dir`` is nearly tangent to the sphere at its
    point of closest approach to ``centre``. That point belongs to the dome only
    if it lies on the ``up`` side of the base plane (within ``tol_frac * radius``).
    """
    d = np.asarray(ray_dir, dtype=float)
    d = d / np.linalg.norm(d)
    s = float((centre - cam_centre) @ d)
    closest = cam_centre + s * d
    return float((closest - centre) @ up) >= -tol_frac * radius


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

    kind = spec.primitives[prim_name].kind
    if feat in SIDE_FEATURES and kind in ("cylinder", "cone"):
        return (
            f"{instance} {prim_name}: one SILHOUETTE EDGE of the {kind}: the straight edge you see at its left "
            "or right side, NOT the top or bottom rim and not painted lines. Click 2 or more points along the "
            "part you can see (the whole edge need not be visible). Mark the other silhouette edge as the other "
            "one (either order is fine); leave one unmarked if it is hidden"
        )
    if feat in RIM_FEATURES and kind in ("cylinder", "cone"):
        end = "TOP (+y)" if feat == "rim+y" else "BOTTOM (-y)"
        return (
            f"{instance} {prim_name}: ANY ONE POINT on the circular edge (rim) of the {end} end face: click a "
            "point of that edge you can see. Which point does not matter. Keep the same physical end as "
            "'top' in every photograph"
        )
    if feat in ROUND_END_FACES and kind in ("cylinder", "cone"):
        end = "TOP (+y)" if feat == "f+y" else "BOTTOM (-y)"
        return (
            f"{instance} {prim_name}: the CENTRE of the {end} end face: click the middle of that circular "
            "face. Keep the same physical end as 'top' in every photograph; leave it unmarked if that face "
            "is not visible"
        )
    if feat == LIMB_FEATURE and kind in ("cylinder", "cone"):
        return (
            f"{instance} {prim_name}: the OUTLINE of the {kind}: click 5 or more points along "
            "its silhouette (the sides and the visible rim arcs where the surface turns away "
            "from the camera), not painted lines"
        )
    if feat == LIMB_FEATURE:
        return (
            f"{instance} {prim_name}: the SILHOUETTE EDGE of the dome: click 5 or more points along "
            "the outline where the dome's surface curves away out of view (not the flat "
            "base rim, not painted or modelled lines)"
        )
    if feat == "apex":
        return f"{instance} {prim_name}: the APEX, the very top point"
    if feat in ("k-", "k+"):
        return (
            f"{instance} {prim_name}: the RIDGE END on the {word('x', feat[1])} side "
            "(where the ridge line meets the gable end)"
        )
    if kind == "bay" and feat[0] in "pq" and feat[1:].isdigit():
        names = (
            "back-left", "back-right", "right shoulder", "front-right", "front-left",
            "left shoulder",
        )
        level = "BOTTOM" if feat[0] == "p" else "TOP"
        return (
            f"{instance} {prim_name}: the {level} corner of the bay at its "
            f"{names[int(feat[1:])]} (plan corner {feat[1:]})"
        )
    if kind in _EDGE_TABLE and feat[0] == "e" and feat[1:].isdigit():
        i, j = _EDGE_TABLE[kind][int(feat[1:])]
        a, b = _VERTEX_NAMES[kind][i], _VERTEX_NAMES[kind][j]
        return (
            f"{instance} {prim_name}: the straight EDGE joining vertex {a} and vertex {b} "
            "(mark two points on the visible part of the edge)"
        )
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

    if not proj_pts:  # edge-only model (no point features): nothing to lay out
        payload = {
            "title": f"{spec.name} marker (generated from the primitive model {spec.name})",
            "features": [],
        }
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=1)
                fh.write("\n")
        return payload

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
