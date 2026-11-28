"""Mark files, three-state feature tracking, and metadata/size consistency checks.

Schema (one JSON per photograph per feature set):
- Top-level fields: ``width`` (int), ``height`` (int), optional ``photo`` (str),
  ``set`` (str), ``tool`` (str), ``camera`` (str), ``hardware`` (str),
  ``points`` (dict), ``edges`` (dict). Legacy mark files storing points under
  ``screws`` or storing edge point-lists inside ``points`` are also read.
- Three-state semantics per feature (plus ``PLACED`` when geometry exists):
    * ``NEVER_OPENED``: feature id absent from the mark file (or no file).
    * ``UNDECIDED``: ``visible is None``, or ``pending is True`` without a valid
      placement, or ``visible is True`` with incomplete geometry.
    * ``NOT_VISIBLE``: ``visible is False`` and not ``pending``.
    * ``PLACED``: ``visible is True`` with finite ``(x, y)`` (point) or at least
      two finite ``(x, y)`` vertices (edge).

Coordinate frame: image pixels ``(x, y)`` with origin at the top-left corner of
the photograph (``x`` right, ``y`` down). Does NOT validate against lens
distortion or 3D visibility; checks only file structure, metadata filters, and
image dimension consistency across mark files of the same photograph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Mapping

import numpy as np


class MarkError(ValueError):
    """Base error for malformed or inconsistent mark files."""


class MarkConsistencyError(MarkError):
    """Raised when mark files for the same photograph disagree on dimensions."""


class FeatureState(str, Enum):
    """Three-state visibility/decision status plus placed geometry."""

    NEVER_OPENED = "never_opened"
    UNDECIDED = "undecided"
    NOT_VISIBLE = "not_visible"
    PLACED = "placed"


@dataclass(frozen=True)
class PointMark:
    """Single clicked image point in pixels (origin top-left)."""

    id: str
    x: float
    y: float
    group: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EdgeMark:
    """Clicked points along a straight image edge in pixels (origin top-left)."""

    id: str
    points: np.ndarray
    group: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the two segment endpoints in pixels.

        When two points are stored, returns them directly. When three or more
        points are stored, fits an L2 line by SVD and projects the extreme
        samples onto that line.
        """
        pts = np.asarray(self.points, dtype=float)
        if len(pts) < 2:
            raise MarkError(f"Edge {self.id!r} needs at least 2 points, got {len(pts)}")
        if len(pts) == 2:
            return pts[0].copy(), pts[1].copy()
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0]
        proj = centered @ direction
        return mean + proj.min() * direction, mean + proj.max() * direction


@dataclass
class MarkFile:
    """Parsed mark data for one photograph and one feature set."""

    photo_id: str
    feature_set: str
    width: int | None
    height: int | None
    camera: str | None = None
    hardware: str | None = None
    points: dict[str, PointMark] = field(default_factory=dict)
    edges: dict[str, EdgeMark] = field(default_factory=dict)
    states: dict[str, FeatureState] = field(default_factory=dict)
    point_states: dict[str, FeatureState] = field(default_factory=dict)
    edge_states: dict[str, FeatureState] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def size(self) -> tuple[int, int] | None:
        """Return ``(width, height)`` if both are positive ints, else ``None``."""
        if self.width is not None and self.height is not None:
            return (self.width, self.height)
        return None

    def state_of(self, feature_id: str) -> FeatureState:
        """Return the decision state of ``feature_id`` in this file."""
        return self.states.get(feature_id, FeatureState.NEVER_OPENED)

    def tally(
        self,
        prefix: str = "",
        *,
        include_points: bool = True,
        include_edges: bool = True,
        exact_ids: frozenset[str] | None = None,
        prefixes: tuple[str, ...] = (),
    ) -> dict[str, int]:
        """Count features matching filters by state.

        By default counts both points and edges for backward compatibility; pass
        ``include_edges=False`` to count point marks only.
        """
        counts = {s.value: 0 for s in FeatureState if s is not FeatureState.NEVER_OPENED}
        counts["present"] = 0

        if self.point_states or self.edge_states:
            source_items: list[tuple[str, FeatureState]] = []
            if include_points:
                source_items.extend(self.point_states.items())
            if include_edges:
                source_items.extend(self.edge_states.items())
        else:
            source_items = list(self.states.items())

        for fid, st in source_items:
            if exact_ids is not None and fid not in exact_ids:
                continue
            if prefixes and not any(fid.startswith(p) for p in prefixes):
                continue
            if prefix and not fid.startswith(prefix):
                continue
            counts["present"] += 1
            if st.value in counts:
                counts[st.value] += 1
        return counts


def _is_finite_xy(entry: Mapping[str, Any]) -> bool:
    try:
        x = float(entry["x"])
        y = float(entry["y"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(x) and math.isfinite(y)


def _parse_edge_points(raw_points: Any) -> np.ndarray | None:
    if not isinstance(raw_points, (list, tuple)) or len(raw_points) < 2:
        return None
    coords: list[tuple[float, float]] = []
    for item in raw_points:
        if isinstance(item, Mapping):
            if not _is_finite_xy(item):
                return None
            coords.append((float(item["x"]), float(item["y"])))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            try:
                x, y = float(item[0]), float(item[1])
            except (TypeError, ValueError):
                return None
            if not (math.isfinite(x) and math.isfinite(y)):
                return None
            coords.append((x, y))
        else:
            return None
    return np.asarray(coords, dtype=float)


def _parse_dim(val: Any, name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise MarkError(f"Invalid image {name}: {val!r}")
    ival = int(val)
    if ival <= 0 or float(val) != float(ival):
        raise MarkError(f"Image {name} must be a positive integer, got {val!r}")
    return ival


def photo_stem_from_filename(filename: str, feature_set: str | None = None) -> str:
    """Extract the photograph stem from ``<set>-marks-<stem>.json`` or ``<stem>.json``."""
    base = Path(filename).name
    stem = Path(base).stem
    marker = f"{feature_set}-marks-" if feature_set else "-marks-"
    if feature_set and stem.startswith(marker):
        return stem[len(marker) :]
    if not feature_set and marker in stem:
        return stem.split(marker, 1)[1]
    return stem


def classify_entry(
    entry: Mapping[str, Any], force_edge: bool = False
) -> tuple[FeatureState, np.ndarray | tuple[float, float] | None]:
    """Classify one raw mark entry into ``FeatureState`` and parsed geometry."""
    visible = entry.get("visible")
    pending = bool(entry.get("pending"))
    is_edge = force_edge or ("points" in entry and entry["points"] is not None)

    if visible is True:
        if is_edge:
            arr = _parse_edge_points(entry.get("points"))
            if arr is not None:
                return FeatureState.PLACED, arr
            return FeatureState.UNDECIDED, None
        if _is_finite_xy(entry):
            return FeatureState.PLACED, (float(entry["x"]), float(entry["y"]))
        return FeatureState.UNDECIDED, None

    if visible is None or pending:
        return FeatureState.UNDECIDED, None

    if visible is False:
        return FeatureState.NOT_VISIBLE, None

    raise MarkError(f"Unsupported 'visible' value: {visible!r}")


_KNOWN_ENTRY_KEYS = frozenset({"x", "y", "points", "visible", "pending", "group"})
_KNOWN_FILE_KEYS = frozenset(
    {"photo", "set", "width", "height", "camera", "hardware", "points", "edges", "screws"}
)


def scoped_feature_id(prefix: str, feature_id: str) -> str:
    """Return ``f'{prefix}:{feature_id}'`` unless ``feature_id`` already carries a scope."""
    if not prefix or ":" in feature_id:
        return feature_id
    return f"{prefix}:{feature_id}"


def parse_mark_dict(
    data: Mapping[str, Any],
    *,
    photo_id: str | None = None,
    feature_set: str | None = None,
    id_prefix: str | None = None,
    path: Path | None = None,
) -> MarkFile:
    """Parse an in-memory mark JSON dictionary into a ``MarkFile``."""
    if not isinstance(data, Mapping):
        raise MarkError("Mark payload must be a JSON object")

    resolved_set = str(feature_set or data.get("set") or "default")
    if photo_id is not None:
        resolved_photo = photo_id
    elif data.get("photo"):
        resolved_photo = Path(str(data["photo"])).stem
    elif path is not None:
        resolved_photo = photo_stem_from_filename(path.name, feature_set)
    else:
        raise MarkError("Cannot determine photo_id from mark data")

    width = _parse_dim(data.get("width"), "width")
    height = _parse_dim(data.get("height"), "height")
    if (width is None) != (height is None):
        raise MarkError("Mark file must specify both width and height, or neither")

    points: dict[str, PointMark] = {}
    edges: dict[str, EdgeMark] = {}
    states: dict[str, FeatureState] = {}
    point_states: dict[str, FeatureState] = {}
    edge_states: dict[str, FeatureState] = {}

    def _ingest_mapping(raw_map: Any, force_edge: bool) -> None:
        if raw_map is None:
            return
        if not isinstance(raw_map, Mapping):
            raise MarkError("Feature section must be a JSON object")
        for raw_fid, entry in raw_map.items():
            if not isinstance(entry, Mapping):
                raise MarkError(f"Feature {raw_fid!r} must map to a JSON object")
            fid = scoped_feature_id(id_prefix or "", str(raw_fid))
            state, geom = classify_entry(entry, force_edge=force_edge)
            is_edge_entry = force_edge or ("points" in entry and entry["points"] is not None)
            states[fid] = state
            if is_edge_entry:
                edge_states[fid] = state
            else:
                point_states[fid] = state
            if state is FeatureState.PLACED and geom is not None:
                extra = {k: v for k, v in entry.items() if k not in _KNOWN_ENTRY_KEYS}
                group = entry.get("group")
                if isinstance(geom, np.ndarray):
                    edges[fid] = EdgeMark(id=fid, points=geom, group=group, metadata=extra)
                else:
                    points[fid] = PointMark(
                        id=fid, x=geom[0], y=geom[1], group=group, metadata=extra
                    )

    _ingest_mapping(data.get("points"), force_edge=False)
    if "screws" in data and "points" not in data:
        _ingest_mapping(data.get("screws"), force_edge=False)
    _ingest_mapping(data.get("edges"), force_edge=True)

    metadata = {k: v for k, v in data.items() if k not in _KNOWN_FILE_KEYS}
    return MarkFile(
        photo_id=resolved_photo,
        feature_set=resolved_set,
        width=width,
        height=height,
        camera=data.get("camera"),
        hardware=data.get("hardware"),
        points=points,
        edges=edges,
        states=states,
        point_states=point_states,
        edge_states=edge_states,
        metadata=metadata,
        path=path,
    )


def load_mark_file(
    source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    photo_id: str | None = None,
    feature_set: str | None = None,
    id_prefix: str | None = None,
) -> MarkFile:
    """Load and validate a mark file from a JSON path or mapping."""
    if isinstance(source, Mapping):
        return parse_mark_dict(
            source, photo_id=photo_id, feature_set=feature_set, id_prefix=id_prefix
        )
    path = Path(source)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return parse_mark_dict(
        data, photo_id=photo_id, feature_set=feature_set, id_prefix=id_prefix, path=path
    )


def save_mark_file(mark_file: MarkFile, path: str | os.PathLike[str]) -> Path:
    """Atomically write ``mark_file`` as JSON to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    points_out: dict[str, Any] = {}
    edges_out: dict[str, Any] = {}

    for fid, st in mark_file.states.items():
        if fid in mark_file.edges:
            em = mark_file.edges[fid]
            entry: dict[str, Any] = {
                "visible": True,
                "points": [{"x": float(x), "y": float(y)} for x, y in em.points],
            }
            if em.group is not None:
                entry["group"] = em.group
            entry.update(em.metadata)
            edges_out[fid] = entry
        elif fid in mark_file.points:
            pm = mark_file.points[fid]
            entry = {"x": float(pm.x), "y": float(pm.y), "visible": True}
            if pm.group is not None:
                entry["group"] = pm.group
            entry.update(pm.metadata)
            points_out[fid] = entry
        elif st is FeatureState.UNDECIDED:
            points_out[fid] = {"visible": False, "pending": True}
        elif st is FeatureState.NOT_VISIBLE:
            points_out[fid] = {"visible": False}

    payload: dict[str, Any] = {
        "set": mark_file.feature_set,
        "photo": mark_file.photo_id,
        "width": mark_file.width,
        "height": mark_file.height,
    }
    if mark_file.camera is not None:
        payload["camera"] = mark_file.camera
    if mark_file.hardware is not None:
        payload["hardware"] = mark_file.hardware
    payload.update(mark_file.metadata)
    payload["points"] = points_out
    if edges_out:
        payload["edges"] = edges_out

    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
            fh.write("\n")
        os.replace(tmp_name, out_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


def load_mark_directory(
    directory: str | os.PathLike[str],
    *,
    feature_set: str | None = None,
    id_prefix: str | None = None,
    pattern: str = "*.json",
) -> dict[str, MarkFile]:
    """Load every mark JSON matching ``pattern`` in ``directory``, keyed by ``photo_id``."""
    root = Path(directory)
    out: dict[str, MarkFile] = {}
    if not root.exists():
        return out
    for path in sorted(root.glob(pattern)):
        if not path.is_file():
            continue
        mf = load_mark_file(path, feature_set=feature_set, id_prefix=id_prefix)
        if mf.photo_id in out:
            raise MarkConsistencyError(
                f"Duplicate mark files for photo {mf.photo_id!r} in {root}"
            )
        out[mf.photo_id] = mf
    return out


def check_photo_sizes(
    mark_files: Iterable[MarkFile],
    *,
    require_size: bool = False,
) -> dict[str, tuple[int, int]]:
    """Verify every mark file for a photograph reports the same ``(width, height)``.

    Returns ``{photo_id: (width, height)}`` for photographs with known sizes.
    Raises ``MarkConsistencyError`` on mismatch (or missing size if ``require_size``).
    """
    sizes: dict[str, tuple[int, int]] = {}
    first_source: dict[str, str] = {}
    for mf in mark_files:
        sz = mf.size
        label = str(mf.path) if mf.path is not None else mf.feature_set
        if sz is None:
            if require_size:
                raise MarkConsistencyError(
                    f"Photo {mf.photo_id!r} ({label}) is missing width/height"
                )
            continue
        if mf.photo_id in sizes and sizes[mf.photo_id] != sz:
            raise MarkConsistencyError(
                f"Photo {mf.photo_id!r} size mismatch: "
                f"{sizes[mf.photo_id]} ({first_source[mf.photo_id]}) vs {sz} ({label})"
            )
        sizes[mf.photo_id] = sz
        first_source.setdefault(mf.photo_id, label)
    return sizes


def filter_marks(
    mark_files: Iterable[MarkFile],
    *,
    camera: str | None = None,
    hardware: str | None = None,
    require_size: bool = True,
    predicate: Callable[[MarkFile], bool] | None = None,
) -> list[MarkFile]:
    """Filter mark files by camera, hardware kind, size presence, and custom predicate."""
    kept: list[MarkFile] = []
    for mf in mark_files:
        if require_size and mf.size is None:
            continue
        if camera is not None and mf.camera != camera:
            continue
        if hardware is not None and mf.hardware != hardware:
            continue
        if predicate is not None and not predicate(mf):
            continue
        kept.append(mf)
    return kept


def filter_mark_features(
    mark_file: MarkFile,
    *,
    keep_prefixes: Sequence[str] = (),
    exclude_prefixes: Sequence[str] = (),
) -> MarkFile:
    """Return a shallow copy of ``mark_file`` keeping only points/edges matching prefix rules."""
    if not keep_prefixes and not exclude_prefixes:
        return mark_file

    def _keep(fid: str) -> bool:
        bare = fid.split(":", 1)[1] if ":" in fid else fid
        if keep_prefixes and not (
            any(fid.startswith(p) for p in keep_prefixes)
            or any(bare.startswith(p) for p in keep_prefixes)
        ):
            return False
        if exclude_prefixes and (
            any(fid.startswith(p) for p in exclude_prefixes)
            or any(bare.startswith(p) for p in exclude_prefixes)
        ):
            return False
        return True

    return MarkFile(
        photo_id=mark_file.photo_id,
        feature_set=mark_file.feature_set,
        width=mark_file.width,
        height=mark_file.height,
        camera=mark_file.camera,
        hardware=mark_file.hardware,
        points={k: v for k, v in mark_file.points.items() if _keep(k)},
        edges={k: v for k, v in mark_file.edges.items() if _keep(k)},
        states=dict(mark_file.states),
        point_states=dict(mark_file.point_states),
        edge_states=dict(mark_file.edge_states),
        metadata=dict(mark_file.metadata),
        path=mark_file.path,
    )


def feature_state(mark_file: MarkFile | None, feature_id: str) -> FeatureState:
    """Return ``FeatureState`` for ``feature_id`` across opened or unopened photos."""
    if mark_file is None:
        return FeatureState.NEVER_OPENED
    return mark_file.state_of(feature_id)
