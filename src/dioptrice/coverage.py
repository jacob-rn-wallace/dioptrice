"""Mark coverage summary and HTML contact sheet generation.

Preserves three distinct empty states per cell so marking status is explicit:
- ``.`` (``NEVER_OPENED``): no mark file or no entries for that feature group.
- ``?`` (``UNDECIDED``): opened in the marker tool, no feature placed or ruled out yet.
- ``none`` (``NOT_VISIBLE``): checked and every feature in the group ruled not visible.
- ``n/N`` (``PLACED``): ``n`` features placed out of ``N``, plus ``+kp`` if ``k`` pending.

Honest limits:
- Does not inspect photographs for actual object presence; reports only what is
  recorded in mark files.
- Generated Markdown and HTML files should remain untracked in git.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import html
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2

from dioptrice.marks import FeatureState, MarkFile
from dioptrice.refobj import ReferenceObject


class CellStatus(str, Enum):
    """Display state for one photograph x feature-group cell."""

    NEVER_OPENED = "never_opened"
    UNDECIDED = "undecided"
    NOT_VISIBLE = "not_visible"
    PLACED = "placed"


@dataclass(frozen=True)
class FeatureGroupSpec:
    """Column specification for a feature group in a coverage table."""

    name: str
    feature_set: str
    max_count: int
    prefix: str = ""
    prefixes: tuple[str, ...] = ()
    exact_ids: frozenset[str] = frozenset()
    include_points: bool = True
    include_edges: bool = True


@dataclass(frozen=True)
class CoverageCell:
    """Tally and formatted state for one cell of the coverage table."""

    status: CellStatus
    placed: int
    not_visible: int
    undecided: int
    present: int
    max_count: int
    text: str


@dataclass
class CoverageRow:
    """One photograph row in the coverage table."""

    photo_id: str
    usable_pose: bool
    cells: dict[str, CoverageCell]
    duplicate_of: str | None = None


@dataclass
class CoverageTable:
    """Complete coverage matrix across photographs and feature groups."""

    groups: list[FeatureGroupSpec]
    rows: list[CoverageRow]
    group_totals: dict[str, dict[str, int]] = field(default_factory=dict)


def summarize_cell(mark_file: MarkFile | None, group: FeatureGroupSpec) -> CoverageCell:
    """Compute a three-empty-state ``CoverageCell`` for one photograph and group."""
    if mark_file is None:
        return CoverageCell(
            status=CellStatus.NEVER_OPENED,
            placed=0,
            not_visible=0,
            undecided=0,
            present=0,
            max_count=group.max_count,
            text=".",
        )

    counts = mark_file.tally(
        prefix=group.prefix,
        prefixes=group.prefixes,
        exact_ids=group.exact_ids or None,
        include_points=group.include_points,
        include_edges=group.include_edges,
    )
    present = counts["present"]
    placed = counts[FeatureState.PLACED.value]
    not_vis = counts[FeatureState.NOT_VISIBLE.value]
    undecided = counts[FeatureState.UNDECIDED.value]

    if present == 0:
        return CoverageCell(
            status=CellStatus.NEVER_OPENED,
            placed=0,
            not_visible=0,
            undecided=0,
            present=0,
            max_count=group.max_count,
            text=".",
        )
    if placed > 0:
        txt = f"{placed}/{group.max_count}" + (f" +{undecided}p" if undecided else "")
        return CoverageCell(
            status=CellStatus.PLACED,
            placed=placed,
            not_visible=not_vis,
            undecided=undecided,
            present=present,
            max_count=group.max_count,
            text=txt,
        )
    if undecided > 0:
        return CoverageCell(
            status=CellStatus.UNDECIDED,
            placed=0,
            not_visible=not_vis,
            undecided=undecided,
            present=present,
            max_count=group.max_count,
            text="?",
        )
    return CoverageCell(
        status=CellStatus.NOT_VISIBLE,
        placed=0,
        not_visible=not_vis,
        undecided=0,
        present=present,
        max_count=group.max_count,
        text="none",
    )


def _infer_groups(mark_files: Sequence[MarkFile]) -> list[FeatureGroupSpec]:
    by_set: dict[str, int] = {}
    for mf in mark_files:
        n = len(mf.states)
        by_set[mf.feature_set] = max(by_set.get(mf.feature_set, 0), n)
    return [
        FeatureGroupSpec(name=fs, feature_set=fs, max_count=max(cnt, 1))
        for fs, cnt in sorted(by_set.items())
    ]


def _has_usable_pose(
    files_for_photo: Mapping[str, MarkFile],
    reference: ReferenceObject | None,
    min_ref_points: int,
    min_per_plane: int,
) -> bool:
    if reference is None:
        return False
    placed_ids = [
        fid
        for mf in files_for_photo.values()
        for fid in mf.points
    ]
    return reference.has_usable_coverage(
        placed_ids,
        min_points=min_ref_points,
        min_per_plane=min_per_plane,
    )


def summarize_coverage(
    mark_files: Sequence[MarkFile],
    *,
    groups: Sequence[FeatureGroupSpec] | None = None,
    duplicates: Mapping[str, str] | None = None,
    reference: ReferenceObject | None = None,
    min_ref_points: int = 4,
    min_per_plane: int = 3,
) -> CoverageTable:
    """Build a ``CoverageTable`` across all photographs and feature groups."""
    group_list = list(groups) if groups is not None else _infer_groups(mark_files)
    dup_map = dict(duplicates or {})

    by_photo: dict[str, dict[str, MarkFile]] = {}
    for mf in mark_files:
        by_photo.setdefault(mf.photo_id, {})[mf.feature_set] = mf

    rows: list[CoverageRow] = []
    for photo_id, fset_map in by_photo.items():
        cells = {
            g.name: summarize_cell(fset_map.get(g.feature_set), g) for g in group_list
        }
        usable = _has_usable_pose(fset_map, reference, min_ref_points, min_per_plane)
        rows.append(
            CoverageRow(
                photo_id=photo_id,
                usable_pose=usable,
                cells=cells,
                duplicate_of=dup_map.get(photo_id),
            )
        )

    rows.sort(
        key=lambda r: (
            -int(r.usable_pose),
            -sum(1 for c in r.cells.values() if c.status is CellStatus.PLACED),
            r.photo_id,
        )
    )

    totals: dict[str, dict[str, int]] = {}
    for g in group_list:
        placed_photos = sum(
            1 for r in rows if r.cells[g.name].status is CellStatus.PLACED
        )
        none_photos = sum(
            1 for r in rows if r.cells[g.name].status is CellStatus.NOT_VISIBLE
        )
        unopened_photos = sum(
            1
            for r in rows
            if r.cells[g.name].status in (CellStatus.NEVER_OPENED, CellStatus.UNDECIDED)
        )
        totals[g.name] = {
            "placed": placed_photos,
            "checked_none": none_photos,
            "never_opened": unopened_photos,
        }

    return CoverageTable(groups=group_list, rows=rows, group_totals=totals)


def render_markdown(table: CoverageTable) -> str:
    """Render ``table`` as a Markdown summary."""
    cols = ["photograph", "POSE"] + [g.name for g in table.groups]
    lines = [
        "# Photograph coverage (generated; do not track in git)",
        "",
        "Cell states: `.` never opened, `?` opened and undecided, "
        "`none` checked and not visible, `n/N` placed (+p pending).",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for r in table.rows:
        name = r.photo_id
        if r.duplicate_of:
            name = f"{name} (copy of {r.duplicate_of})"
        vals = [name, "yes" if r.usable_pose else "."] + [
            r.cells[g.name].text for g in table.groups
        ]
        lines.append("| " + " | ".join(vals) + " |")

    n_pose = sum(1 for r in table.rows if r.usable_pose)
    lines.extend(
        [
            "",
            f"**{len(table.rows)} photographs; {n_pose} with usable reference pose.**",
        ]
    )
    for g in table.groups:
        t = table.group_totals[g.name]
        lines.append(
            f"- {g.name}: {t['placed']} placed, {t['checked_none']} checked-none, "
            f"{t['never_opened']} never opened/undecided"
        )
    return "\n".join(lines) + "\n"


def _make_thumbnail(
    src_path: Path, thumb_path: Path, max_size: tuple[int, int] = (240, 160)
) -> bool:
    if thumb_path.exists():
        return True
    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        return False
    h, w = img.shape[:2]
    scale = min(max_size[0] / max(w, 1), max_size[1] / max(h, 1), 1.0)
    if scale < 1.0:
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(thumb_path), img, [cv2.IMWRITE_JPEG_QUALITY, 80]))


def render_html(
    table: CoverageTable,
    *,
    image_paths: Mapping[str, str | os.PathLike[str]] | None = None,
    thumb_dir: str | os.PathLike[str] | None = None,
    out_path: str | os.PathLike[str] | None = None,
) -> str:
    """Render an HTML contact sheet with optional JPEG thumbnails."""
    cls_map = {
        CellStatus.PLACED: "y",
        CellStatus.NOT_VISIBLE: "nv",
        CellStatus.UNDECIDED: "q",
        CellStatus.NEVER_OPENED: "n",
    }
    headers = "".join(f"<th>{html.escape(g.name)}</th>" for g in table.groups)
    parts = [
        "<meta charset='utf-8'><title>Photograph coverage</title>"
        "<style>body{font:13px system-ui;background:#1b1b1f;color:#ddd}"
        "table{border-collapse:collapse}td,th{border:1px solid #444;padding:4px 8px;text-align:center}"
        "td:first-child{text-align:left}img{display:block;max-height:110px}"
        ".y{background:#264;color:#bfb}.nv{background:#234;color:#9bd}"
        ".q{background:#543;color:#fc8}.n{color:#666}"
        "th{background:#26262c;position:sticky;top:0}</style>"
        "<h2>Photograph coverage</h2>"
        "<p><span class='y'>&nbsp;n/N&nbsp;</span> placed &nbsp; "
        "<span class='nv'>&nbsp;none&nbsp;</span> checked not visible &nbsp; "
        "<span class='q'>&nbsp;?&nbsp;</span> opened undecided &nbsp; "
        "<span class='n'>.</span> never opened</p>"
        f"<table><tr><th>photo</th><th>POSE</th>{headers}</tr>"
    ]

    t_dir = Path(thumb_dir) if thumb_dir is not None else None
    out_dir = Path(out_path).parent if out_path is not None else None

    for r in table.rows:
        thumb_html = ""
        if image_paths and r.photo_id in image_paths:
            src = Path(image_paths[r.photo_id])
            if t_dir is not None:
                thumb = t_dir / f"{r.photo_id}.jpg"
                if _make_thumbnail(src, thumb):
                    rel = (
                        os.path.relpath(thumb, out_dir)
                        if out_dir is not None
                        else str(thumb)
                    )
                    thumb_html = f"<img src='{html.escape(rel)}'>"
        label = html.escape(r.photo_id)
        if r.duplicate_of:
            label += f" <small>(copy of {html.escape(r.duplicate_of)})</small>"
        pose_cls = "y" if r.usable_pose else "n"
        pose_txt = "yes" if r.usable_pose else "."
        cells_html = "".join(
            f"<td><span class='{cls_map[r.cells[g.name].status]}'>&nbsp;"
            f"{html.escape(r.cells[g.name].text)}&nbsp;</span></td>"
            for g in table.groups
        )
        parts.append(
            f"<tr><td>{thumb_html}<small>{label}</small></td>"
            f"<td class='{pose_cls}'>{pose_txt}</td>{cells_html}</tr>"
        )

    parts.append("</table>")
    doc = "\n".join(parts) + "\n"
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc, encoding="utf-8")
    return doc
