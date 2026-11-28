"""Tests for dioptrice.coverage (three empty states, markdown, HTML thumbnails)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

from dioptrice import coverage, marks, refobj


def test_three_empty_states_and_multiplane_pose():
    ref = refobj.ReferenceObject(
        name="two_panels",
        features={
            f"UP{i}": refobj.ReferenceFeature(id=f"UP{i}", xyz=np.array([float(i), 0.0, 0.0]), plane_id="UP")
            for i in range(4)
        }
        | {
            f"LOW{i}": refobj.ReferenceFeature(id=f"LOW{i}", xyz=np.array([float(i), 100.0, 0.0]), plane_id="LOW")
            for i in range(4)
        },
    )

    mfs = [
        # Photo 1: usable pose (3 UP + 3 LOW), placed + pending in obj
        marks.load_mark_file(
            {
                "photo": "p1.jpg",
                "set": "ref",
                "width": 1000,
                "height": 800,
                "points": {
                    "UP0": {"x": 10, "y": 10, "visible": True},
                    "UP1": {"x": 20, "y": 10, "visible": True},
                    "UP2": {"x": 30, "y": 10, "visible": True},
                    "LOW0": {"x": 10, "y": 50, "visible": True},
                    "LOW1": {"x": 20, "y": 50, "visible": True},
                    "LOW2": {"x": 30, "y": 50, "visible": True},
                },
            }
        ),
        marks.load_mark_file(
            {
                "photo": "p1.jpg",
                "set": "obj",
                "width": 1000,
                "height": 800,
                "points": {
                    "A": {"x": 50, "y": 60, "visible": True},
                    "B": {"visible": False, "pending": True},
                },
            }
        ),
        # Photo 2: ref checked-none, obj opened-undecided (?)
        marks.load_mark_file(
            {
                "photo": "p2.jpg",
                "set": "ref",
                "width": 1000,
                "height": 800,
                "points": {"UP0": {"visible": False}},
            }
        ),
        marks.load_mark_file(
            {
                "photo": "p2.jpg",
                "set": "obj",
                "width": 1000,
                "height": 800,
                "points": {"A": {"visible": None}},
            }
        ),
        # Photo 3: ref only 4 UP (missing LOW -> usable_pose False), obj never opened (.)
        marks.load_mark_file(
            {
                "photo": "p3.jpg",
                "set": "ref",
                "width": 1000,
                "height": 800,
                "points": {f"UP{i}": {"x": 10 + i, "y": 20, "visible": True} for i in range(4)},
            }
        ),
    ]

    groups = [
        coverage.FeatureGroupSpec(name="REF", feature_set="ref", max_count=8),
        coverage.FeatureGroupSpec(name="OBJ", feature_set="obj", max_count=4),
    ]
    tbl = coverage.summarize_coverage(
        mfs, groups=groups, duplicates={"p2": "p1"}, reference=ref, min_ref_points=6, min_per_plane=3
    )
    by_id = {r.photo_id: r for r in tbl.rows}

    assert by_id["p1"].usable_pose is True
    assert by_id["p1"].cells["REF"].text == "6/8"
    assert by_id["p1"].cells["OBJ"].text == "1/4 +1p"

    assert by_id["p2"].usable_pose is False
    assert by_id["p2"].duplicate_of == "p1"
    assert by_id["p2"].cells["REF"].text == "none"
    assert by_id["p2"].cells["OBJ"].text == "?"

    assert by_id["p3"].usable_pose is False  # only UP panel, needs 3 on LOW too
    assert by_id["p3"].cells["OBJ"].text == "."

    md = coverage.render_markdown(tbl)
    assert "copy of p1" in md
    assert "| p2 (copy of p1) | . | none | ? |" in md

    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        img_p1 = d / "p1.png"
        cv2.imwrite(str(img_p1), np.full((300, 400, 3), 128, dtype=np.uint8))
        out_html = d / "cov.html"
        doc = coverage.render_html(
            tbl,
            image_paths={"p1": img_p1},
            thumb_dir=d / "thumbs",
            out_path=out_html,
        )
        assert out_html.exists()
        assert (d / "thumbs" / "p1.jpg").exists()
        assert "thumbs/p1.jpg" in doc


def test_coverage_edge_exclusion_exact_ids_and_prefixes():
    mf = marks.load_mark_file(
        {
            "photo": "p1.jpg",
            "set": "parts",
            "width": 1000,
            "height": 800,
            "points": {
                "UP_0": {"x": 10, "y": 10, "visible": True},
                "UP_1": {"x": 20, "y": 10, "visible": True},
                "SP_0": {"x": 30, "y": 10, "visible": True},
                "LOW_0": {"x": 40, "y": 10, "visible": True},
                "LOW_0_EXTRA": {"x": 50, "y": 10, "visible": True},
            },
            "edges": {
                "UP_EDGE": {
                    "points": [{"x": 10, "y": 10}, {"x": 50, "y": 50}],
                    "visible": True,
                }
            },
        }
    )
    groups = [
        coverage.FeatureGroupSpec(
            name="UP_PTS_ONLY",
            feature_set="parts",
            max_count=4,
            prefix="UP_",
            include_edges=False,
        ),
        coverage.FeatureGroupSpec(
            name="UP_AND_SP",
            feature_set="parts",
            max_count=6,
            prefixes=("UP_", "SP_"),
            include_edges=False,
        ),
        coverage.FeatureGroupSpec(
            name="EXACT_LOW",
            feature_set="parts",
            max_count=1,
            exact_ids=frozenset({"LOW_0"}),
            include_edges=False,
        ),
        coverage.FeatureGroupSpec(
            name="EDGES_ONLY",
            feature_set="parts",
            max_count=2,
            include_points=False,
            include_edges=True,
        ),
    ]
    tbl = coverage.summarize_coverage([mf], groups=groups)
    row = tbl.rows[0]
    assert row.cells["UP_PTS_ONLY"].placed == 2
    assert row.cells["UP_AND_SP"].placed == 3
    assert row.cells["EXACT_LOW"].placed == 1
    assert row.cells["EDGES_ONLY"].placed == 1
