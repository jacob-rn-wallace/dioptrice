"""Tests for dioptrice.marks schema parsing, three-state semantics, and checks."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic
from dioptrice import marks


def test_three_state_semantics_and_legacy_forms():
    payload = {
        "set": "cam",
        "photo": "img_001.jpg",
        "width": 2000,
        "height": 1500,
        "camera": "LOC",
        "hardware": "flight-like",
        "points": {
            "P_PLACED": {"x": 100.5, "y": 200.25, "visible": True, "group": "front"},
            "P_NOT_VIS": {"visible": False},
            "P_PENDING": {"visible": False, "pending": True},
            "P_NULL_VIS": {"visible": None},
            "P_INCOMPLETE": {"visible": True},
            "E_INLINE": {
                "visible": True,
                "points": [{"x": 10.0, "y": 20.0}, {"x": 30.0, "y": 20.0}, {"x": 50.0, "y": 20.0}],
            },
            "E_SINGLE": {"visible": True, "points": [{"x": 10.0, "y": 20.0}]},
        },
        "edges": {
            "E_SEPARATE": {
                "visible": True,
                "points": [{"x": 0.0, "y": 5.0}, {"x": 100.0, "y": 5.0}],
            },
            "E_HIDDEN": {"visible": False},
        },
    }

    mf = marks.load_mark_file(payload)
    assert mf.photo_id == "img_001"
    assert mf.size == (2000, 1500)
    assert mf.state_of("P_PLACED") is marks.FeatureState.PLACED
    assert mf.state_of("P_NOT_VIS") is marks.FeatureState.NOT_VISIBLE
    assert mf.state_of("P_PENDING") is marks.FeatureState.UNDECIDED
    assert mf.state_of("P_NULL_VIS") is marks.FeatureState.UNDECIDED
    assert mf.state_of("P_INCOMPLETE") is marks.FeatureState.UNDECIDED
    assert mf.state_of("E_INLINE") is marks.FeatureState.PLACED
    assert mf.state_of("E_SINGLE") is marks.FeatureState.UNDECIDED
    assert mf.state_of("E_SEPARATE") is marks.FeatureState.PLACED
    assert mf.state_of("E_HIDDEN") is marks.FeatureState.NOT_VISIBLE
    assert mf.state_of("ABSENT_FEATURE") is marks.FeatureState.NEVER_OPENED
    assert marks.feature_state(None, "P_PLACED") is marks.FeatureState.NEVER_OPENED

    p0, p1 = mf.edges["E_INLINE"].endpoints()
    assert np.allclose(p0, [10.0, 20.0]) and np.allclose(p1, [50.0, 20.0])

    tally = mf.tally()
    assert tally["placed"] == 3
    assert tally["not_visible"] == 2
    assert tally["undecided"] == 4


def test_legacy_screws_and_roundtrip_save():
    scene = synthetic.make_synthetic_scene(seed=5, n_cameras=3, n_boxes=1, noise_px=0.5)
    cam = scene.cameras[0]
    raw = scene.observations[cam.name]

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / f"obj-marks-{cam.name}.json"
        mf = marks.load_mark_file(raw, photo_id=cam.name, feature_set="obj")
        marks.save_mark_file(mf, out_path)
        reloaded = marks.load_mark_file(out_path, feature_set="obj")

        assert reloaded.photo_id == cam.name
        assert reloaded.size == (cam.width, cam.height)
        assert set(reloaded.points) == set(mf.points)
        assert set(reloaded.edges) == set(mf.edges)
        for fid, pm in mf.points.items():
            assert abs(reloaded.points[fid].x - pm.x) < 1e-9
            assert abs(reloaded.points[fid].y - pm.y) < 1e-9

        # Legacy ALD screws format
        ald_path = Path(tmpdir) / "ald-marks-img_002.json"
        ald_path.write_text(
            '{"width": 1000, "height": 800, "screws": {"UP1": {"x": 12, "y": 34, "visible": true, "panel": "UP"}}}\n',
            encoding="utf-8",
        )
        ald = marks.load_mark_file(ald_path, feature_set="ald")
        assert ald.photo_id == "img_002"
        assert "UP1" in ald.points
        assert ald.points["UP1"].metadata["panel"] == "UP"


def test_size_consistency_and_metadata_filtering():
    a1 = marks.load_mark_file(
        {"photo": "p1.jpg", "set": "ref", "width": 1600, "height": 1200, "points": {}}
    )
    a2 = marks.load_mark_file(
        {"photo": "p1.jpg", "set": "obj", "width": 1600, "height": 1200, "camera": "LOC", "hardware": "flight", "points": {}}
    )
    b1 = marks.load_mark_file(
        {"photo": "p2.jpg", "set": "obj", "width": 800, "height": 600, "camera": "NAV", "hardware": "dummy", "points": {}}
    )
    bad = marks.load_mark_file(
        {"photo": "p1.jpg", "set": "bad", "width": 1599, "height": 1200, "points": {}}
    )

    sizes = marks.check_photo_sizes([a1, a2, b1], require_size=True)
    assert sizes == {"p1": (1600, 1200), "p2": (800, 600)}

    raised = False
    try:
        marks.check_photo_sizes([a1, bad])
    except marks.MarkConsistencyError:
        raised = True
    assert raised

    kept = marks.filter_marks([a1, a2, b1], camera="LOC", hardware="flight")
    assert len(kept) == 1 and kept[0].feature_set == "obj"


def test_load_mark_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        for idx in range(3):
            (d / f"cam-marks-photo_{idx}.json").write_text(
                f'{{"width": 1200, "height": 900, "points": {{"A": {{"x": {10 + idx}, "y": 20, "visible": true}}}}}}\n',
                encoding="utf-8",
            )
        loaded = marks.load_mark_directory(d, feature_set="cam")
        assert sorted(loaded) == ["photo_0", "photo_1", "photo_2"]
        assert loaded["photo_2"].points["A"].x == 12.0


def test_id_prefix_point_edge_states_and_feature_filter():
    assert marks.scoped_feature_id("s1", "A") == "s1:A"
    assert marks.scoped_feature_id("s1", "s1:A") == "s1:A"
    assert marks.scoped_feature_id("s1", "other:A") == "other:A"

    raw = {
        "photo": "p1.jpg",
        "set": "s1",
        "width": 1000,
        "height": 800,
        "points": {
            "UP_1": {"x": 10.0, "y": 20.0, "visible": True},
            "LOW_1": {"x": 30.0, "y": 40.0, "visible": True},
            "UP_2": {"visible": None},
        },
        "edges": {
            "EDGE_1": {"points": [{"x": 1.0, "y": 2.0}, {"x": 5.0, "y": 6.0}], "visible": True},
            "EDGE_2": {"points": [], "visible": False},
        },
    }
    mf = marks.load_mark_file(raw, id_prefix="s1")
    assert set(mf.points) == {"s1:UP_1", "s1:LOW_1"}
    assert set(mf.edges) == {"s1:EDGE_1"}
    assert mf.point_states["s1:UP_2"] is marks.FeatureState.UNDECIDED
    assert mf.edge_states["s1:EDGE_2"] is marks.FeatureState.NOT_VISIBLE

    pts_only = mf.tally(include_points=True, include_edges=False)
    assert pts_only["placed"] == 2
    assert pts_only["undecided"] == 1
    edges_only = mf.tally(include_points=False, include_edges=True)
    assert edges_only["placed"] == 1
    assert edges_only["not_visible"] == 1

    filtered = marks.filter_mark_features(mf, keep_prefixes=("UP_",), exclude_prefixes=("LOW_",))
    assert list(filtered.points) == ["s1:UP_1"]
    assert filtered.edges == {}
