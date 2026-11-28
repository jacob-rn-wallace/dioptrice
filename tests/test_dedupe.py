"""Tests for dioptrice.dedupe (mark similarity, SIFT image similarity, source priority)."""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np

from dioptrice import dedupe, marks


def test_mark_duplicates_and_source_priority():
    # Create canonical-priority 'orig_a' (smaller resolution) and 'repost_b' (higher resolution
    # cropped/rescaled copy), plus distinct 'other_c'.
    rng = np.random.default_rng(7)
    pts_a = rng.uniform(100.0, 1400.0, size=(8, 2))
    scale = 1.4
    shift = np.array([-80.0, 50.0])
    pts_b = scale * pts_a + shift + rng.normal(0.0, 0.4, size=pts_a.shape)
    pts_c = rng.uniform(100.0, 1400.0, size=(8, 2))

    def _mf(pid: str, w: int, h: int, pts: np.ndarray) -> marks.MarkFile:
        return marks.load_mark_file(
            {
                "photo": pid,
                "set": "obj",
                "width": w,
                "height": h,
                "points": {
                    f"P{i}": {"x": float(xy[0]), "y": float(xy[1]), "visible": True}
                    for i, xy in enumerate(pts)
                },
            }
        )

    mfs = [
        _mf("orig_a", 1600, 1200, pts_a),
        _mf("repost_b", 2400, 1800, pts_b),
        _mf("other_c", 1600, 1200, pts_c),
    ]

    groups = dedupe.find_duplicates(
        mark_files=mfs,
        use_images=False,
        source_priority=lambda pid: 1 if pid.startswith("repost_") else 0,
    )
    assert len(groups) == 1
    assert groups[0].canonical == "orig_a"
    assert dedupe.duplicate_photo_ids(groups) == {"repost_b"}
    assert dedupe.canonical_map(groups) == {"repost_b": "orig_a"}


def _make_textured_image(seed: int, width: int = 800, height: int = 600) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    for _ in range(180):
        x = int(rng.integers(20, width - 20))
        y = int(rng.integers(20, height - 20))
        r = int(rng.integers(6, 28))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), r, color, -1)
        else:
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), color, 2)
        cv2.putText(
            img,
            str(int(rng.integers(0, 99))),
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
    return img


def test_image_sift_duplicates_and_no_chaining():
    img_full = _make_textured_image(seed=10, width=900, height=700)
    # Cropped and downscaled duplicate of img_full
    crop = img_full[60:640, 80:820]
    img_copy = cv2.resize(crop, (555, 435), interpolation=cv2.INTER_AREA)
    img_diff = _make_textured_image(seed=99, width=900, height=700)

    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        p_full = d / "full.png"
        p_copy = d / "copy.png"
        p_diff = d / "diff.png"
        cv2.imwrite(str(p_full), img_full)
        cv2.imwrite(str(p_copy), img_copy)
        cv2.imwrite(str(p_diff), img_diff)

        groups = dedupe.find_duplicates(
            image_paths={"full": p_full, "copy": p_copy, "diff": p_diff},
            use_images=True,
            min_good_matches=25,
            min_inliers=25,
        )
        assert len(groups) == 1
        assert groups[0].canonical == "full"
        assert [c.photo_id for c in groups[0].copies] == ["copy"]

    # Non-chaining test: A matches B and B matches C, but A does NOT match C.
    # If A is highest-priority canonical, C must NOT be grouped with A transitively.
    rng = np.random.default_rng(15)
    pts_ab = rng.uniform(100.0, 900.0, size=(6, 2))
    pts_bc = rng.uniform(100.0, 900.0, size=(6, 2))
    mf_a = marks.load_mark_file(
        {
            "photo": "a_orig",
            "set": "s1",
            "width": 1200,
            "height": 900,
            "points": {f"A{i}": {"x": float(p[0]), "y": float(p[1]), "visible": True} for i, p in enumerate(pts_ab)},
        }
    )
    mf_b1 = marks.load_mark_file(
        {
            "photo": "b_mid",
            "set": "s1",
            "width": 1000,
            "height": 750,
            "points": {f"A{i}": {"x": float(0.8 * p[0]), "y": float(0.8 * p[1]), "visible": True} for i, p in enumerate(pts_ab)},
        }
    )
    mf_b2 = marks.load_mark_file(
        {
            "photo": "b_mid",
            "set": "s2",
            "width": 1000,
            "height": 750,
            "points": {f"B{i}": {"x": float(p[0]), "y": float(p[1]), "visible": True} for i, p in enumerate(pts_bc)},
        }
    )
    mf_c = marks.load_mark_file(
        {
            "photo": "c_far",
            "set": "s2",
            "width": 800,
            "height": 600,
            "points": {f"B{i}": {"x": float(0.75 * p[0]), "y": float(0.75 * p[1]), "visible": True} for i, p in enumerate(pts_bc)},
        }
    )
    chained = dedupe.find_duplicates(
        mark_files=[mf_a, mf_b1, mf_b2, mf_c],
        use_images=False,
        source_priority=lambda pid: 0 if pid == "a_orig" else 1,
    )
    assert len(chained) == 1
    assert chained[0].canonical == "a_orig"
    assert [c.photo_id for c in chained[0].copies] == ["b_mid"]


def test_dedupe_no_double_prefix():
    rng = np.random.default_rng(21)
    pts = rng.uniform(100.0, 900.0, size=(6, 2))
    mf1 = marks.load_mark_file(
        {
            "photo": "orig",
            "set": "s1",
            "width": 1200,
            "height": 900,
            "points": {f"P{i}": {"x": float(p[0]), "y": float(p[1]), "visible": True} for i, p in enumerate(pts)},
        },
        id_prefix="s1",
    )
    mf2 = marks.load_mark_file(
        {
            "photo": "scaled",
            "set": "s1",
            "width": 800,
            "height": 600,
            "points": {f"P{i}": {"x": float(0.65 * p[0]), "y": float(0.65 * p[1]), "visible": True} for i, p in enumerate(pts)},
        }
    )
    matches = dedupe.detect_mark_duplicates([mf1, mf2], min_common=5)
    assert ("orig", "scaled") in matches
