"""Tests for the wedge, pyramid, bay and dome primitives, the ``place`` relation and dome horizons."""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dioptrice import bundle, model  # noqa: E402


def _stack_spec() -> dict:
    return {
        "name": "stack",
        "dims": {"w": 100.0, "h": 40.0, "d": 60.0, "rh": 25.0, "dz": None, "r": 20.0},
        "guess": {"dz": 5.0},
        "primitives": {
            "a": {"type": "box", "size": ["w", "h", "d"]},
            "roof": {
                "type": "wedge",
                "size": ["w", "rh", "d"],
                "place": {"to": "a", "x": ["CTR", "CTR"], "y": ["MIN", "MAX"], "z": ["CTR", "CTR"]},
            },
            "side": {
                "type": "box",
                "size": [30.0, 20.0, 30.0],
                "place": {
                    "to": "a",
                    "x": ["MIN", "MAX"],
                    "y": ["MIN", "MIN"],
                    "z": {"offset": "dz"},
                },
            },
            "dome": {
                "type": "dome",
                "params": {"radius": "r"},
                "place": {"to": "side", "x": ["CTR", "CTR"], "y": ["MIN", "MAX"], "z": ["CTR", "CTR"]},
            },
        },
        "instances": ["S"],
        "features": [["roof", "k-"], ["roof", "k+"], ["dome", "apex"]],
    }


def test_extents_of_new_kinds():
    spec = model.load_model_spec(
        {
            "dims": {"x0": 50.0, "x1": 30.0, "z0": 20.0, "z1": 10.0, "y": 80.0, "r": 25.0},
            "primitives": {
                "bay": {"type": "bay", "params": {"x0": "x0", "z0": "z0", "x1": "x1", "z1": "z1", "y": "y"}},
                "dome": {"type": "dome", "params": {"radius": "r"}},
                "pyr": {"type": "pyramid", "size": [10, 20, 30]},
            },
        }
    )
    d = spec.initial_dims()
    assert np.allclose(model.primitive_size(spec, d, "bay"), [100.0, 80.0, 30.0])
    assert np.allclose(model.primitive_size(spec, d, "dome"), [50.0, 25.0, 50.0])
    assert np.allclose(model.primitive_size(spec, d, "pyr"), [10.0, 20.0, 30.0])


def test_place_relation_matches_hand_computation():
    spec = model.load_model_spec(_stack_spec())
    d = spec.initial_dims()
    d["dz"] = 7.0
    fr = model.primitive_frames(spec, d)
    # roof sits on top of a: centre height = h/2 + rh/2
    assert np.allclose(fr["roof"][1], [0.0, 20.0 + 12.5, 0.0])
    # side: its MIN x at a's MAX x -> centre x = w/2 + 15; y MIN/MIN -> -20 + 10; z free offset dz
    assert np.allclose(fr["side"][1], [50.0 + 15.0, -20.0 + 10.0 + 0.0 - 0.0, 7.0])
    # dome stands on side's top: sphere centre is on the side's top face, dome apex r above it
    c, r, up = model.dome_sphere(spec, d, "dome", fr)
    assert abs(r - 20.0) < 1e-12 and np.allclose(up, [0, 1, 0])
    assert np.allclose(c, [65.0, -10.0 + 10.0, 7.0])  # side top face centre height = -10 + 20
    apex = model.model_points(spec, d)[("dome", "apex")]
    assert np.allclose(apex, c + [0.0, r, 0.0])


def test_faceted_primitives_vertices_and_edges():
    spec = model.load_model_spec(_stack_spec())
    d = spec.initial_dims()
    d["dz"] = 7.0
    ed = model.model_edges(spec, d)
    assert sum(1 for (pn, _) in ed if pn == "roof") == 9
    pts = model.model_points(spec, d)
    ridge = pts[("roof", "k+")] - pts[("roof", "k-")]
    assert np.allclose(ridge, [100.0, 0.0, 0.0])
    # the ridge edge (e4) joins the two ridge ends
    p0, p1 = ed[("roof", "e4")]
    assert np.allclose(p1 - p0, ridge)

    bay = model.load_model_spec(
        {
            "dims": {"x0": 50.0, "x1": 30.0, "z0": 20.0, "z1": 10.0, "y": 80.0},
            "primitives": {
                "b": {"type": "bay", "params": {"x0": "x0", "z0": "z0", "x1": "x1", "z1": "z1", "y": "y"}}
            },
            "features": [["b", "p0"], ["b", "p3"], ["b", "q4"]],
        }
    )
    bd = bay.initial_dims()
    bp = model.model_points(bay, bd)
    assert np.allclose(bp[("b", "p0")], [-50.0, -40.0, -15.0])  # back-left, bottom
    assert np.allclose(bp[("b", "p3")], [30.0, -40.0, 15.0])  # front-right, bottom
    assert np.allclose(bp[("b", "q4")], [-30.0, 40.0, 15.0])  # front-left, top
    assert len([k for k in model.model_edges(bay, bd)]) == 18
    assert all(len(f) >= 3 for f in model.primitive_faces(bay, bd, "b"))


def test_dome_has_no_edges_and_limb_geometry():
    spec = model.load_model_spec(_stack_spec())
    d = spec.initial_dims()
    d["dz"] = 7.0
    assert not [k for k in model.model_edges(spec, d) if k[0] == "dome"]
    limbs = model.model_limbs(spec, d)
    assert list(limbs) == [("dome", "limb")]
    c, r, up = limbs[("dome", "limb")]
    cam_c = c + np.array([0.0, 60.0, 150.0])
    # points exactly on the horizon: residual ~0; a point pushed outward: positive
    R = np.eye(3)
    t = -R @ cam_c
    f, cx, cy = 1500.0, 1200.0, 900.0
    # camera looks down +z in its own frame: build a look-at so the sphere is in front
    z = (c - cam_c) / np.linalg.norm(c - cam_c)
    x = np.cross([0.0, -1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    t = -R @ cam_c
    D = np.linalg.norm(c - cam_c)
    ang = math.asin(r / D)
    # a horizon ray in the camera frame: rotate the centre direction by ang about camera x-axis
    s_cam = R @ (c - cam_c)
    s_dir = s_cam / np.linalg.norm(s_cam)
    for sign in (1.0, -1.0):
        rot = np.array(
            [[1, 0, 0], [0, math.cos(sign * ang), -math.sin(sign * ang)], [0, math.sin(sign * ang), math.cos(sign * ang)]]
        )
        ray = rot @ s_dir
        px = np.array([cx + f * ray[0] / ray[2], cy + f * ray[1] / ray[2]])
        assert abs(bundle.dome_limb_residual(R, t, f, cx, cy, c, r, px)) < 1e-6
        pc = np.array([cx + f * s_cam[0] / s_cam[2], cy + f * s_cam[1] / s_cam[2]])
        away = (px - pc) / np.linalg.norm(px - pc)
        # a click 6 px further from the sphere's projected centre lies outside the silhouette (positive),
        # and 6 px nearer lies inside (negative); the residual is about +-6 px
        outside = bundle.dome_limb_residual(R, t, f, cx, cy, c, r, px + 6.0 * away)
        inside = bundle.dome_limb_residual(R, t, f, cx, cy, c, r, px - 6.0 * away)
        assert 4.0 < outside < 8.0 and -8.0 < inside < -4.0
    # camera inside the sphere is penalised, not NaN
    assert bundle.dome_limb_residual(np.eye(3), -c, f, cx, cy, c, r, np.array([cx, cy])) >= 1e3

    # validity: horizon above the base plane vs below it
    assert model.dome_limb_valid(cam_c, c + np.array([0.0, 0.5 * r, 0.0]) - cam_c, c, r, up) is True
    below = np.array([0.0, 60.0, 150.0])
    low_cam = c + np.array([0.0, -10.0, 150.0])  # camera below the base plane looks up at the lower half
    assert model.dome_limb_valid(low_cam, c - low_cam + np.array([0.0, -0.9 * r, 0.0]), c, r, up) is False
    del below


def test_invalid_specs_are_rejected_honestly():
    base = _stack_spec()

    both = {**base, "primitives": {**base["primitives"]}}
    both["primitives"]["roof"] = {
        **base["primitives"]["roof"],
        "attach": {"to": "a", "parent_face": "f+y", "self_face": "f-y"},
    }
    for bad in (
        both,
        {**base, "primitives": {**base["primitives"], "dome": {"type": "dome", "size": [1, 2, 3]}}},
        {
            **base,
            "primitives": {
                **base["primitives"],
                "roof": {
                    "type": "wedge",
                    "size": ["w", "rh", "d"],
                    "place": {"to": "a", "x": ["CTR", "MEDIAN"]},
                },
            },
        },
        {
            **base,
            "primitives": {
                **base["primitives"],
                "roof": {"type": "wedge", "size": ["w", "rh", "d"], "place": {"to": "a", "x": {"self": "MIN"}}},
            },
        },
    ):
        raised = False
        try:
            model.load_model_spec(bad)
        except model.ModelError:
            raised = True
        assert raised

    cyc = {**base, "primitives": {**base["primitives"]}}
    cyc["primitives"]["a"] = {"type": "box", "size": ["w", "h", "d"], "place": {"to": "roof"}}
    raised = False
    try:
        model.load_model_spec(cyc)
    except model.ModelError:
        raised = True
    assert raised
