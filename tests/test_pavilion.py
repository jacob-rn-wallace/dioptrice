"""End-to-end known-answer test: a multi-primitive pavilion with a dome seen only by its horizon.

Scene (own synthetic design, millimetres, y up): a main hall (box) with a gable roof (wedge),
a bay window (bay) on its front, a tower (box) with a spire (pyramid) on one side, and a wing
(box) topped by a dome (half sphere) on the other. All parts are related by Facade's
bounding-box ``place`` relation. Six cameras are random (focal lengths 1500 to 2600 px, off-centre
principal points). Straight edges are marked as segments; the dome is marked ONLY by points on
its horizon. One dimension (``main_h``) is held fixed as the metric anchor; every other
dimension, including the dome radius, is recovered and compared with truth.

Simplification (stated, not hidden): about 60 percent of the edges that are fully in frame are
observed, chosen at random, including edges a real photograph would hide behind the building.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import synthetic  # noqa: E402
from dioptrice import bundle, marks, model  # noqa: E402

TRUTH = {
    "main_w": 300.0,
    "main_h": 120.0,  # held fixed (metric anchor)
    "main_d": 190.0,
    "roof_h": 65.0,
    "bay_x0": 56.0,
    "bay_z0": 24.0,
    "bay_x1": 34.0,
    "bay_z1": 22.0,
    "tower_w": 88.0,
    "tower_h": 195.0,
    "tower_dz": 15.0,  # tower offset along z (free, positive)
    "spire_h": 85.0,
    "wing_w": 104.0,
    "wing_h": 95.0,
    "dome_r": 48.0,
}
GUESS_FACTOR = {k: 1.15 for k in TRUTH}  # start every unknown 15 percent too large


def _spec_dict() -> dict:
    dims = {k: (v if k == "main_h" else None) for k, v in TRUTH.items()}
    guess = {k: TRUTH[k] * GUESS_FACTOR[k] for k in TRUTH if k != "main_h"}
    top_on = {"x": ["CTR", "CTR"], "y": ["MIN", "MAX"], "z": ["CTR", "CTR"]}
    return {
        "name": "pavilion",
        "dims": dims,
        "guess": guess,
        "primitives": {
            "main": {"type": "box", "size": ["main_w", "main_h", "main_d"]},
            "roof": {"type": "wedge", "size": ["main_w", "roof_h", "main_d"], "place": {"to": "main", **top_on}},
            "bay": {
                "type": "bay",
                "params": {"x0": "bay_x0", "z0": "bay_z0", "x1": "bay_x1", "z1": "bay_z1", "y": "main_h"},
                "place": {"to": "main", "x": ["CTR", "CTR"], "y": ["MIN", "MIN"], "z": ["MIN", "MAX"]},
            },
            "tower": {
                "type": "box",
                "size": ["tower_w", "tower_h", "tower_w"],
                "place": {"to": "main", "x": ["MIN", "MAX"], "y": ["MIN", "MIN"], "z": {"offset": "tower_dz"}},
            },
            "spire": {
                "type": "pyramid",
                "size": ["tower_w", "spire_h", "tower_w"],
                "place": {"to": "tower", **top_on},
            },
            "wing": {
                "type": "box",
                "size": ["wing_w", "wing_h", "wing_w"],
                "place": {"to": "main", "x": ["MAX", "MIN"], "y": ["MIN", "MIN"], "z": ["CTR", "CTR"]},
            },
            "dome": {"type": "dome", "params": {"radius": "dome_r"}, "place": {"to": "wing", **top_on}},
        },
        "instances": ["PAV"],
        "features": [],
    }


def _horizon_points(cam, centre, radius, up, n, rng, noise_px):
    """Noisy pixel clicks along the part of the true horizon that lies on the hemisphere."""
    C = cam.centre
    v = C - centre
    D = float(np.linalg.norm(v))
    w = v / D
    p0 = centre + w * radius * radius / D
    rho = radius * math.sqrt(1.0 - radius * radius / D / D)
    a = np.cross(w, [0.0, 0.0, 1.0] if abs(w[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(w, a)
    thetas = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    ring = np.array([p0 + rho * (math.cos(t) * a + math.sin(t) * b) for t in thetas])
    ok = ((ring - centre) @ up) > 0.15 * radius  # on the curved dome, clear of the base rim
    cand = ring[ok]
    if len(cand) < n:
        return None
    pick = cand[np.linspace(0, len(cand) - 1, n).astype(int)]
    uv, z = synthetic.project_points(cam, pick)
    if np.any(z <= 1.0) or np.any(uv[:, 0] < 0) or np.any(uv[:, 0] >= cam.width) or np.any(uv[:, 1] < 0) or np.any(uv[:, 1] >= cam.height):
        return None
    uv = uv + rng.normal(0.0, noise_px, size=uv.shape)
    return [{"x": float(p[0]), "y": float(p[1])} for p in uv], np.asarray(z, float)


def _build(seed: int, n_cameras: int, noise_px: float, with_limbs: bool, drop_prob: float = 0.0):
    spec = model.load_model_spec(_spec_dict())
    truth = {**spec.initial_dims(), **{k: v for k, v in TRUTH.items()}}
    ed = {
        model.feature_id("PAV", pn, ek): seg for (pn, ek), seg in model.model_edges(spec, truth).items()
    }
    cloud = np.array([seg[0] for seg in ed.values()])
    cams = synthetic.make_random_cameras(
        cloud, n_cameras=n_cameras, seed=seed, focal_range=(1500.0, 2600.0), pp_frac=0.03
    )
    # Occlusion-aware: only the part of an edge that is visible (not hidden behind other blocks) is marked.
    obs = synthetic.observe_scene(
        cams, {}, ed, noise_px=noise_px, seed=seed + 1, drop_prob=drop_prob,
        occluders=synthetic.scene_triangles(spec, truth),
    )
    others = synthetic.scene_triangles(spec, truth, exclude=("dome",))
    c, r, up = model.model_limbs(spec, truth)[("dome", "limb")]
    lid = model.feature_id("PAV", "dome", model.LIMB_FEATURE)
    rng = np.random.default_rng(seed + 2)
    n_limb_cams = 0
    for cam in cams:
        if with_limbs:
            got = _horizon_points(cam, c, r, up, 8, rng, noise_px)
            pts = None
            if got is not None:  # drop clicks whose line of sight is blocked by another block
                pts, zs = got
                keep = synthetic.visible_clicks(cam, np.array([[q["x"], q["y"]] for q in pts]), others, zs)
                pts = [q for q, k in zip(pts, keep) if k]
                pts = pts if len(pts) >= 4 else None
            if pts is not None:
                obs[cam.name]["edges"][lid] = {"visible": True, "pending": False, "points": pts}
                n_limb_cams += 1
    mfs = [marks.load_mark_file(obs[cam.name], photo_id=cam.name, feature_set="pav") for cam in cams]
    return spec, truth, mfs, n_limb_cams


def run_case(seed=21, n_cameras=6, noise_px=0.8, with_limbs=True):
    spec, truth, mfs, n_limb = _build(seed, n_cameras, noise_px, with_limbs)
    res = bundle.solve_model_bundle(spec, mfs)
    return spec, truth, res, n_limb


def test_pavilion_dimensions_are_accurate_or_flagged_with_occlusion_and_dome_horizons():
    """With hidden edges removed some dimensions (the small bay) are under-observed: they must be flagged."""
    spec, truth, res, n_limb = run_case()
    assert n_limb >= 3, f"scene must show the dome horizon in at least 3 photographs, got {n_limb}"
    assert res.limb_rms_px2000 is not None and res.limb_rms_px2000 < 3.0
    assert res.edge_rms_px2000 is not None and res.edge_rms_px2000 < 3.0
    syms = spec.free_symbols()
    assert not synthetic.calibration_problems(res, truth, syms), synthetic.calibration_problems(res, truth, syms)
    # the well-observed blocks are recovered (tolerance 2 mm or 4 percent, chosen after measuring)
    for sym in ("main_w", "main_d", "roof_h", "tower_w", "tower_h", "spire_h", "wing_w", "wing_h", "dome_r"):
        assert sym not in synthetic.flagged_symbols(res, [sym]), f"{sym} should be well determined"
        assert abs(res.dims[sym] - truth[sym]) < 0.04 * truth[sym] + 2.0, (sym, res.dims[sym], truth[sym])


def test_dome_radius_is_reported_undetermined_without_horizon_marks():
    spec, truth, res, _ = run_case(with_limbs=False)
    assert math.isinf(res.sd["dome_r"])
    assert any("dome_r" in w and "NOT determined" in w for w in res.warnings)
    # everything the edges do see is still recovered
    for sym in ("main_w", "tower_h", "wing_w"):
        assert abs(res.dims[sym] - truth[sym]) < 0.05 * truth[sym] + 2.0
