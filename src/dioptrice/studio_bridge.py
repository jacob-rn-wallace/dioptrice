"""Bridge between Dioptrice Studio's project JSON and the Python bundle solver.

The Studio (a browser app) keeps its own model: blocks with bounding-box relations,
a symbol table, Y-up cameras that look down -Z, and marked 2D segments linked to
block edges by ``(block, edge index)``. This module converts that project into a
``ModelSpec`` plus mark files, runs ``bundle.solve_model_bundle`` and converts the
answer back, so the Studio gets dimensions with standard deviations, honest
"not determined" flags and recovered cameras.

Frames and conventions:
- The Studio world frame is used unchanged: right-handed, +Y up, ground plane at
  ``y = 0``. The ground plane becomes a zero-thickness root box, so every model
  coordinate equals the Studio world coordinate and no instance pose is solved.
- Studio camera frame: +X right, +Y up, looking down -Z. Library camera frame:
  +X right, +Y down, +Z forward, so ``R_lib = diag(1, -1, -1) @ R_view``.
- Studio Euler angles are ``R_camera_to_world = Ry(RY) Rx(RX) Rz(RZ)`` in degrees.
- Pixels are top-left origin in both; the Studio principal point ``(u0, v0)`` is an
  absolute pixel, the library one is an offset from the image centre.
- Units are whatever the Studio uses (its symbols are unit-less); results come back
  in the same units. One symbol must be locked (``isConst``) to fix the scale.
  Internally every length is multiplied by a power of ten so the model is a few hundred
  units across, the range the library's solver (tuned for millimetres) expects; results
  are scaled back.

Honest limits (reported to the caller, never hidden):
- Free (3-DOF) rotations are not supported by the library yet and are rejected with
  the names of the blocks. A single-axis twirl is supported (see below).
- Dome, cylinder and cone have no straight edges: they are observed through horizon
  (outline) points, ``cameras[].limbs = [{blockId, points: [{x, y}, ...]}]``. Without
  horizon marks their dimensions are reported as not determined. Marks linked to the
  ground plane, or to the mesh edges of an old faceted dome, are dropped and counted.
- Single-axis twirl is solved for box, wedge, pyramid, cylinder and cone blocks (angle in degrees, reported in
  ``angles`` with sd and status; a locked twirl stays fixed); free rotations and a twirl on a bay or dome are
  rejected. Per-camera locks and a ``dome_h`` height are ignored. Radial distortion is solved only when the
  payload sets ``distortion`` to ``"k1"`` or ``"k1k2"`` (optional ``distortion_prior``, default 0.1);
  the Studio's ``k1``/``k2`` (radius normalised by 768 px) are converted to and from the library's
  (half image diagonal) and returned in ``cameras[].intr`` with ``k_sd``.
- A bay's extents assume ``x0 >= x1``, as the Studio's own mesh does.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import cv2
import numpy as np

from dioptrice import bundle, linkaudit, marks, model

INSTANCE = "STUDIO"
GROUND = "ground_plane"
_D = np.diag([1.0, -1.0, -1.0])
_NAME = re.compile(r"^[A-Za-z_]\w*$")
_SUPPORTED = ("box", "wedge", "pyramid", "bay", "dome", "cylinder", "cone")
_ROUND = ("dome", "cylinder", "cone")  # observed through horizon (outline) points


class BridgeError(ValueError):
    """Raised when a Studio project cannot be converted or solved, with a reason for the user."""


# --------------------------------------------------------------------- rotations


def studio_rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Camera-to-world rotation ``Ry(ry) Rx(rx) Rz(rz)`` of the Studio's Euler convention."""
    rx, ry, rz = (math.radians(v) for v in (rx_deg, ry_deg, rz_deg))
    cx, sx, cy, sy, cz, sz = (
        math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz),
    )
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return Ry @ Rx @ Rz


def studio_euler_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of ``studio_rotation``: ``(RX, RY, RZ)`` in degrees (``|RX| < 90``)."""
    rx = math.asin(max(-1.0, min(1.0, -float(R[1, 2]))))
    ry = math.atan2(float(R[0, 2]), float(R[2, 2]))
    rz = math.atan2(float(R[1, 0]), float(R[1, 1]))
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def camera_to_studio(rvec: np.ndarray, t: np.ndarray) -> dict[str, float]:
    """Library camera ``(rvec, t)`` as Studio extrinsics ``{X, Y, Z, RX, RY, RZ}``."""
    R = cv2.Rodrigues(np.asarray(rvec, dtype=float))[0]
    C = -R.T @ np.asarray(t, dtype=float)
    rx, ry, rz = studio_euler_deg(R.T @ _D)
    return {"X": float(C[0]), "Y": float(C[1]), "Z": float(C[2]), "RX": rx, "RY": ry, "RZ": rz}


def studio_to_camera(ext: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Studio extrinsics as a library camera ``(rvec, t)`` (inverse of ``camera_to_studio``)."""
    Rcw = studio_rotation(ext["RX"], ext["RY"], ext["RZ"])
    R = _D @ Rcw.T
    C = np.array([ext["X"], ext["Y"], ext["Z"]], dtype=float)
    return cv2.Rodrigues(R)[0].ravel(), -R @ C


# --------------------------------------------------------------------- model


def _check_name(name: str) -> str:
    if not _NAME.match(name):
        raise BridgeError(f"Name {name!r} is not usable by the solver (letters, digits, underscore only)")
    return name


_TWIRL_TYPES = ("box", "wedge", "pyramid", "cylinder", "cone")


def twirl_angle_name(block_id: str) -> str:
    """Library angle symbol of a block's twirl."""
    return f"{block_id}_twirl"


def working_scale(world_edges: Mapping[str, Any]) -> float:
    """Power of ten that makes the model a few hundred units across (1 if it already is)."""
    extent = 0.0
    for bid, edges in world_edges.items():
        if bid != GROUND:
            for pair in edges:
                extent = max(extent, max(abs(float(c)) for p in pair for c in p))
    if extent <= 0.0:
        return 1.0
    return float(10.0 ** round(math.log10(300.0 / extent)))


def _place(rel: Mapping[str, Any], parent: str, k: float) -> dict[str, Any]:
    place: dict[str, Any] = {"to": parent}
    for ax in "xyz":
        r = rel[f"t{ax}"]
        if r.get("constrained", True):
            place[ax] = {"self": str(r["blockBound"]), "parent": str(r["parentBound"])}
        else:
            # The Studio puts the child's local origin (centre in x and z, base in y) at
            # ``value`` from the parent's local origin, which is MIN in y and CTR in x, z.
            b = "MIN" if ax == "y" else "CTR"
            place[ax] = {"self": b, "parent": b, "offset": k * float(r.get("value", 0.0))}
    return place


def build_spec(
    symbols: Mapping[str, Any], blocks: Mapping[str, Any], notes: list[str], k: float = 1.0
) -> model.ModelSpec:
    """Convert Studio symbols and blocks into a ``ModelSpec`` (no point features).

    ``k`` multiplies every length (see ``working_scale``).
    """
    unsupported = [
        bid for bid, b in blocks.items() if bid != GROUND and not b.get("relation", {}).get("axisAligned", True)
    ]
    if unsupported:
        raise BridgeError(
            "Free rotations are not supported by the backend solver yet "
            f"(blocks: {', '.join(unsupported)}). Use axis-aligned relations or a single-axis twirl, "
            "or the browser solver."
        )
    no_twirl = [
        bid for bid, b in blocks.items()
        if bid != GROUND and b.get("relation", {}).get("twirl", {}).get("enabled", False)
        and b.get("type") not in _TWIRL_TYPES
    ]
    if no_twirl:
        raise BridgeError(
            "Twirl is supported for box, wedge, pyramid, cylinder and cone blocks, not for "
            + ", ".join(f"{bid} ({blocks[bid].get('type')})" for bid in no_twirl) + "."
        )
    used: list[str] = []
    angles: dict[str, Any] = {}
    prims: dict[str, Any] = {}

    def sym(name: str) -> str:
        _check_name(name)
        if name not in symbols:
            raise BridgeError(f"Block parameter refers to unknown symbol {name!r}")
        if name not in used:
            used.append(name)
        return name

    for bid, b in blocks.items():
        _check_name(bid)
        t, p = b.get("type"), b.get("params", {})
        if bid == GROUND:
            prims[bid] = {"type": "box", "size": [24.0 * k, 0.0, 24.0 * k]}
            continue
        if t not in _SUPPORTED:
            raise BridgeError(f"Block {bid!r} has type {t!r}, which the backend does not support")
        if t in ("box", "wedge", "pyramid"):
            # Studio x and z are half extents, y is the full height
            prim: dict[str, Any] = {
                "type": t,
                "size": [f"2*{sym(p['x'])}", sym(p["y"]), f"2*{sym(p['z'])}"],
            }
        elif t == "bay":
            prim = {"type": "bay", "params": {k: sym(p[k]) for k in ("x0", "z0", "x1", "z1", "y")}}
        elif t == "cylinder":
            prim = {"type": "cylinder", "params": {"radius": sym(p["radius"]), "height": sym(p["height"])}}
        elif t == "cone":
            prim = {
                "type": "cone",
                "params": {k: sym(p[k]) for k in ("radius", "top_radius", "height")},
            }
        else:  # dome
            prim = {"type": "dome", "params": {"radius": sym(p["radius"])}}
            if "height" in p:
                notes.append(
                    f"Dome {bid!r}: the backend models a half sphere with one radius; "
                    f"height symbol {p['height']!r} is ignored."
                )
        tw = b.get("relation", {}).get("twirl", {})
        if tw.get("enabled", False):
            aname = twirl_angle_name(bid)
            if aname in symbols:
                raise BridgeError(f"Symbol {aname!r} clashes with the angle of block {bid!r}'s twirl")
            ang = float(tw.get("angle", 0.0))
            angles[aname] = (
                ang if tw.get("isConst", False)
                else {"guess": max(-179.0, min(179.0, ang)), "min": -180.0, "max": 180.0}
            )
            # The Studio turns a block about its own origin (base centre) and places it by the
            # bounds of the turned shape: pivot f-y and a rotated-bbox placement.
            prim["rotate"] = {"axis": str(tw.get("axis", "Y")).lower(), "angle": aname, "pivot": "f-y"}
        if b.get("parentId"):
            if b["parentId"] not in blocks:
                raise BridgeError(f"Block {bid!r} has unknown parent {b['parentId']!r}")
            prim["place"] = _place(b["relation"], b["parentId"], k)
            if tw.get("enabled", False):
                prim["place"]["rotated_bbox"] = True
        prims[bid] = prim

    dims: dict[str, float | None] = {}
    guess: dict[str, float] = {}
    for name in used:
        s = symbols[name]
        v = k * float(s["value"])
        # a locked symbol may be 0 (a cone's top radius); free symbols are solved in log space
        if v < 0.0 or (v == 0.0 and not s.get("isConst", False)):
            raise BridgeError(f"Symbol {name!r} must be positive, got {float(s['value'])}")
        if s.get("isConst", False):
            dims[name] = v
        else:
            dims[name], guess[name] = None, v
    if all(v is None for v in dims.values()):
        notes.append("No symbol is locked: the scale is fixed to the first free symbol (an arbitrary unit).")
    return model.parse_model_spec(
        {
            "name": "studio",
            "dims": dims,
            "guess": guess,
            "primitives": prims,
            "angles": angles,
            "instances": [INSTANCE],
            "features": [],
        }
    )


def match_edges(
    spec: model.ModelSpec,
    world_edges: Mapping[str, Any],
    wanted: set[tuple[str, int]],
) -> tuple[dict[tuple[str, int], str], list[tuple[str, int]]]:
    """Map Studio ``(block, edge index)`` to library edge keys by comparing 3D endpoints.

    Both models are evaluated at the Studio's current symbol values, so matching
    edges coincide. Only edges that carry marks (``wanted``) must match.
    """
    lib = model.model_edges(spec, spec.initial_dims())
    scale = max(1.0, max(float(np.max(np.abs(np.asarray(p)))) for pair in lib.values() for p in pair))
    mapping: dict[tuple[str, int], str] = {}
    missing: list[tuple[str, int]] = []
    for bid, j in sorted(wanted):
        edges = world_edges.get(bid)
        if edges is None or j >= len(edges):
            missing.append((bid, j))
            continue
        a, b = np.asarray(edges[j][0], dtype=float), np.asarray(edges[j][1], dtype=float)
        best: tuple[float, str] | None = None
        for (pn, ek), (p0, p1) in lib.items():
            if pn != bid:
                continue
            d = min(
                float(np.linalg.norm(a - p0) + np.linalg.norm(b - p1)),
                float(np.linalg.norm(a - p1) + np.linalg.norm(b - p0)),
            )
            if best is None or d < best[0]:
                best = (d, ek)
        if best is not None and best[0] <= 1e-4 * scale:
            mapping[(bid, j)] = best[1]
        else:
            missing.append((bid, j))
    return mapping, missing


# --------------------------------------------------------------------- solve


def prepare_problem(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a Studio payload into a spec, mark files and camera seeds (no solving).

    ``payload`` keys: ``symbols`` (name -> {value, isConst}), ``blocks`` (id -> {type,
    parentId, params, relation}), ``cameras`` (list of {id, width, height, ext, intr,
    locks, features: [{x1, y1, x2, y2, corr: {blockId, edgeIndex}}]}) and
    ``world_edges`` (block id -> list of [p0, p1] world endpoints, indexed by edge index).
    Optional ``seed_cameras``: ``"auto"`` (default) tries a start from scratch (Facade section 5.4.3)
    and a start from the Studio's camera poses and focal lengths and keeps the better fit; true or
    false forces one of them.
    """
    for key in ("symbols", "blocks", "cameras", "world_edges"):
        if key not in payload:
            raise BridgeError(f"Payload is missing {key!r}")
    symbols, blocks = payload["symbols"], payload["blocks"]
    notes: list[str] = []
    k = working_scale(payload["world_edges"])
    spec = build_spec(symbols, blocks, notes, k)
    scaled_edges = {
        bid: [[[k * float(c) for c in p] for p in pair] for pair in edges]
        for bid, edges in payload["world_edges"].items()
    }

    # ---- marks
    wanted: set[tuple[str, int]] = set()
    dropped = {"dome": 0, "ground": 0, "unlinked": 0}
    for cam in payload["cameras"]:
        for f in cam.get("features", []):
            corr = f.get("corr")
            if not corr:
                dropped["unlinked"] += 1
                continue
            bid = corr["blockId"]
            if bid == GROUND:
                dropped["ground"] += 1
            elif blocks.get(bid, {}).get("type") == "dome":
                dropped["dome"] += 1
            else:
                wanted.add((bid, int(corr["edgeIndex"])))
    mapping, missing = match_edges(spec, scaled_edges, wanted)
    if missing:
        raise BridgeError(
            "Could not match these Studio edges to backend model edges (block:index): "
            + ", ".join(f"{b}:{j}" for b, j in missing[:6])
        )
    if dropped["dome"]:
        notes.append(
            f"{dropped['dome']} mark(s) on the dome mesh were ignored: the backend observes a dome "
            "through its horizon, and the Studio has no horizon tool yet."
        )
    if dropped["ground"]:
        notes.append(f"{dropped['ground']} mark(s) on ground-plane edges were ignored.")
    if dropped["unlinked"]:
        notes.append(f"{dropped['unlinked']} mark(s) not linked to a model edge were ignored.")

    mfs: list[marks.MarkFile] = []
    focal: dict[str, float] = {}
    seeds: dict[str, bundle.CameraResult] = {}
    n_limbs = 0
    origin: dict[tuple[str, str], dict[str, Any]] = {}  # (photo, library edge id) -> Studio feature info
    n_links: dict[str, int] = {}
    for cam in payload["cameras"]:
        cid = str(cam["id"])
        edges: dict[str, Any] = {}
        for f in cam.get("features", []):
            corr = f.get("corr")
            if not corr:
                continue
            key = mapping.get((corr["blockId"], int(corr.get("edgeIndex", -1))))
            if key is None:
                continue
            eid = model.feature_id(INSTANCE, corr["blockId"], key)
            origin[(cid, eid)] = {"feature_id": f.get("id"), "block": corr["blockId"], "edge_index": int(corr["edgeIndex"])}
            edges[eid] = {
                "visible": True,
                "pending": False,
                "points": [
                    {"x": float(f["x1"]), "y": float(f["y1"])},
                    {"x": float(f["x2"]), "y": float(f["y2"])},
                ],
            }
        n_links[cid] = len(edges)
        for lb in cam.get("limbs", []):
            bid = lb.get("blockId")
            pts = lb.get("points", [])
            if blocks.get(bid, {}).get("type") not in _ROUND:
                notes.append(f"Camera {cid!r}: a horizon on {bid!r} was ignored (not a dome, cylinder or cone).")
            elif len(pts) < 3:
                notes.append(f"Camera {cid!r}: horizon on {bid!r} has {len(pts)} point(s); at least 3 are needed.")
            else:
                edges[model.feature_id(INSTANCE, bid, model.LIMB_FEATURE)] = {
                    "visible": True,
                    "pending": False,
                    "points": [{"x": float(q["x"]), "y": float(q["y"])} for q in pts],
                }
                n_limbs += 1
        if not edges:
            continue
        mfs.append(
            marks.load_mark_file(
                {"width": int(cam["width"]), "height": int(cam["height"]), "points": {}, "edges": edges},
                photo_id=cid,
                feature_set="studio",
            )
        )
        intr = cam.get("intr", {})
        w_px, h_px = int(cam["width"]), int(cam["height"])
        focal[cid] = float(intr.get("f", 0.0)) or 1.5 * max(w_px, h_px)
        ext = cam.get("ext")
        if ext:
            rvec, t = studio_to_camera({a: (k * float(ext[a]) if a in "XYZ" else float(ext[a])) for a in ("X", "Y", "Z", "RX", "RY", "RZ")})
            seeds[cid] = bundle.CameraResult(
                photo_id=cid, width=w_px, height=h_px, rvec=rvec, t=t, f_px=focal[cid], f_start_px=focal[cid],
                pp_offset=(float(intr.get("u0", w_px / 2.0)) - w_px / 2.0, float(intr.get("v0", h_px / 2.0)) - h_px / 2.0),
                rms_px2000=0.0, n_obs=len(edges), from_reference=False,
                **(
                    {
                        "k1": float(intr.get("k1", 0.0)) * studio_k_scale(w_px, h_px),
                        "k2": float(intr.get("k2", 0.0)) * studio_k_scale(w_px, h_px) ** 2,
                    }
                    if payload.get("distortion", "none") != "none" else {}
                ),
            )
        if any(cam.get("locks", {}).values()):
            notes.append(f"Camera {cid!r}: per-camera locks are ignored by the backend.")
        if (intr.get("k1") or intr.get("k2")) and payload.get("distortion", "none") == "none":
            notes.append(
                f"Camera {cid!r}: its k1/k2 are ignored; choose a distortion mode to solve for radial terms."
            )
    if not mfs:
        raise BridgeError("No marked edges are linked to model edges, so there is nothing to solve")
    return {
        "spec": spec, "k": k, "notes": notes, "mfs": mfs, "focal": focal, "seeds": seeds,
        "n_links": n_links, "n_limbs": n_limbs, "origin": origin, "mapping": mapping,
    }


def _options(payload: Mapping[str, Any], **kw: Any) -> bundle.BundleOptions:
    """Bundle options from the payload: ``distortion`` (none|k1|k1k2) and ``distortion_prior``."""
    return bundle.BundleOptions(
        distortion=str(payload.get("distortion", "none")),
        distortion_prior=float(payload.get("distortion_prior", 0.1)),
        distortion_min_marks=int(payload.get("distortion_min_marks", 15)),
        **kw,
    )


def studio_k_scale(width: int, height: int) -> float:
    """Factor ``s`` with ``k_library = k_studio * s`` for k1 (and ``s**2`` for k2).

    The Studio normalises the radius by a fixed 768 px; the library by half the image diagonal.
    """
    return (0.5 * math.hypot(width, height) / 768.0) ** 2


def solve_studio_project(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Solve a Studio project on the Python backend (payload as described in ``prepare_problem``)."""
    prob = prepare_problem(payload)
    symbols = payload["symbols"]
    spec, k, notes, mfs = prob["spec"], prob["k"], prob["notes"], prob["mfs"]
    focal, seeds, n_links, n_limbs = prob["focal"], prob["seeds"], prob["n_links"], prob["n_limbs"]
    def run(use_seeds: bool) -> bundle.ModelBundleResult:
        return bundle.solve_model_bundle(
            spec,
            mfs,
            fix_instance_poses=True,
            focal_guesses=focal,
            initial_cameras=seeds if use_seeds else None,
            options=_options(payload),
        )

    mode = payload.get("seed_cameras", "auto")
    can_seed = len(seeds) == len(mfs)
    try:
        if mode == "auto" and can_seed:
            # Neither start always converges within the iteration limit (a seeded start can stall on few
            # marks; a from-scratch start needs enough edges), so try both and keep the better fit.
            fits: dict[str, bundle.ModelBundleResult] = {}
            for name, flag in (("from scratch", False), ("from the Studio's poses", True)):
                try:
                    fits[name] = run(flag)
                except bundle.BundleError:
                    pass
            if not fits:
                raise bundle.BundleError("no start converged to a model")
            score = lambda r: r.stage_rms_px2000.get("B_all_cams_model", (0.0, math.inf))[1]  # noqa: E731
            how = min(fits, key=lambda k: score(fits[k]))
            res = fits[how]
            notes.append(
                f"Started {how}"
                + (f" (the other start fitted worse: {', '.join(f'{k} {score(v):.2f} px' for k, v in fits.items() if k != how)})" if len(fits) > 1 else "")
                + "."
            )
        else:
            use_seeds = bool(mode) and mode != "auto" and can_seed
            res = run(use_seeds)
            notes.append(
                "Started from the Studio's camera poses." if use_seeds
                else "Camera poses were estimated from scratch (Facade section 5.4.3)."
            )
    except bundle.BundleError as exc:
        raise BridgeError(f"Solver could not start: {exc}") from exc

    # ---- audit of the straight-edge links (mark identity is the main failure mode)
    audit_out: dict[str, Any] = {"enabled": False, "excluded": [], "suspect": [], "rounds": 0, "warnings": []}
    if payload.get("audit_links", True):
        def resolve(files: list[marks.MarkFile], prev: bundle.ModelBundleResult) -> bundle.ModelBundleResult:
            return bundle.solve_model_bundle(
                spec, files, fix_instance_poses=True, focal_guesses=focal,
                initial_dims=prev.dims, initial_cameras=prev.cameras,
                options=_options(payload, max_nfev=30),  # warm start: few iterations
            )

        reverse = {model.feature_id(INSTANCE, b, ek): (b, j) for (b, j), ek in prob["mapping"].items()}

        def info(a: linkaudit.LinkAudit) -> dict[str, Any]:
            o = prob["origin"].get((a.photo_id, a.edge_id), {})
            alt = reverse.get(a.fits_instead) if a.fits_instead else None
            return {
                "camera": a.photo_id, "feature_id": o.get("feature_id"), "block": o.get("block"),
                "edge_index": o.get("edge_index"), "rms_px2000": a.rms_px2000,
                "fits_instead": None if alt is None else {"block": alt[0], "edge_index": alt[1]},
            }

        try:
            aud = linkaudit.audit_and_resolve(spec, mfs, res, resolve)
            res = aud.result
            audit_out = {
                "enabled": True,
                "excluded": [info(a) for a in aud.excluded],
                "suspect": [info(a) for a in aud.remaining if a.flagged],
                "rounds": aud.rounds,
                "warnings": aud.warnings,
            }
            if aud.excluded:
                notes.append(
                    f"{len(aud.excluded)} suspect link(s) fitted far worse than the rest and were left out of the "
                    f"solution after {aud.rounds} round(s); check them (listed under audit)."
                )
        except bundle.BundleError as exc:
            audit_out["warnings"] = [f"The link audit could not re-solve: {exc}"]

    # ---- results
    sym_out: dict[str, Any] = {}
    for name, s in symbols.items():
        if name not in spec.dims:
            sym_out[name] = {"value": float(s["value"]), "sd": None, "status": "unused"}
            continue
        if spec.dims[name] is not None:
            sym_out[name] = {"value": float(s["value"]), "sd": None, "status": "locked"}
            continue
        v, sd = float(res.dims[name]) / k, res.sd.get(name)
        sd = None if sd is None else sd / k
        if sd is None or not math.isfinite(sd):
            status, sd_val = "not determined", None
        else:
            status, sd_val = ("weak" if sd > 0.25 * v else "determined"), float(sd)
        sym_out[name] = {"value": v, "sd": sd_val, "status": status}

    angles_out: dict[str, Any] = {}
    for bid, b in payload["blocks"].items():
        aname = twirl_angle_name(bid)
        if aname not in spec.angles:
            continue
        a = spec.angles[aname]
        if a.value is not None:
            angles_out[bid] = {"name": aname, "axis": b["relation"]["twirl"].get("axis", "Y"),
                               "value": float(a.value), "sd": None, "status": "locked"}
            continue
        sd = res.sd.get(aname)
        if sd is None or not math.isfinite(sd):
            status, sd_val = "not determined", None
        else:
            status, sd_val = ("weak" if sd > bundle.ANGLE_WEAK_SD_DEG else "determined"), float(sd)
        angles_out[bid] = {"name": aname, "axis": b["relation"]["twirl"].get("axis", "Y"),
                           "value": float(res.dims[aname]), "sd": sd_val, "status": status}

    cams_out: dict[str, Any] = {}
    for cid, cr in res.cameras.items():
        cams_out[cid] = {
            "ext": {a: (b / k if a in "XYZ" else b) for a, b in camera_to_studio(cr.rvec, cr.t).items()},
            "intr": {
                "f": float(cr.f_px),
                "u0": cr.width / 2.0 + float(cr.pp_offset[0]),
                "v0": cr.height / 2.0 + float(cr.pp_offset[1]),
            },
            "rms_px2000": float(cr.rms_px2000),
            "n_links": n_links.get(cid, 0),
        }
        if payload.get("distortion", "none") != "none":
            s_k = studio_k_scale(cr.width, cr.height)
            cams_out[cid]["intr"]["k1"] = cr.k1 / s_k
            cams_out[cid]["intr"]["k2"] = cr.k2 / s_k**2
            cams_out[cid]["k_sd"] = (
                [cr.k_sd[0] / s_k, cr.k_sd[1] / s_k**2] if cr.k_sd is not None else None
            )
        if res.limb_rms_px2000 is not None:
            cams_out[cid]["limb_rms_px2000"] = res.limb_rms_px2000
    not_posed = [str(c["id"]) for c in payload["cameras"] if str(c["id"]) not in cams_out]
    if not_posed:
        notes.append("Not posed (fewer than 3 usable marked edges): " + ", ".join(not_posed))
    return {
        "ok": True,
        "overall_rms_px2000": res.edge_rms_px2000,
        "horizon_rms_px2000": res.limb_rms_px2000,
        "symbols": sym_out,
        "angles": angles_out,
        "cameras": cams_out,
        "not_posed": not_posed,
        "warnings": list(res.warnings),
        "notes": notes,
        "n_links": int(sum(n_links.values())),
        "n_horizons": n_limbs,
        "audit": audit_out,
        "working_scale": k,
    }
