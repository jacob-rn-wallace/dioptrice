"""Command-line entry points for Dioptrice.

Thin wrappers over the library modules (``marks``, ``refobj``, ``model``,
``bundle``, ``checks``, ``coverage``, ``dedupe``, and ``marker``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from dioptrice import bundle, checks, coverage, dedupe, marks, model, refobj
from dioptrice.marker import serve_marker


def _load_marks_from_paths(
    paths: Sequence[str],
    *,
    camera: str | None = None,
    hardware: str | None = None,
) -> list[marks.MarkFile]:
    loaded: list[marks.MarkFile] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            fset = p.name[:-6] if p.name.endswith("-marks") else None
            loaded.extend(marks.load_mark_directory(p, feature_set=fset).values())
        elif p.is_file():
            loaded.append(marks.load_mark_file(p))
        else:
            raise FileNotFoundError(f"Mark path not found: {p}")
    return marks.filter_marks(loaded, camera=camera, hardware=hardware, require_size=True)


def _find_images(image_dir: Path) -> dict[str, Path]:
    exts = {".jpg", ".jpeg", ".png"}
    out: dict[str, Path] = {}
    for p in sorted(image_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts and "coverage-thumbs" not in p.parts:
            out.setdefault(p.stem, p)
    return out


def _load_checks_json(path: Path) -> list[checks.CheckSpec]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("checks", [])
    return [
        checks.CheckSpec(
            name=str(item["name"]),
            point_a=str(item["point_a"]),
            point_b=str(item["point_b"]),
            expected_mm=float(item["expected_mm"]),
            tolerance_mm=(
                float(item["tolerance_mm"]) if item.get("tolerance_mm") is not None else None
            ),
            source=str(item.get("source", "stated")),
            tier=str(item.get("tier", "A")),
        )
        for item in items
    ]


def _cmd_gen_set(args: argparse.Namespace) -> int:
    spec = model.load_model_spec(args.spec)
    out_path = Path(args.out) if args.out else Path(f"{spec.name}.json")
    payload = model.generate_marker_set(spec, out_path=out_path)
    print(f"Wrote {len(payload['features'])} features to {out_path}")
    return 0


def _cmd_marker(args: argparse.Namespace) -> int:
    serve_marker(
        args.set_file,
        project_root=args.project_root,
        set_name=args.set_name,
        out_dir=args.out_dir,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_dedupe(args: argparse.Namespace) -> int:
    mfs = _load_marks_from_paths(args.marks)
    img_paths = _find_images(Path(args.images)) if args.images else None
    groups = dedupe.find_duplicates(
        mark_files=mfs,
        image_paths=img_paths,
        use_images=(not args.no_images and img_paths is not None),
        min_inliers=args.min_inliers,
    )
    payload = [
        {
            "canonical": g.canonical,
            "canonical_size": list(g.canonical_size),
            "copies": [
                {"photo": c.photo_id, "size": list(c.size), "evidence": c.evidence}
                for c in g.copies
            ],
        }
        for g in groups
    ]
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(
        f"{len(groups)} duplicate group(s), {sum(len(g.copies) for g in groups)} copy/copies"
    )
    return 0


def _cmd_coverage(args: argparse.Namespace) -> int:
    mfs = _load_marks_from_paths(args.marks)
    ref = refobj.load_reference_object(args.ref) if args.ref else None
    dups: dict[str, str] = {}
    if args.dupes:
        raw = json.loads(Path(args.dupes).read_text(encoding="utf-8"))
        for g in raw:
            for c in g.get("copies", []):
                dups[c["photo"]] = g["canonical"]
    tbl = coverage.summarize_coverage(mfs, duplicates=dups, reference=ref)
    md = coverage.render_markdown(tbl)
    if args.md_out:
        p = Path(args.md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    else:
        print(md)
    if args.html_out:
        imgs = _find_images(Path(args.images)) if args.images else None
        coverage.render_html(
            tbl,
            image_paths=imgs,
            thumb_dir=args.thumb_dir,
            out_path=args.html_out,
        )
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    mfs = _load_marks_from_paths(args.marks, camera=args.camera, hardware=args.hardware)
    ref = refobj.load_reference_object(args.ref) if args.ref else None
    skip: set[str] = set()
    if args.dupes:
        raw = json.loads(Path(args.dupes).read_text(encoding="utf-8"))
        skip = {c["photo"] for g in raw for c in g.get("copies", [])}

    pt_res = bundle.solve_point_bundle(mfs, reference=ref, skip_photos=skip)

    chk_specs: list[checks.CheckSpec] = []
    if ref is not None:
        chk_specs.extend(checks.checks_from_reference(ref))
    if args.checks:
        chk_specs.extend(_load_checks_json(Path(args.checks)))
    chk_results = checks.evaluate_checks(pt_res, chk_specs) if chk_specs else []
    cam_rep = checks.camera_residual_report(pt_res)
    worst_obs = checks.observation_outliers(pt_res, mfs, reference=ref)
    print(checks.format_report(pt_res, chk_results, cam_rep, worst_obs))

    out_payload: dict[str, object] = {
        "overall_rms_px2000": pt_res.overall_rms_px2000,
        "points": {k: [float(v) for v in pe.xyz] for k, pe in pt_res.points.items()},
        "sd": {
            k: [float(v) for v in pe.sd_xyz]
            for k, pe in pt_res.points.items()
            if pe.sd_xyz is not None
        },
        "cameras": {
            pid: {
                "f_px": cr.f_px,
                "f_start_px": cr.f_start_px,
                "pp_offset": list(cr.pp_offset),
                "rms_px2000": cr.rms_px2000,
                "n_obs": cr.n_obs,
                "from_reference": cr.from_reference,
                "rvec": [float(v) for v in cr.rvec],
                "t": [float(v) for v in cr.t],
                "width": cr.width,
                "height": cr.height,
            }
            for pid, cr in pt_res.cameras.items()
        },
        "checks": [
            {
                "name": cr.name,
                "measured_mm": cr.measured_mm,
                "expected_mm": cr.expected_mm,
                "sd_mm": cr.sd_mm,
                "z_score": cr.z_score,
                "passed": cr.passed,
            }
            for cr in chk_results
        ],
    }

    if args.model:
        spec = model.load_model_spec(args.model)
        mod_res = bundle.solve_model_bundle(spec, mfs, reference=ref, skip_photos=skip)
        out_payload["model"] = {
            "dims": mod_res.dims,
            "sd": mod_res.sd,
            "point_rms_px2000": mod_res.point_rms_px2000,
            "edge_rms_px2000": mod_res.edge_rms_px2000,
            "warnings": mod_res.warnings,
        }

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_payload, indent=1) + "\n", encoding="utf-8")
    return 0


def _cmd_fit_model(args: argparse.Namespace) -> int:
    spec = model.load_model_spec(args.spec)
    bundle_data = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    pts_raw = bundle_data.get("points", {})
    sd_raw = bundle_data.get("sd")
    pts = {k: np.asarray(v, dtype=float) for k, v in pts_raw.items()}
    res = model.fit_model_to_points(spec, pts, sd_3d=sd_raw)
    print(f"Fitted {res.n_points} points (rms {res.rms_mm:.2f} mm):")
    for sym, val in res.dims.items():
        if sym in res.sd:
            print(f"  {sym}: {val:.2f} +- {res.sd[sym]:.2f} mm")
    for w in res.warnings:
        print(f"  warning: {w}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dioptrice", description="Model-based photogrammetry")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("gen-set", help="Generate a marker feature-set JSON from a model spec")
    p_gen.add_argument("spec")
    p_gen.add_argument("--out", default=None)
    p_gen.set_defaults(func=_cmd_gen_set)

    p_mk = sub.add_parser("marker", help="Run the interactive HTML feature marker server")
    p_mk.add_argument("--set", dest="set_file", required=True)
    p_mk.add_argument("--project-root", required=True)
    p_mk.add_argument("--set-name", default=None)
    p_mk.add_argument("--out-dir", default=None)
    p_mk.add_argument("--port", type=int, default=8768)
    p_mk.add_argument("--no-browser", action="store_true")
    p_mk.set_defaults(func=_cmd_marker)

    p_dd = sub.add_parser("dedupe", help="Find duplicate or cropped/rescaled photographs")
    p_dd.add_argument("marks", nargs="+")
    p_dd.add_argument("--images", default=None)
    p_dd.add_argument("--no-images", action="store_true")
    p_dd.add_argument("--min-inliers", type=int, default=60)
    p_dd.add_argument("--out", default=None)
    p_dd.set_defaults(func=_cmd_dedupe)

    p_cov = sub.add_parser("coverage", help="Generate mark coverage table / HTML contact sheet")
    p_cov.add_argument("marks", nargs="+")
    p_cov.add_argument("--ref", default=None)
    p_cov.add_argument("--dupes", default=None)
    p_cov.add_argument("--images", default=None)
    p_cov.add_argument("--thumb-dir", default=None)
    p_cov.add_argument("--md-out", default=None)
    p_cov.add_argument("--html-out", default=None)
    p_cov.set_defaults(func=_cmd_coverage)

    p_sol = sub.add_parser("solve", help="Run bundle adjustment and independent checks")
    p_sol.add_argument("marks", nargs="+")
    p_sol.add_argument("--ref", default=None)
    p_sol.add_argument("--model", default=None)
    p_sol.add_argument("--dupes", default=None)
    p_sol.add_argument("--checks", default=None)
    p_sol.add_argument("--camera", default=None)
    p_sol.add_argument("--hardware", default=None)
    p_sol.add_argument("--out", default=None)
    p_sol.set_defaults(func=_cmd_solve)

    p_fit = sub.add_parser("fit-model", help="Fit a primitive model to solved 3D bundle points")
    p_fit.add_argument("spec")
    p_fit.add_argument("--bundle", required=True)
    p_fit.set_defaults(func=_cmd_fit_model)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
