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
from dioptrice.ui.server import discover_images, serve_workbench


def _mark_attr(mf: marks.MarkFile, key: str) -> str | None:
    if key == "camera":
        return mf.camera
    if key == "hardware":
        return mf.hardware
    if key == "set":
        return mf.feature_set
    val = mf.metadata.get(key)
    return str(val) if val is not None else None


def _parse_set_filters(specs: Sequence[str]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"Expected SET:KEY=VAL[,KEY2=VAL2], got {spec!r}")
        fset, kvs = spec.split(":", 1)
        kv_map = out.setdefault(fset, {})
        for item in kvs.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Expected KEY=VAL in --filter-set, got {item!r}")
            k, v = item.split("=", 1)
            kv_map[k.strip()] = v.strip()
    return out


def _parse_keep_prefixes_if(
    specs: Sequence[str],
) -> list[tuple[str, str, str, tuple[str, ...]]]:
    rules: list[tuple[str, str, str, tuple[str, ...]]] = []
    for spec in specs:
        parts = spec.split(":", 2)
        if len(parts) != 3 or "=" not in parts[1]:
            raise ValueError(
                f"Expected SET:KEY=VAL:P1[,P2...] in --keep-prefixes-if, got {spec!r}"
            )
        fset, cond, prefs_raw = parts
        key, val = cond.split("=", 1)
        prefs = tuple(p.strip() for p in prefs_raw.split(",") if p.strip())
        if not prefs:
            raise ValueError(f"No prefixes specified in --keep-prefixes-if: {spec!r}")
        rules.append((fset, key.strip(), val.strip(), prefs))
    return rules


def _load_marks_from_paths(
    paths: Sequence[str],
    *,
    id_prefix_by_set: bool = False,
    camera: str | None = None,
    hardware: str | None = None,
    strict_metadata: bool = False,
    set_filters: Sequence[str] = (),
    keep_prefixes_if: Sequence[str] = (),
) -> list[marks.MarkFile]:
    loaded: list[marks.MarkFile] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            fset = p.name[:-6] if p.name.endswith("-marks") else None
            if id_prefix_by_set and fset is not None:
                loaded.extend(
                    marks.load_mark_directory(
                        p, feature_set=fset, id_prefix=fset
                    ).values()
                )
            else:
                dir_mfs = list(marks.load_mark_directory(p, feature_set=fset).values())
                if id_prefix_by_set:
                    dir_mfs = [
                        marks.load_mark_file(
                            mf.path, feature_set=mf.feature_set, id_prefix=mf.feature_set
                        )
                        if mf.path is not None
                        else mf
                        for mf in dir_mfs
                    ]
                loaded.extend(dir_mfs)
        elif p.is_file():
            mf = marks.load_mark_file(p)
            if id_prefix_by_set:
                mf = marks.load_mark_file(
                    p, feature_set=mf.feature_set, id_prefix=mf.feature_set
                )
            loaded.append(mf)
        else:
            raise FileNotFoundError(f"Mark path not found: {p}")

    set_map = _parse_set_filters(set_filters)
    keep_rules = _parse_keep_prefixes_if(keep_prefixes_if)

    def _pred(mf: marks.MarkFile) -> bool:
        if not strict_metadata:
            if camera is not None and mf.camera is not None and mf.camera != camera:
                return False
            if hardware is not None and mf.hardware is not None and mf.hardware != hardware:
                return False
        conds = set_map.get(mf.feature_set)
        if conds:
            for k, expected in conds.items():
                if _mark_attr(mf, k) != expected:
                    return False
        return True

    filtered = marks.filter_marks(
        loaded,
        camera=camera if strict_metadata else None,
        hardware=hardware if strict_metadata else None,
        require_size=True,
        predicate=_pred,
    )
    if not keep_rules:
        return filtered

    masked: list[marks.MarkFile] = []
    for mf in filtered:
        cur = mf
        for fset, key, val, prefs in keep_rules:
            if cur.feature_set == fset and _mark_attr(cur, key) == val:
                cur = marks.filter_mark_features(cur, keep_prefixes=prefs)
        masked.append(cur)
    return masked


def _find_images(
    image_dir: Path,
    *,
    allowed_stems: set[str] | None = None,
    skip_dirs: tuple[str, ...] = ("coverage-thumbs", "thumbs", "work", "renders"),
) -> dict[str, Path]:
    return discover_images(image_dir, allowed_stems=allowed_stems, skip_dirs=skip_dirs)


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
    mfs = _load_marks_from_paths(
        args.marks,
        id_prefix_by_set=args.id_prefix_by_set,
    )
    allowed_stems = None if args.all_images else {mf.photo_id for mf in mfs}
    img_paths = (
        _find_images(Path(args.images), allowed_stems=allowed_stems)
        if args.images
        else None
    )
    downrank = tuple(args.downrank_path or ())
    source_priority = None
    if downrank and img_paths is not None:

        def _prio(pid: str) -> int:
            p = img_paths.get(pid)
            if p is None:
                return 0
            s = p.as_posix()
            return 1 if any(tok in s for tok in downrank) else 0

        source_priority = _prio

    groups = dedupe.find_duplicates(
        mark_files=mfs,
        image_paths=img_paths,
        source_priority=source_priority,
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
    mfs = _load_marks_from_paths(
        args.marks,
        id_prefix_by_set=args.id_prefix_by_set,
    )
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
        imgs = (
            _find_images(
                Path(args.images), allowed_stems={mf.photo_id for mf in mfs}
            )
            if args.images
            else None
        )
        coverage.render_html(
            tbl,
            image_paths=imgs,
            thumb_dir=args.thumb_dir,
            out_path=args.html_out,
        )
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    mfs = _load_marks_from_paths(
        args.marks,
        id_prefix_by_set=args.id_prefix_by_set,
        camera=args.camera,
        hardware=args.hardware,
        strict_metadata=args.strict_metadata,
        set_filters=args.filter_set,
        keep_prefixes_if=args.keep_prefixes_if,
    )
    ref = refobj.load_reference_object(args.ref) if args.ref else None
    skip: set[str] = set()
    if args.dupes:
        raw = json.loads(Path(args.dupes).read_text(encoding="utf-8"))
        skip = {c["photo"] for g in raw for c in g.get("copies", [])}

    opts = bundle.BundleOptions(
        qualify_ids=args.qualify_ids,
        distortion=args.distortion,
        distortion_prior=args.distortion_prior,
        distortion_min_marks=args.distortion_min_marks,
        distortion_share=args.distortion_share,
    )
    pt_res = bundle.solve_point_bundle(
        mfs, reference=ref, skip_photos=skip, options=opts
    )

    chk_specs: list[checks.CheckSpec] = []
    if ref is not None:
        chk_specs.extend(checks.checks_from_reference(ref))
    if args.checks:
        chk_specs.extend(_load_checks_json(Path(args.checks)))
    chk_results = checks.evaluate_checks(pt_res, chk_specs) if chk_specs else []
    cam_rep = checks.camera_residual_report(pt_res)
    worst_obs = checks.observation_outliers(
        pt_res, mfs, reference=ref, qualify_ids=args.qualify_ids
    )
    print(checks.format_report(pt_res, chk_results, cam_rep, worst_obs))

    out_payload: dict[str, object] = {
        "overall_rms_px2000": pt_res.overall_rms_px2000,
        "overall_component_rms_px2000": pt_res.overall_component_rms_px2000,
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
                "k1": cr.k1,
                "k2": cr.k2,
                "k_sd": list(cr.k_sd) if cr.k_sd is not None else None,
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
        mod_res = bundle.solve_model_bundle(
            spec, mfs, reference=ref, skip_photos=skip, options=opts
        )
        out_payload["model"] = {
            "dims": mod_res.dims,
            "sd": mod_res.sd,
            "point_rms_px2000": mod_res.point_rms_px2000,
            "edge_rms_px2000": mod_res.edge_rms_px2000,
            "limb_rms_px2000": mod_res.limb_rms_px2000,
            "checks": mod_res.checks,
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


def _cmd_ui(args: argparse.Namespace) -> int:
    chk_specs = _load_checks_json(Path(args.checks)) if args.checks else []
    skip: list[str] = []
    if args.dupes:
        raw = json.loads(Path(args.dupes).read_text(encoding="utf-8"))
        skip = [c["photo"] for g in raw for c in g.get("copies", [])]
    serve_workbench(
        project_root=args.project_root,
        image_dir=args.images,
        marks_paths=args.marks,
        model_path=args.model,
        ref_path=args.ref,
        check_specs=chk_specs,
        skip_photos=skip,
        bundle_path=args.bundle,
        solve_out=args.out,
        set_name=args.set_name,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_facade(args: argparse.Namespace) -> int:
    from dioptrice import facade_file

    project = facade_file.load_facade(args.file)
    if args.facade_cmd == "export":
        summary = facade_file.export_library_files(project, args.out_dir)
        print(f"Wrote model.json, studio-marks/ ({len(summary['photographs'])} photographs) and "
              f"studio-export.json to {args.out_dir} (working scale x{summary['working_scale']:g})")
        return 0
    start = {"auto": "auto", "scratch": False, "seeded": True}[args.start]
    report = facade_file.solve_facade(
        project, seed_cameras=start, distortion=args.distortion, distortion_prior=args.distortion_prior,
        distortion_min_marks=args.distortion_min_marks,
    )
    print(f"Solved {report['n_links']} edge links and {report['n_horizons']} horizons; "
          f"rms {report['overall_rms_px2000']:.2f} px (2000 px scale)")
    for name, s in report["symbols"].items():
        if s["status"] == "unused":
            continue
        sd = "" if s["sd"] is None else f" +- {s['sd']:.4g}"
        print(f"  {name:<14} {s['value']:.5g}{sd}  [{s['status']}]")
    for w in report["warnings"] + report["notes"]:
        print("  note:", w)
    if args.out:
        Path(args.out).write_text(
            json.dumps(facade_file.apply_result(project, report), indent=2) + "\n", encoding="utf-8"
        )
        print(f"Wrote solved project to {args.out}")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
    p_dd.add_argument("--all-images", action="store_true")
    p_dd.add_argument("--downrank-path", action="append", default=[])
    p_dd.add_argument("--id-prefix-by-set", action="store_true")
    p_dd.add_argument("--min-inliers", type=int, default=60)
    p_dd.add_argument("--out", default=None)
    p_dd.set_defaults(func=_cmd_dedupe)

    p_cov = sub.add_parser("coverage", help="Generate mark coverage table / HTML contact sheet")
    p_cov.add_argument("marks", nargs="+")
    p_cov.add_argument("--ref", default=None)
    p_cov.add_argument("--dupes", default=None)
    p_cov.add_argument("--images", default=None)
    p_cov.add_argument("--thumb-dir", default=None)
    p_cov.add_argument("--id-prefix-by-set", action="store_true")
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
    p_sol.add_argument("--strict-metadata", action="store_true")
    p_sol.add_argument("--filter-set", action="append", default=[])
    p_sol.add_argument("--keep-prefixes-if", action="append", default=[])
    p_sol.add_argument("--id-prefix-by-set", action="store_true")
    p_sol.add_argument("--qualify-ids", action="store_true")
    p_sol.add_argument(
        "--distortion", choices=sorted(bundle.DIST_MODES), default="none",
        help="per-camera radial lens distortion: none (default, results unchanged), k1, or k1k2",
    )
    p_sol.add_argument(
        "--distortion-prior", type=float, default=0.1, metavar="SIGMA",
        help="sigma of the zero-centred prior on each k (default 0.1; normalised radius, half image diagonal = 1)",
    )
    p_sol.add_argument(
        "--distortion-min-marks", type=int, default=15, metavar="N",
        help="a photograph with fewer marks still fits k but gets no sd and a warning (default 15)",
    )
    p_sol.add_argument(
        "--distortion-share", choices=("none", "camera"), default="none",
        help="'camera': photographs whose mark files carry the same `camera` value share one k (default: one k per photograph)",
    )
    p_sol.add_argument("--out", default=None)
    p_sol.set_defaults(func=_cmd_solve)

    p_fit = sub.add_parser("fit-model", help="Fit a primitive model to solved 3D bundle points")
    p_fit.add_argument("spec")
    p_fit.add_argument("--bundle", required=True)
    p_fit.set_defaults(func=_cmd_fit_model)

    p_ui = sub.add_parser("ui", help="Run the interactive Facade-style multi-pane workbench")
    p_ui.add_argument("--project-root", default=".")
    p_ui.add_argument("--images", default=None)
    p_ui.add_argument("--marks", action="append", default=[])
    p_ui.add_argument("--model", default=None)
    p_ui.add_argument("--ref", default=None)
    p_ui.add_argument("--checks", default=None)
    p_ui.add_argument("--dupes", default=None)
    p_ui.add_argument("--bundle", default=None)
    p_ui.add_argument("--set-name", default=None)
    p_ui.add_argument("--out", default=None)
    p_ui.add_argument("--port", type=int, default=8770)
    p_ui.add_argument("--no-browser", action="store_true")
    p_ui.set_defaults(func=_cmd_ui)

    p_fac = sub.add_parser("facade", help="Solve or export a Dioptrice Studio project file (.facade)")
    fsub = p_fac.add_subparsers(dest="facade_cmd", required=True)
    p_fs = fsub.add_parser("solve", help="Solve a .facade project with the Python solver")
    p_fs.add_argument("file")
    p_fs.add_argument("-o", "--out", default=None, help="write the solved project to this .facade file")
    p_fs.add_argument("--report", default=None, help="write the full report as JSON")
    p_fs.add_argument(
        "--start", choices=("auto", "scratch", "seeded"), default="auto",
        help="camera start: both and keep the better fit (default), from scratch, or from the stored poses",
    )
    p_fs.add_argument("--distortion", choices=sorted(bundle.DIST_MODES), default="none",
                      help="solve per-camera radial distortion (k1 or k1k2); default none ignores the cameras' k1/k2")
    p_fs.add_argument("--distortion-prior", type=float, default=0.1, metavar="SIGMA",
                      help="sigma of the zero-centred prior on each k (default 0.1)")
    p_fs.add_argument("--distortion-min-marks", type=int, default=15, metavar="N",
                      help="a photograph with fewer marks gets no k sd and a warning (default 15)")
    p_fs.set_defaults(func=_cmd_facade)
    p_fe = fsub.add_parser("export", help="Write model.json and mark files for the library's own tools")
    p_fe.add_argument("file")
    p_fe.add_argument("out_dir")
    p_fe.set_defaults(func=_cmd_facade)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
