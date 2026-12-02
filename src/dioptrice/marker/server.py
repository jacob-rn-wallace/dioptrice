"""Local HTTP server for the interactive feature marker tool.

Always resolves mark output directories relative to ``project_root`` (never
relative to the process working directory) so marks cannot land in the wrong
folder when launched from a subdirectory.

Honest limits:
- Binds only to ``127.0.0.1`` and does not implement user authentication; meant
  for single-user local marking only.
"""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser

_SAFE_PHOTO_RE = re.compile(r"^[A-Za-z0-9._ \-()]+\.json$")


@dataclass(frozen=True)
class MarkerConfig:
    """Resolved server configuration for one feature-set marking session."""

    set_name: str
    title: str
    features: list[Any]
    outlines: list[Any]
    project_root: Path
    out_dir: Path


def resolve_output_dir(
    project_root: str | os.PathLike[str],
    set_name: str,
    out_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the mark output directory relative to ``project_root`` (not CWD)."""
    root = Path(project_root).resolve()
    if out_dir is None:
        return root / f"{set_name}-marks"
    p = Path(out_dir)
    return p if p.is_absolute() else (root / p).resolve()


def marks_filename(set_name: str, raw_name: str) -> str | None:
    """Return a sanitized ``<set>-marks-<photo>.json`` filename, or ``None`` if invalid."""
    prefix = f"{set_name}-marks-"
    base = Path(unquote(raw_name)).name
    if not base.startswith(prefix):
        stem = re.sub(r"\.[^.]+$", "", base)
        base = f"{prefix}{stem}.json"
    return base if _SAFE_PHOTO_RE.match(base) else None


_marks_filename = marks_filename


def write_mark_json(
    project_root: Path,
    out_dir: Path,
    set_name: str,
    raw_name: str,
    data: Mapping[str, Any],
) -> str:
    """Validate and atomically write mark payload JSON, returning relative saved path."""
    fname = marks_filename(set_name, raw_name)
    if (
        not fname
        or not isinstance(data, Mapping)
        or str(data.get("tool", "")).split(" ")[0]
        not in ("dioptrice_marker", "feature_marker")
    ):
        raise ValueError("invalid mark payload")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / fname
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_dir), prefix=f".{fname}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
            fh.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return os.path.relpath(target, project_root)


def _render_html(config: MarkerConfig) -> bytes:
    tpl_path = Path(__file__).with_name("template.html")
    raw = tpl_path.read_text(encoding="utf-8")
    rendered = (
        raw.replace("/*FEATURES*/[]", json.dumps(config.features))
        .replace("/*OUTLINES*/[]", json.dumps(config.outlines))
        .replace("/*TITLE*/", config.title)
        .replace("/*SETNAME*/''", json.dumps(config.set_name))
    )
    return rendered.encode("utf-8")


def _load_feature_set(
    feature_set: str | os.PathLike[str] | Mapping[str, Any],
    set_name: str | None,
) -> tuple[str, str, list[Any], list[dict[str, Any]]]:
    if isinstance(feature_set, Mapping):
        data = dict(feature_set)
        name = set_name or str(data.get("name") or "features")
    else:
        path = Path(feature_set)
        data = json.loads(path.read_text(encoding="utf-8"))
        name = set_name or path.stem
    title = str(data.get("title") or f"{name} marker")
    features = list(data.get("features") or [])
    outlines = _check_outlines(data.get("outlines"), features)
    return name, title, features, outlines


def _check_outlines(raw: Any, features: list[Any]) -> list[dict[str, Any]]:
    """Validate the optional ``outlines`` key (default: none).

    Each outline is ``{"name", "points": [feature ids], "closed": bool}``.
    Unknown feature ids raise ``ValueError``. Outlines only affect the drawing
    of the reference schematic; they never change what is saved.
    """
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("'outlines' must be a list")
    ids = {str(f[0]) for f in features}
    out: list[dict[str, Any]] = []
    for k, o in enumerate(raw):
        if not isinstance(o, Mapping):
            raise ValueError(f"outline {k} must be an object")
        pts = [str(i) for i in (o.get("points") or [])]
        missing = [i for i in pts if i not in ids]
        if missing:
            raise ValueError(f"outline {o.get('name', k)!r} names unknown features: {missing}")
        out.append({"name": str(o.get("name") or f"outline {k + 1}"), "points": pts, "closed": bool(o.get("closed", False))})
    return out


def create_marker_server(
    feature_set: str | os.PathLike[str] | Mapping[str, Any],
    *,
    project_root: str | os.PathLike[str],
    set_name: str | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8768,
) -> tuple[ThreadingHTTPServer, MarkerConfig]:
    """Create a bound ``ThreadingHTTPServer`` without blocking."""
    name, title, features, outlines = _load_feature_set(feature_set, set_name)
    root = Path(project_root).resolve()
    resolved_out = resolve_output_dir(root, name, out_dir)
    resolved_out.mkdir(parents=True, exist_ok=True)
    config = MarkerConfig(
        set_name=name,
        title=title,
        features=features,
        outlines=outlines,
        project_root=root,
        out_dir=resolved_out,
    )
    html_bytes = _render_html(config)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes = b"", ct: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, html_bytes, "text/html; charset=utf-8")
                return
            if parsed.path == "/marks":
                photo = parse_qs(parsed.query).get("photo", [""])[0]
                fname = _marks_filename(config.set_name, photo)
                if not fname:
                    self._send(400, b'{"error":"bad photo"}')
                    return
                target = config.out_dir / fname
                if not target.is_file():
                    self._send(404, b"{}")
                    return
                self._send(200, target.read_bytes())
                return
            self._send(404, b'{"error":"not found"}')

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/save":
                self._send(404, b'{"error":"not found"}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                try:
                    rel = write_mark_json(
                        config.project_root,
                        config.out_dir,
                        config.set_name,
                        str(payload.get("file", "")),
                        payload.get("data"),
                    )
                except ValueError:
                    self._send(400, b'{"error":"invalid mark payload"}')
                    return
                self._send(200, json.dumps({"saved": rel}).encode("utf-8"))
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"))

    server = ThreadingHTTPServer((host, port), Handler)
    return server, config


def serve_marker(
    feature_set: str | os.PathLike[str] | Mapping[str, Any],
    *,
    project_root: str | os.PathLike[str],
    set_name: str | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8768,
    open_browser: bool = True,
) -> None:
    """Start the local feature-marker HTTP server and block until Ctrl-C."""
    server, config = create_marker_server(
        feature_set,
        project_root=project_root,
        set_name=set_name,
        out_dir=out_dir,
        host=host,
        port=port,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(
        f"Dioptrice marker at {url} ; saving under {os.path.relpath(config.out_dir, config.project_root)}"
    )
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
