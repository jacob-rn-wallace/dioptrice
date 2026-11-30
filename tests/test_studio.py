"""Tests for the Dioptrice Studio front end (static HTML, CSS and JS served by the workbench server).

The browser smoke test needs a Chrome or Chromium binary and is skipped when none is installed.
"""

from __future__ import annotations

import http.client
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dioptrice.ui import create_workbench_server  # noqa: E402
from dioptrice.ui.server import STUDIO_DIR  # noqa: E402


def _scripts_and_links():
    html = (STUDIO_DIR / "index.html").read_text(encoding="utf-8")
    return html, re.findall(r'<script src="([^"]+)"', html), re.findall(r'<link rel="stylesheet" href="([^"]+)"', html)


def test_studio_files_referenced_by_the_page_exist_and_load_in_order():
    _, scripts, links = _scripts_and_links()
    assert links == ["css/tokens.css", "css/studio.css"]
    assert len(scripts) == 14 and scripts == sorted(scripts)  # numeric prefixes give the load order
    for rel in scripts + links:
        assert (STUDIO_DIR / rel).is_file(), rel
    # the design tokens live in one file and nowhere else
    tokens = (STUDIO_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    assert ":root" in tokens and "--bg-canvas" in tokens and "--accent" in tokens
    assert ":root" not in (STUDIO_DIR / "css" / "studio.css").read_text(encoding="utf-8")


def test_studio_contains_no_thesis_derived_demo_content():
    banned = ("Uni-00", "University High", "Urbana", "nwporch", "cupola", ".ppm")
    for p in STUDIO_DIR.rglob("*"):
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            for word in banned:
                assert word not in text, f"{word!r} found in {p.relative_to(STUDIO_DIR)}"


def test_studio_is_served_and_path_traversal_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        srv, _ = create_workbench_server(project_root=tmp, port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]

            def get(path: str):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                c.request("GET", path)
                r = c.getresponse()
                return r.status, r.getheader("Content-Type"), r.read()

            status, ctype, body = get("/studio/")
            assert status == 200 and ctype.startswith("text/html") and b"Dioptrice" in body
            assert get("/studio/css/tokens.css")[:2] == (200, "text/css; charset=utf-8")
            assert get("/studio/js/01-math.js")[:2] == (200, "text/javascript; charset=utf-8")
            assert get("/studio/js/does-not-exist.js")[0] == 404
            assert get("/studio/../server.py")[0] == 404
            assert get("/studio/%2e%2e/server.py")[0] == 404
            assert get("/studio/js/")[0] == 404
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


def test_studio_boots_in_headless_chrome_without_errors():
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        return  # no browser available: skipped
    with tempfile.TemporaryDirectory() as prof:
        proc = subprocess.run(
            [
                chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={prof}",
                "--enable-logging=stderr", "--v=0", "--virtual-time-budget=8000", "--dump-dom",
                (STUDIO_DIR / "index.html").as_uri(),
            ],
            capture_output=True, text=True, timeout=120,
        )
    console = [ln for ln in proc.stderr.splitlines() if "CONSOLE" in ln]
    assert not console, "browser console output:\n" + "\n".join(console[:5])
    dom = proc.stdout
    body = dom[dom.index("<body") : dom.index("<script", dom.index("<body"))]
    assert "Dioptrice Studio ready" in body
    for block in ("main", "roof", "bay_front", "tower", "spire", "west_wing", "dome"):
        assert f">{block}<" in body, f"outliner is missing block {block}"
    assert len(re.findall(r"Demo-0\d_\w+\.png", body)) >= 8  # eight demo photographs
    m = re.search(r"RMS: ([0-9.]+) px · (\d+) links", body)
    assert m and float(m.group(1)) < 0.05 and int(m.group(2)) > 100, "demo project should start at ~0 px with many links"
