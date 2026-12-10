"""The platform's static shell (platform plan Task 3): self-hosted assets, no external URL, the exact palette."""
from __future__ import annotations

import re
from pathlib import Path

from test_platform import app_client  # noqa: F401 - fixture

STATIC = Path(__file__).resolve().parents[1] / "energymind_agent" / "service" / "static" / "platform-classic"
PALETTE = {"--vellum": "#EDF0EA", "--ink": "#16232D", "--cable": "#2F6690", "--probe": "#C98A00",
           "--fault": "#C0392B", "--held": "#2E7D4F", "--human": "#6A4C93"}


def test_static_assets_are_served_with_types(app_client):
    for path, kind in (("/platform-classic/fonts/archivo-latin.woff2", "font/woff2"), ("/platform-classic/js/main.js", "text/javascript"),
                       ("/platform-classic/tokens.css", "text/css"), ("/platform-classic/app.css", "text/css")):
        r = app_client.get(path)
        assert r.status_code == 200 and r.headers["content-type"].startswith(kind), path


def test_paths_outside_the_static_folder_are_refused(app_client):
    for path in ("/platform-classic/../app.py", "/platform-classic/js/../../app.py", "/platform-classic/fonts/OFL-Archivo.exe"):
        assert app_client.get(path).status_code == 404, path


def test_no_cdn_or_external_url_in_the_page():
    for f in [STATIC / "index.html", *STATIC.glob("*.css"), *(STATIC / "js").glob("*.js")]:
        text = f.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")   # a namespace, not a fetch
        assert not re.search(r"https?://", text), f.name


def test_palette_tokens_are_exact():
    css = (STATIC / "tokens.css").read_text(encoding="utf-8")
    for name, hexv in PALETTE.items():
        assert re.search(rf"{name}:\s*{hexv}\b", css, re.I), name


def test_the_page_loads_the_shell_modules():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'type="module"' in html and "/platform-classic/js/main.js" in html and "/platform-classic/tokens.css" in html
