"""Screenshots of the real page for the README and the Devpost gallery (1500x1000)."""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = {
    "order-sheet": "#top",
    "store-replay": "#proof",
    "sold-out-day": "#hidden",
    "measured": "#measured",
}


def main() -> None:
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(quiet, directory=str(ROOT / "docs"))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = ROOT / "media"
    out.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1000, "height": 667}, device_scale_factor=1.5)
        page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
        page.wait_for_selector("#sheet tbody tr")
        page.add_style_tag(content="html { scroll-behavior: auto !important; }")
        for name, selector in SHOTS.items():
            page.eval_on_selector(
                selector, "e => window.scrollTo(0, e.getBoundingClientRect().top + scrollY - 24)"
            )
            page.screenshot(path=str(out / f"{name}.jpg"), type="jpeg", quality=90)
        browser.close()
    server.shutdown()


if __name__ == "__main__":
    main()
