"""Automated accessibility audit of docs/ with axe-core, in light, dark and phone layouts.

Needs Playwright with a Chromium-based browser and axe-core from npm:
    npm install --prefix /tmp/axe axe-core@4
    python scripts/a11y.py /tmp/axe/node_modules/axe-core/axe.min.js
Exits with status 1 if axe reports any WCAG 2.1 A/AA or best-practice violation.
"""

import functools
import http.server
import os
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1] / "docs"
TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"]
LAYOUTS = (("desktop", 1280, "light"), ("desktop dark", 1280, "dark"), ("phone", 390, "light"))


def main(axe_path: str) -> int:
    axe = Path(axe_path).read_text()
    quiet = type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(quiet, directory=ROOT)
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    found = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME_PATH"))
        for name, width, scheme in LAYOUTS:
            page = browser.new_page(viewport={"width": width, "height": 900}, color_scheme=scheme)
            page.goto(url)
            page.wait_for_selector("#sheet tbody tr")
            page.wait_for_function("document.querySelector('#notes').innerText.length > 50")
            page.add_script_tag(content=axe)
            bad = page.evaluate(
                "async (tags) => (await axe.run(document, {runOnly: {type: 'tag', values: tags}}))"
                ".violations.map(v => `${v.id} (${v.nodes.length}): ${v.help}`)",
                TAGS,
            )
            print(f"{name}: {len(bad)} violations", *bad, sep="\n  ")
            found += len(bad)
        browser.close()
    srv.shutdown()
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "node_modules/axe-core/axe.min.js"))
