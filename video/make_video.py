"""Film the demo video from the real page: screenshots of each beat, one encoded file per
scene, then a stream-copy join. Needs Playwright, Chrome and ffmpeg.

    python video/make_video.py            # full video -> video/out/unsoldzero-demo.mp4
    python video/make_video.py --preview  # key stills only -> video/out/preview/
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import subprocess
import threading
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video" / "out"
W, H, SCALE, FPS = 1280, 720, 1.5, 30
CHROME = "/usr/bin/google-chrome"

FILM_CSS = """
html { scroll-behavior: auto !important; }
#vid-cap { position: fixed; left: 0; right: 0; bottom: 0; z-index: 99; background: #15221b;
  color: #fff; font: 600 23px/1.35 "Avenir Next", "Segoe UI", system-ui, sans-serif;
  padding: 16px 40px 18px; text-align: center; }
#vid-cap:empty { display: none; }
.vid-ring { outline: 4px solid #ffd60a !important; outline-offset: 5px; }
"""

CARD = """<!doctype html><meta charset="utf-8"><style>
body {{ margin: 0; height: 100vh; display: grid; align-content: center; background: {bg};
  color: {fg}; font: 400 26px/1.45 "Avenir Next", "Segoe UI", system-ui, sans-serif;
  padding: 0 110px; box-sizing: border-box; }}
h1 {{ font: 700 68px/1.02 "Avenir Next Condensed", "Arial Narrow", "Helvetica Neue", Arial,
  sans-serif; margin: 0 0 28px; max-width: 17ch; letter-spacing: -.005em; }}
p {{ margin: 0 0 14px; max-width: 46ch; }} small {{ font-size: 19px; opacity: .7; }}
ol {{ margin: 0; padding-left: 1.2em; }} li {{ margin: 0 0 14px; max-width: 44ch; }}
b {{ background: #ffd60a; color: #15221b; padding: 0 .25em; }}
</style><h1>{title}</h1>{body}"""


class Scene:
    """Collects (image, seconds) beats and encodes them as one file."""

    def __init__(self, name: str, page: Page, preview: bool):
        self.name, self.page, self.preview = name, page, preview
        self.beats: list[tuple[Path, float]] = []
        self.dir = OUT / "frames" / name
        self.dir.mkdir(parents=True, exist_ok=True)

    def hold(self, seconds: float) -> None:
        path = self.dir / f"{len(self.beats):04d}.jpg"
        self.page.screenshot(path=str(path), type="jpeg", quality=92)
        self.beats.append((path, seconds))

    def caption(self, text: str) -> None:
        self.page.evaluate(
            """(t) => { let c = document.getElementById('vid-cap');
            if (!c) { c = document.createElement('div'); c.id = 'vid-cap'; document.body.append(c); }
            c.textContent = t; }""",
            text,
        )

    def scroll(self, selector: str, offset: int = 70, seconds: float = 0.9) -> None:
        start = self.page.evaluate("window.scrollY")
        end = self.page.evaluate(
            "([s, o]) => Math.max(0, Math.min(document.documentElement.scrollHeight - innerHeight,"
            " document.querySelector(s).getBoundingClientRect().top + scrollY - o))",
            [selector, offset],
        )
        n = 1 if self.preview else max(int(seconds * FPS), 1)
        for i in range(1, n + 1):
            e = i / n
            e = e * e * (3 - 2 * e)
            self.page.evaluate("(y) => window.scrollTo(0, y)", start + (end - start) * e)
            if not self.preview:
                self.hold(1 / FPS)

    def ring(self, selector: str, seconds: float = 0.7) -> None:
        self.page.eval_on_selector(selector, "e => e.classList.add('vid-ring')")
        self.hold(seconds)
        self.page.eval_on_selector(selector, "e => e.classList.remove('vid-ring')")

    def encode(self, fade_in: bool = False, fade_out: bool = False) -> Path:
        listing = self.dir / "list.txt"
        lines = []
        for path, sec in self.beats:
            lines += [f"file '{path}'", f"duration {sec:.4f}"]
        lines.append(f"file '{self.beats[-1][0]}'")
        listing.write_text("\n".join(lines))
        total = sum(sec for _, sec in self.beats)
        vf = [f"fps={FPS}", "format=yuv420p"]
        if fade_in:
            vf.append("fade=t=in:st=0:d=0.4")
        if fade_out:
            vf.append(f"fade=t=out:st={total - 0.6:.2f}:d=0.6")
        tmp, final = OUT / f"{self.name}.tmp.mp4", OUT / f"{self.name}.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-vf", ",".join(vf), "-t", f"{total:.3f}", "-c:v", "libx264", "-crf", "18",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", str(tmp)],
            check=True,
        )  # fmt: skip
        tmp.rename(final)
        return final


def card(page: Page, title: str, body: str, dark: bool = False) -> None:
    bg, fg = ("#15221b", "#ffffff") if dark else ("#edf2ee", "#15221b")
    page.set_content(CARD.format(title=title, body=body, bg=bg, fg=fg))


def film(preview: bool) -> list[Path]:
    res = json.loads((ROOT / "docs" / "data" / "results.json").read_text())
    off, new = res["official"], res["new_store"]
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    handler = functools.partial(quiet, directory=str(ROOT / "docs"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    files = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=SCALE)

        def app() -> None:
            page.goto(url)
            page.wait_for_selector("#sheet tbody tr")
            page.add_style_tag(content=FILM_CSS)

        s = Scene("01-waste", page, preview)
        card(page, "Every evening, shops bin fresh food they ordered and never sold.",
             "<p>The world wasted 1.05 billion tonnes of food in 2022.<br>"
             "131 million tonnes of it in retail.</p><small>UNEP Food Waste Index Report 2024</small>",
             dark=True)  # fmt: skip
        s.hold(8)
        files.append(s.encode(fade_in=True))

        s = Scene("02-why", page, preview)
        share = f"{100 * off['stockout_day_share']:.0f}%"
        card(page, "Most stores order from last week's sales.",
             "<p>But when a shelf runs empty, the till stops counting while people keep coming.</p>"
             f"<p>In the data used here, that happened on <b>{share}</b> of product-days.</p>")  # fmt: skip
        s.hold(9)
        files.append(s.encode())

        s = Scene("03-hidden", page, preview)
        app()
        s.scroll("#hidden", seconds=0.01)
        s.caption("A real product on a real day in a real store.")
        s.hold(3)
        page.clock.install()
        page.click("#play")
        for _ in range(24):
            page.clock.run_for(130)
            if not preview:
                s.hold(4 / FPS)
        say = page.inner_text("#replay-say .unit")
        label = page.eval_on_selector("#replay-chart svg text", "e => e.textContent")
        empty = label.replace("shelf empty from", "It sold out at")
        s.caption(say.replace("The till recorded", f"{empty}. The till recorded"))
        s.hold(9)
        files.append(s.encode())

        s = Scene("04-how", page, preview)
        card(page, "UnsoldZero",
             "<ol><li>Estimates the demand that sold-out days hide.</li>"
             "<li>Predicts the range of tomorrow's demand for every product.</li>"
             "<li>Orders just enough to serve the share of demand you choose.</li></ol>")  # fmt: skip
        s.hold(10)
        files.append(s.encode())

        s = Scene("05-order", page, preview)
        app()
        s.caption("Tomorrow's order sheet for a store the model has never seen.")
        s.hold(6)
        s.scroll("#order", offset=20)
        s.caption(
            "Choose how much demand to serve. Both columns are held to the same availability."
        )
        s.ring("#levels label:nth-of-type(6) span")
        page.click("#levels label:nth-of-type(6)")
        s.hold(3.5)
        s.ring("#levels label:nth-of-type(4) span")
        page.click("#levels label:nth-of-type(4)")
        s.hold(2.5)
        s.scroll("#sheet", offset=20, seconds=0.8)
        s.caption("Yellow marks what each way of ordering left unsold that day.")
        s.hold(6)
        s.scroll("#sheet tfoot", offset=430, seconds=1.2)
        rule_left = page.inner_text("#sheet tfoot td:nth-child(6)")
        uz_left = page.inner_text("#sheet tfoot td:nth-child(7)")
        products = page.inner_text("#sheet tfoot td:nth-child(1)").lower()
        s.caption(f"That day, across {products}: {rule_left} units left by the 7-day rule, "
                  f"{uz_left} by UnsoldZero.")  # fmt: skip
        s.hold(7)
        files.append(s.encode())

        s = Scene("06-replay", page, preview)
        s.scroll("#proof", seconds=0.9)
        less = page.inner_text("#proof-say .sticker")
        served = page.inner_text("#proof-say strong:nth-of-type(1)")
        s.caption(
            f"Over the evaluation week both served {served} of demand. UnsoldZero left {less} unsold."
        )
        s.hold(8)
        s.ring("#windows button:nth-of-type(2)")
        page.click("#windows button:nth-of-type(2)")
        less28 = page.inner_text("#proof-say .sticker")
        s.caption(f"Over the last 28 days: {less28} unsold.")
        s.hold(5)
        files.append(s.encode())

        s = Scene("07-measured", page, preview)
        s.scroll("#measured", seconds=0.9)
        s.caption(f"Across 898 stores and {off['rows']:,} store-product-days: "
                  f"{pct(off['vs_strongest'][0])} less unsold than the strongest baseline, serving 90% of demand.")  # fmt: skip
        s.hold(8)
        s.caption(f"On {new['stores']} stores the model never saw, with no store or product ids: "
                  f"{pct(new['vs_strongest'][0])}.")  # fmt: skip
        s.hold(7)
        files.append(s.encode())

        s = Scene("08-yours", page, preview)
        s.scroll("#yours", seconds=0.9)
        s.caption(
            "No hardware, no integration. A CSV of daily sales is enough, and it stays in the browser."
        )
        s.hold(6)
        s.ring("#sample")
        page.click("#sample")
        page.wait_for_function(
            "document.querySelector('#upload-msg').textContent.includes('Loaded')"
        )
        s.scroll("#order", offset=20, seconds=0.01)
        s.caption("The same model, on the uploaded store: tomorrow's order for every product.")
        s.hold(6)
        files.append(s.encode())

        s = Scene("09-close", page, preview)
        card(page, "Order what will sell tomorrow.",
             "<p>These results replay real demand records with different orders. "
             "They are not a field trial.</p>"
             "<p>Open source, every number reproducible:<br>github.com/Bugeon151/unsoldzero</p>",
             dark=True)  # fmt: skip
        s.hold(9)
        files.append(s.encode(fade_out=True))
        browser.close()
    server.shutdown()
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preview", action="store_true", help="key stills only, no motion")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = film(a.preview)
    if a.preview:
        return
    listing = OUT / "scenes.txt"
    listing.write_text("\n".join(f"file '{f}'" for f in files))
    tmp, final = OUT / "demo.tmp.mp4", OUT / "unsoldzero-demo.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c", "copy", "-movflags", "+faststart", str(tmp)],
        check=True,
    )  # fmt: skip
    tmp.rename(final)
    print(final)


if __name__ == "__main__":
    main()
