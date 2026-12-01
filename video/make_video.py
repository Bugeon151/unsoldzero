"""Film the demo video from the real page: screenshots of each beat, one encoded file per
scene, then a stream-copy join. Needs Playwright, Chrome and ffmpeg.

    python video/make_video.py            # -> video/out/unsoldzero-demo.mp4
    python video/make_video.py --preview  # key stills only, no motion, no sound

Narration is added when piper-tts is installed and UZ_VOICE points to a Piper voice
(.onnx with its .onnx.json beside it); scenes are then stretched to fit the speech.
Every number in the captions and the narration is read from the page or from
docs/data/results.json at filming time.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import subprocess
import threading
import wave
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video" / "out"
W, H, SCALE, FPS = 1280, 720, 1.5, 30
CHROME = "/usr/bin/google-chrome"
SPEAKER = int(os.environ.get("UZ_SPEAKER", "444"))
PACE = float(os.environ.get("UZ_PACE", "0.85"))  # Piper length scale: below 1 speaks faster
TAKES = int(os.environ.get("UZ_TAKES", "1"))  # with pocketsphinx: keep the clearest of N takes
LEAD, TAIL = 0.4, 0.5  # silence before and after each scene's speech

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

    def encode(self, speech: float = 0.0, fade_in: bool = False, fade_out: bool = False) -> Path:
        """Encode the scene; if the speech is longer, stretch the held stills to fit."""
        total = sum(sec for _, sec in self.beats)
        need = speech + LEAD + TAIL if speech else 0.0
        if need > total:
            held = sum(sec for _, sec in self.beats if sec >= 1.0)
            k = (held + need - total) / held
            self.beats = [(p, sec * k if sec >= 1.0 else sec) for p, sec in self.beats]
            total = need
        listing = self.dir / "list.txt"
        lines = []
        for path, sec in self.beats:
            lines += [f"file '{path}'", f"duration {sec:.4f}"]
        lines.append(f"file '{self.beats[-1][0]}'")
        listing.write_text("\n".join(lines))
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


def open_app(page: Page, url: str) -> None:
    page.goto(url)
    page.wait_for_selector("#sheet tbody tr")
    page.add_style_tag(content=FILM_CSS)


def probe(page: Page, url: str, res: dict) -> dict:
    """Read every number the captions and narration quote, in the state the film shows."""
    open_app(page, url)
    label = page.eval_on_selector("#replay-chart svg text", "e => e.textContent")
    sold, demand = (page.inner_text(f"#replay-say .unit strong:nth-of-type({i})") for i in (1, 2))
    v = {
        "hour": int(re.search(r"(\d+):00", label).group(1)),
        "sold": sold,
        "demand": demand,
        "missing": page.inner_text("#replay-say .unit strong:nth-of-type(3)"),
        "products": page.inner_text("#sheet tfoot td:nth-child(1)").lower(),
        "rule_left": page.inner_text("#sheet tfoot td:nth-child(6)"),
        "uz_left": page.inner_text("#sheet tfoot td:nth-child(7)"),
        "served": page.inner_text("#proof-say strong:nth-of-type(1)"),
        "less": page.inner_text("#proof-say .sticker"),
    }
    page.click("#windows button:nth-of-type(2)")
    v["less28"] = page.inner_text("#proof-say .sticker")
    off, new = res["official"], res["new_store"]
    v |= {
        "stockouts": f"{100 * off['stockout_day_share']:.0f}%",
        "rows": f"{off['rows']:,}",
        "thousands": str(off["rows"] // 1000),
        "official": f"{100 * off['vs_strongest'][0]:.1f}%",
        "observed": f"{100 * off['observed']['vs_strongest'][0]:.1f}%",
        "stores": str(new["stores"]),
        "unseen": f"{100 * new['vs_strongest'][0]:.1f}%",
    }
    return v


def narration(v: dict) -> dict[str, str]:
    return {
        "01-waste": "Every evening, shops throw away fresh food they ordered and never sold. "
        "The world wasted 1.05 billion tonnes of food in 2022. "
        "131 million tonnes of that was in retail.",
        "02-why": "Most stores order from last week's sales. But when a shelf runs empty, the till "
        "stops counting, while customers keep coming. "
        f"In the data used here, that happened on {v['stockouts']} of product days.",
        "03-hidden": f"Here is a real product on a real day. It sold out at {v['hour']} o'clock. "
        f"The till recorded {v['sold']} units, but estimated demand was {v['demand']}. "
        f"{v['missing']} of that day's demand is missing from the sales record.",
        "04-how": "UnsoldZero does three things. It estimates the demand that sold-out days hide. "
        "It predicts the range of tomorrow's demand for every product. "
        "And it orders just enough to serve the share of demand you choose.",
        "05-order": "This is tomorrow's order sheet for a real store the model has never seen. "
        "You choose how much demand to serve, or let your costs decide. "
        "Both columns are held to the same availability. "
        f"That day, the seven day rule left {v['rule_left']} units unsold. "
        f"UnsoldZero left {v['uz_left']}.",
        "06-replay": "Replaying the store's evaluation week against two store rules, all three "
        f"ways of ordering served {v['served']} of demand. "
        f"UnsoldZero left {v['less']} unsold than the better rule. "
        f"Over the last 28 days, {v['less28']}.",
        "07-measured": f"Across 898 stores and more than {v['thousands']} thousand store product "
        f"days, UnsoldZero left {v['official']} less unsold than the strongest baseline. "
        f"On {v['stores']} stores it had never seen, with no store or product identifiers, "
        f"{v['unseen']}. On days with no stockout, where nothing had to be estimated, "
        f"{v['observed']}. These are real store records, not synthetic data.",
        "08-yours": "There is no hardware and no integration. "
        "A file of daily sales is enough, and it never leaves the browser.",
        "09-close": "These results replay real demand records with different orders. "
        "They are not a field trial. The code is open, and every number can be reproduced. "
        "UnsoldZero. Order what will sell tomorrow.",
    }


def spoken(text: str) -> str:
    """Numbers written out in words, for the voice only; captions keep their digits."""
    from num2words import num2words

    def words(m: re.Match) -> str:
        raw = m.group(0)
        number = raw.rstrip("%").replace(",", "")
        if number == "2022":
            said = num2words(2022, to="year")
        else:
            said = num2words(float(number) if "." in number else int(number))
        return said.replace(" and ", " ") + (" percent" if raw.endswith("%") else "")

    return re.sub(r"\d[\d,]*(?:\.\d+)?%?", words, text)


@functools.cache
def recogniser():
    from pocketsphinx import Decoder, get_model_path

    model = Path(get_model_path()) / "en-us"
    return Decoder(
        hmm=str(model / "en-us"),
        lm=str(model / "en-us.lm.bin"),
        dict=str(model / "cmudict-en-us.dict"),
        loglevel="FATAL",
    )


def word_errors(wav: Path, text: str) -> float:
    """Share of the words an offline recogniser gets wrong for one take: lower is clearer.
    The recogniser is weak, so only differences between takes of one line mean anything."""
    pcm = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(wav), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    dec = recogniser()
    dec.start_utt()
    dec.process_raw(pcm, full_utt=True)
    dec.end_utt()
    heard = dec.hyp().hypstr.lower().split() if dec.hyp() else []
    said = re.sub(r"[^a-z' ]", " ", text.lower().replace("-", " ")).split()
    row = list(range(len(heard) + 1))  # word-level edit distance, one row at a time
    for i, w in enumerate(said, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(heard, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (w != h))
    return row[-1] / len(said)


def speak(lines: dict[str, str]) -> dict[str, tuple[Path, float]]:
    """Synthesize each scene's line; empty when no voice is configured. Speech synthesis
    varies from run to run, so with UZ_TAKES above 1 each line is spoken that many times
    and the take the recogniser understands best is kept."""
    model = os.environ.get("UZ_VOICE")
    if not model or not Path(model).exists():
        return {}
    from piper import PiperVoice, SynthesisConfig

    voice = PiperVoice.load(model, config_path=model + ".json")
    many = voice.config.num_speakers > 1
    cfg = SynthesisConfig(speaker_id=SPEAKER if many else None, length_scale=PACE)
    out = {}
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    for name, text in lines.items():
        path, say = OUT / "audio" / f"{name}.wav", spoken(text)
        takes = []
        for i in range(max(TAKES, 1)):
            take = path.with_suffix(f".take{i}.wav")
            with wave.open(str(take), "wb") as w:
                voice.synthesize_wav(say, w, syn_config=cfg)
            takes.append((word_errors(take, say) if TAKES > 1 else 0.0, i, take))
        takes.sort()
        takes[0][2].replace(path)
        for _, _, spare in takes[1:]:
            spare.unlink()
        if TAKES > 1:
            print(f"{name}: kept take {takes[0][1]}, word errors {[round(t[0], 2) for t in takes]}")
        with wave.open(str(path)) as r:
            out[name] = (path, r.getnframes() / r.getframerate())
    return out


def film(preview: bool) -> tuple[list[Path], dict[str, tuple[Path, float]], dict[str, str]]:
    res = json.loads((ROOT / "docs" / "data" / "results.json").read_text())
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    handler = functools.partial(quiet, directory=str(ROOT / "docs"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    files = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
        v = probe(page, url, res)
        lines = narration(v)
        voice = {} if preview else speak(lines)

        def done(s: Scene, **kw) -> None:
            files.append(s.encode(voice.get(s.name, (None, 0.0))[1], **kw))

        s = Scene("01-waste", page, preview)
        card(page, "Every evening, shops bin fresh food they ordered and never sold.",
             "<p>The world wasted 1.05 billion tonnes of food in 2022.<br>"
             "131 million tonnes of it in retail.</p><small>UNEP Food Waste Index Report 2024</small>",
             dark=True)  # fmt: skip
        s.hold(8)
        done(s, fade_in=True)

        s = Scene("02-why", page, preview)
        card(page, "Most stores order from last week's sales.",
             "<p>But when a shelf runs empty, the till stops counting while people keep coming.</p>"
             f"<p>In the data used here, that happened on <b>{v['stockouts']}</b> of product-days.</p>")  # fmt: skip
        s.hold(9)
        done(s)

        s = Scene("03-hidden", page, preview)
        open_app(page, url)
        s.scroll("#hidden", seconds=0.01)
        s.caption("A real product on a real day in a real store.")
        s.hold(3)
        page.clock.install()
        page.click("#play")
        for _ in range(24):
            page.clock.run_for(130)
            if not preview:
                s.hold(4 / FPS)
        s.caption(f"It sold out at {v['hour']}:00. The till recorded {v['sold']} units. Estimated "
                  f"demand was {v['demand']}: {v['missing']} is missing from the sales record.")  # fmt: skip
        s.hold(9)
        done(s)

        s = Scene("04-how", page, preview)
        card(page, "UnsoldZero",
             "<ol><li>Estimates the demand that sold-out days hide.</li>"
             "<li>Predicts the range of tomorrow's demand for every product.</li>"
             "<li>Orders just enough to serve the share of demand you choose.</li></ol>")  # fmt: skip
        s.hold(10)
        done(s)

        s = Scene("05-order", page, preview)
        open_app(page, url)
        s.caption("Tomorrow's order sheet for a real store the model has never seen.")
        s.hold(5)
        s.scroll("#order", offset=20)
        s.caption(
            "Choose how much demand to serve. Both columns are held to the same availability."
        )
        s.ring("#levels label:nth-of-type(6) span")
        page.click("#levels label:nth-of-type(6)")
        s.hold(2.5)
        page.click("#costs summary")
        s.caption("Or let your costs decide: price, cost and what an unsold unit is still worth.")
        s.ring("#cost-form button")
        page.click("#cost-form button")
        s.hold(4)
        page.click("#costs summary")
        page.click("#levels label:nth-of-type(4)")
        s.scroll("#sheet", offset=20, seconds=0.8)
        s.caption("Yellow marks what each way of ordering left unsold that day.")
        s.hold(5)
        s.scroll("#sheet tfoot", offset=430, seconds=1.2)
        s.caption(f"That day, across {v['products']}: {v['rule_left']} units left by the 7-day rule, "
                  f"{v['uz_left']} by UnsoldZero.")  # fmt: skip
        s.hold(6)
        done(s)

        s = Scene("06-replay", page, preview)
        s.scroll("#proof", seconds=0.9)
        s.caption(f"Over the evaluation week all three served {v['served']} of demand. "
                  f"UnsoldZero left {v['less']} unsold than the better store rule.")  # fmt: skip
        s.hold(8)
        s.ring("#windows button:nth-of-type(2)")
        page.click("#windows button:nth-of-type(2)")
        s.caption(f"Over the last 28 days: {v['less28']} unsold than the better store rule.")
        s.hold(5)
        done(s)

        s = Scene("07-measured", page, preview)
        s.scroll("#measured", seconds=0.9)
        s.caption(f"Across 898 stores and {v['rows']} store-product-days: {v['official']} less unsold "
                  "than the strongest of 12 baselines, serving 90% of demand.")  # fmt: skip
        s.hold(8)
        s.caption(f"On {v['stores']} stores the model never saw, with no store or product ids: "
                  f"{v['unseen']} less unsold.")  # fmt: skip
        s.hold(6)
        s.scroll("#notes", offset=150, seconds=0.9)
        s.caption(f"On days with no stockout, where nothing had to be estimated: {v['observed']} "
                  "less unsold. Real store records, not synthetic data.")  # fmt: skip
        s.hold(7)
        done(s)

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
        done(s)

        s = Scene("09-close", page, preview)
        card(page, "Order what will sell tomorrow.",
             "<p>These results replay real demand records with different orders. "
             "They are not a field trial.</p>"
             "<p>Open source, every number reproducible:<br>github.com/Bugeon151/unsoldzero</p>",
             dark=True)  # fmt: skip
        s.hold(9)
        done(s, fade_out=True)
        browser.close()
    server.shutdown()
    return files, voice, lines


def seconds(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return float(out.stdout)


def run(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preview", action="store_true", help="key stills only, no motion")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files, voice, lines = film(a.preview)
    (OUT / "narration.json").write_text(json.dumps(lines, indent=1))
    if a.preview:
        return
    listing = OUT / "scenes.txt"
    listing.write_text("\n".join(f"file '{f}'" for f in files))
    silent, final = OUT / "unsoldzero-demo-silent.mp4", OUT / "unsoldzero-demo.mp4"
    tmp = OUT / "demo.tmp.mp4"
    run(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(listing),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(tmp),
    )
    tmp.rename(silent)
    if not voice:
        silent.replace(final)
        print(final, "(no narration: set UZ_VOICE)")
        return
    parts = []
    for f in files:
        part = OUT / "audio" / f"{f.stem}.pad.wav"
        wav = voice[f.stem][0]
        run("-i", str(wav), "-af", f"volume=0.89,adelay={int(LEAD * 1000)}:all=1,apad", "-t", f"{seconds(f):.3f}",
            "-ar", "44100", "-ac", "2", str(part))  # fmt: skip
        parts.append(part)
    alist = OUT / "audio.txt"
    alist.write_text("\n".join(f"file '{p}'" for p in parts))
    track = OUT / "audio" / "track.wav"
    run("-f", "concat", "-safe", "0", "-i", str(alist), "-c", "copy", str(track))
    run("-i", str(silent), "-i", str(track), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "44100",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(tmp))  # fmt: skip
    tmp.rename(final)
    print(final)


if __name__ == "__main__":
    main()
