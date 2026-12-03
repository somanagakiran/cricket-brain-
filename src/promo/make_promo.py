"""Record a narrated promo video of the Cricket Brain web app.

Everything runs locally:
  * voice  - Windows' built-in "Microsoft Heera" (female, Indian English) text-to-speech
  * video  - Playwright drives the real app in Microsoft Edge and records the screen
  * mixing - a bundled ffmpeg joins video + voice into an MP4

Usage (the app must be running:  python -m src.api.server):
    python -m src.promo.make_promo
Output: outputs/promo/cricket_brain_promo.mp4  (1920x1080)
"""
import json
import subprocess
import time
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import requests
from playwright.sync_api import sync_playwright

from src.config import OUTPUTS_DIR

APP = "http://127.0.0.1:8000"
OUT = OUTPUTS_DIR / "promo"
VOICE_DIR = OUT / "voice"
W, H = 1920, 1080
VOICE = "Microsoft Heera"     # fallback: "Microsoft Zira"
GAP = 0.7                      # seconds of breathing room after each scene
ZOOM = 1.4                     # page zoom in the recording

# ---------------------------------------------------------------------------
# The script. Short sentences read better with text-to-speech.
# ---------------------------------------------------------------------------
SCENES = [
    ("title", "This is Cricket Brain. Match notes for coaches, built from every ball of I P L cricket since 2008. "
              "Let me show you around."),
    ("live_intro", "Start with the Live page. You type in the scoreboard, just as you see it at the ground. "
                   "Here, the chasing side is one twenty for four, after fourteen overs, chasing one ninety at the Wankhede."),
    ("live_change", "Watch what happens when the score changes. Everything updates instantly. "
                    "The chance of winning, the runs needed, the required rate, and the par score for this ground."),
    ("next_ball", "Next, what the very next ball is worth. A dot, a single, a four, a six, or a wicket. "
                  "Each one shows exactly how much the chance moves. So the captain knows, right now, "
                  "whether to attack, or to protect."),
    ("planner", "This is the part coaches love. The next three overs, planned out. "
                "Lose no wickets, and you need this many runs. Lose two, and you need this many. "
                "The grid shows every combination, so the plan is clear before the over even starts."),
    ("bowling_side", "And it works for both dugouts. Switch to the bowling side, and the same numbers become a target to defend. "
                     "Keep them under this score, and you stay ahead."),
    ("opposition", "Now, the Opposition page. Pick any batter, and you get a scouting report. "
                   "Not just averages, but a bowling plan. What to bowl, when to bowl it, and what to avoid."),
    ("evidence", "Every line carries an evidence mark. Three dots means hundreds of balls back it up. "
                 "One dot means, treat it with care. And every number is compared with the league, in the same phase, "
                 "so you see real strengths, and real weaknesses."),
    ("details", "Pace and spin, from the powerplay to the death overs. Every type of bowler. "
                "How he gets out, compared with everyone else. And how quickly he gets going."),
    ("grounds", "The Grounds page answers a simple question. What total is enough here? "
                "At the Chinnaswamy, two fifteen wins about half the time. Two thirty five makes it seven in ten. "
                "Change the ground, and the answer changes with it."),
    ("matches", "Every match can be replayed, ball by ball. The line shows who was ahead at every moment. "
                "Move along it, and you see the score at that ball. Below are the turning points, "
                "the exact deliveries that decided the game."),
    ("honest", "And this is what makes it different. It shows you how accurate it is. "
               "The models learnt from past seasons, and were then tested on the 2026 season, which they had never seen. "
               "When it says seventy percent, it happens about seventy percent of the time."),
    ("hood", "Under the hood, this is serious machine learning. Training split by season, so there is no peeking at the future. "
             "Models that know how many overs the best bowlers still have, and how much batting is still to come. "
             "Rules that keep every curve making cricket sense. And it all runs on one laptop, with no internet, and no paid services."),
    ("end", "Cricket Brain. Clear numbers, plain language, and a plan for the next over. Built for coaches."),
]


# ---------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------
def make_voice() -> dict[str, float]:
    """Generate one WAV per scene with Windows TTS. Returns {scene: seconds}."""
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [{"text": t, "path": str(VOICE_DIR / f"{k}.wav")} for k, t in SCENES]
    (VOICE_DIR / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    ps = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {{ $s.SelectVoice("{VOICE}") }} catch {{ $s.SelectVoice("Microsoft Zira Desktop") }}
$s.Rate = -1
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($j in (Get-Content -Raw -Encoding UTF8 "{VOICE_DIR / 'jobs.json'}" | ConvertFrom-Json)) {{
  $s.SetOutputToWaveFile($j.path, $fmt); $s.Speak($j.text)
}}
$s.Dispose()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    out = {}
    for k, _ in SCENES:
        with wave.open(str(VOICE_DIR / f"{k}.wav")) as w:
            out[k] = w.getnframes() / w.getframerate()
    return out


def mix_voice(offsets: dict[str, float], total: float) -> Path:
    """Place each scene's WAV at the second it started in the video."""
    rate = 24000
    track = np.zeros(int((total + 1) * rate), dtype=np.int16)
    for k, t0 in offsets.items():
        with wave.open(str(VOICE_DIR / f"{k}.wav")) as w:
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        i = int(t0 * rate)
        n = min(len(data), len(track) - i)
        track[i:i + n] = data[:n]
    path = OUT / "voice_full.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(track.tobytes())
    return path


# ---------------------------------------------------------------------------
# Overlays injected into the page: caption bar, visible cursor, highlight box
# ---------------------------------------------------------------------------
OVERLAY_JS = """
(() => {
  // set_content() rewrites the document but keeps the window, so check the DOM, not a window flag
  if (document.getElementById('__cap')) return;
  const st = document.createElement('style');
  st.textContent = `
    #__cap { position: fixed; left: 50%; bottom: 22px; transform: translateX(-50%); z-index: 99999;
      max-width: 1400px; width: max-content; background: #1e1c19; color: #fbf7ee; padding: 14px 28px 16px;
      font: 30px/1.4 "Iowan Old Style","Palatino Linotype",Georgia,serif; border-radius: 3px;
      box-shadow: 0 6px 24px rgba(0,0,0,.18); opacity: 0; transition: opacity .25s; text-align: center; }
    #__cap.on { opacity: .96; }
    #__cur { position: fixed; z-index: 100000; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%;
      border: 2.5px solid #1e1c19; background: rgba(255,255,255,.55); pointer-events: none; transition: transform .12s; }
    #__cur.down { transform: scale(.7); background: rgba(30,28,25,.35); }
    #__mark { position: absolute; z-index: 99998; border: 2.5px solid #1e1c19; border-radius: 5px; pointer-events: none;
      transition: all .45s cubic-bezier(.2,.7,.2,1); opacity: 0; box-shadow: 0 0 0 6px rgba(247,244,237,.0); }
    #__mark.on { opacity: 1; }`;
  document.documentElement.appendChild(st);
  const add = (id) => { const d = document.createElement('div'); d.id = id; document.documentElement.appendChild(d); return d; };
  const cap = add('__cap'), cur = add('__cur'), mark = add('__mark'), sync = add('__sync');
  Object.assign(sync.style, { position: 'fixed', left: '0', top: '0', width: '16px', height: '16px', zIndex: 100001 });
  window.__sync = (rgb) => { sync.style.background = `rgb(${rgb.join(',')})`; };
  cur.style.left = '960px'; cur.style.top = '600px';
  addEventListener('mousemove', e => { cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', () => cur.classList.add('down'), true);
  addEventListener('mouseup', () => cur.classList.remove('down'), true);
  let timers = [];
  window.__caption = (parts) => {
    timers.forEach(clearTimeout); timers = [];
    let t = 0;
    parts.forEach(([text, ms]) => { timers.push(setTimeout(() => { cap.textContent = text; cap.classList.add('on'); }, t)); t += ms; });
    timers.push(setTimeout(() => cap.classList.remove('on'), t));
  };
  window.__mark = (sel, pad = 10) => {
    const el = document.querySelector(sel); if (!el) { mark.classList.remove('on'); return; }
    const r = el.getBoundingClientRect();
    Object.assign(mark.style, { left: (r.left + scrollX - pad) + 'px', top: (r.top + scrollY - pad) + 'px',
                                width: (r.width + 2 * pad) + 'px', height: (r.height + 2 * pad) + 'px' });
    mark.classList.add('on');
  };
  window.__unmark = () => mark.classList.remove('on');
})();
"""

CARD = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="{app}/static/style.css">
<style>
 body {{ display:flex; align-items:center; justify-content:center; height:100vh; margin:0; }}
 .card {{ width: 1000px; padding: 0 30px; margin-top: -40px; }}
 .card h1 {{ font-size: 68px; margin: 0 0 10px; letter-spacing: -1px; }}
 .card .sub {{ font: italic 25px var(--serif); color: var(--ink-3); margin: 0 0 26px; }}
 .card .rule {{ border-top: 3px solid var(--ink); width: 120px; margin: 0 0 24px; }}
 .card ul {{ list-style: none; padding: 0; margin: 0; font: 23px/1.5 var(--serif); }}
 .card li {{ padding: 10px 0; border-bottom: 1px solid var(--rule); display:grid; grid-template-columns: 60px 1fr; opacity:0;
            animation: in .6s ease forwards; }}
 .card li b {{ color: var(--ink-3); font-weight: 600; }}
 @keyframes in {{ from {{ opacity:0; transform: translateY(8px) }} to {{ opacity:1; transform:none }} }}
 .fade {{ opacity:0; animation: in 1s ease .3s forwards; }}
</style></head><body><div class="card">{body}</div></body></html>"""

TITLE = """<p class="kicker fade" style="font-size:15px">Match notes for coaches</p>
<h1 class="fade">Cricket Brain</h1><div class="rule fade"></div>
<p class="sub fade">Every ball of IPL cricket since 2008, turned into a plan for the next over.</p>"""

HOOD = """<p class="kicker" style="font-size:15px">Under the hood</p><h1 style="font-size:50px">Serious, and honest</h1>
<div class="rule"></div><ul>
<li style="animation-delay:.6s"><b>1</b>Trained on 2008–2024, tested once on 2026 - a season it never saw</li>
<li style="animation-delay:3.2s"><b>2</b>Knows which bowlers still have overs, and how much batting is left</li>
<li style="animation-delay:6.4s"><b>3</b>Built-in cricket rules: needing more runs can never raise your chances</li>
<li style="animation-delay:9.6s"><b>4</b>Runs on one laptop · no internet · no paid services · retrain with new matches</li></ul>"""

END = """<h1 class="fade">Cricket Brain</h1><div class="rule fade"></div>
<p class="sub fade">Clear numbers. Plain language. A plan for the next over.</p>
<p class="fade" style="font:20px var(--sans);color:var(--ink-2)">Built for coaches.</p>"""


# ---------------------------------------------------------------------------
# Recording helpers
# ---------------------------------------------------------------------------
SYNC_PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
                (240, 50, 230), (210, 245, 60), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128),
                (128, 128, 0), (255, 225, 25), (0, 0, 0), (255, 255, 255)]


def sync_color(i: int) -> list[int]:
    """A distinct colour per scene for the hidden sync marker."""
    return list(SYNC_PALETTE[i % len(SYNC_PALETTE)])


def detect_scene_starts(video: Path, fps: int = 30) -> dict[str, float]:
    """Read the sync marker in every frame; return when each scene's colour first appears."""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    raw = subprocess.run([ff, "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps},crop=8:8:4:4",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 8 * 8, 3).mean(axis=1)
    pal = np.array([sync_color(i) for i in range(len(SCENES))], dtype=float)
    dist = np.linalg.norm(frames[:, None, :] - pal[None, :, :], axis=2)
    idx = dist.argmin(axis=1)
    ok = dist.min(axis=1) < 60
    starts: dict[str, float] = {}
    for f, (i, good) in enumerate(zip(idx, ok)):
        key = SCENES[i][0]
        # first frame of a colour, held for >=3 frames, after the previous scene
        if good and key not in starts and all(idx[f:f + 3] == i):
            if not starts or f / fps > max(starts.values()):
                starts[key] = f / fps
    return starts


class Director:
    def __init__(self, page, durations):
        self.page, self.dur = page, durations
        self.t0 = time.monotonic()
        self.offsets: dict[str, float] = {}
        self.current: int | None = None

    def wait(self, s: float):
        self.page.wait_for_timeout(int(s * 1000))

    def caption(self, key: str, text: str):
        """Show the narration as captions, sentence by sentence, timed by length."""
        sents = [x.strip() + "." for x in text.replace("?", ".").split(".") if x.strip()]
        total_chars = sum(len(s) for s in sents)
        ms = self.dur[key] * 1000
        parts = [[s.replace("I P L", "IPL"), int(ms * len(s) / total_chars)] for s in sents]
        self.page.evaluate("p => window.__caption && window.__caption(p)", parts)

    def overlay(self):
        self.page.evaluate(OVERLAY_JS)
        if self.current is not None:
            self.page.evaluate("c => window.__sync(c)", sync_color(self.current))

    def move_to(self, selector: str, steps: int = 30, click: bool = False, dx: float = 0.5, dy: float = 0.5):
        # The app re-draws parts of the page after every change, so an element can be
        # replaced while we move to it: retry once, then skip rather than fail the recording.
        box = None
        for _ in range(2):
            try:
                loc = self.page.locator(selector).first
                if self.page.locator(selector).count() == 0:
                    break
                loc.scroll_into_view_if_needed(timeout=3000)
                box = loc.bounding_box(timeout=3000)
                break
            except Exception:
                self.wait(0.4)
        if not box:
            print(f"    (skip: {selector})")
            return
        x, y = box["x"] + box["width"] * dx, box["y"] + box["height"] * dy
        self.page.mouse.move(x, y, steps=steps)
        if click:
            self.page.mouse.down(); self.wait(0.08); self.page.mouse.up()

    def type_into(self, selector: str, text: str, delay: int = 140):
        self.move_to(selector, click=True)
        self.page.keyboard.press("Control+A")
        self.page.keyboard.type(text, delay=delay)

    def mark(self, selector: str, pad: int = 10):
        self.page.evaluate("([s, p]) => window.__mark(s, p)", [selector, pad])

    def unmark(self):
        self.page.evaluate("window.__unmark()")

    def scroll_to(self, selector: str, offset: int = 140):
        self.page.evaluate("""([s, o]) => { const e = document.querySelector(s);
            window.scrollTo({top: e.getBoundingClientRect().top + scrollY - o, behavior: 'smooth'}); }""", [selector, offset])
        self.wait(0.9)

    def scene(self, key: str, actions):
        text = dict(SCENES)[key]
        start = time.monotonic()
        self.offsets[key] = start - self.t0
        self.current = [k for k, _ in SCENES].index(key)
        self.page.evaluate("c => window.__sync && window.__sync(c)", sync_color(self.current))
        self.caption(key, text)
        actions()
        left = self.dur[key] + GAP - (time.monotonic() - start)
        if left > 0:
            self.wait(left)
        print(f"  {key:13s} {time.monotonic() - start:5.1f}s (voice {self.dur[key]:.1f}s)")


def show_card(d: Director, body: str):
    d.page.set_content(CARD.format(app=APP, body=body), wait_until="load")
    d.page.evaluate(f"document.body.style.zoom = '{ZOOM}'")
    d.overlay()


def goto(d: Director, hash_: str, wait_for: str):
    d.page.goto(f"{APP}/{hash_}")
    d.page.wait_for_selector(wait_for)
    d.overlay()


def record(durations: dict[str, float]) -> tuple[Path, dict[str, float], float]:
    vid_dir = OUT / "raw"
    vid_dir.mkdir(parents=True, exist_ok=True)
    for f in vid_dir.glob("*.webm"):
        f.unlink()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        # Render at 1.4x zoom so text is readable on phones and in video previews,
        # while the recording stays a crisp 1920x1080.
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vid_dir),
                                  record_video_size={"width": W, "height": H})
        # Zoom the page content (body) but not our overlays, which live on <html>.
        ctx.add_init_script(f"""document.addEventListener('DOMContentLoaded', () => {{
            document.body.style.zoom = '{ZOOM}'; }});""")
        page = ctx.new_page()
        d = Director(page, durations)
        S = d.scene

        show_card(d, TITLE)
        S("title", lambda: d.wait(0.5))

        def live_intro():
            goto(d, "#/live", ".verdict")
            d.wait(0.6)
            d.mark(".scoreboard", 6)
            d.type_into("input[name=runs]", "120"); d.type_into("input[name=wickets]", "4")
            d.type_into("input[name=overs]", "14.0"); d.type_into("input[name=target]", "190")
            d.move_to("select[name=venue]", steps=25)
        S("live_intro", live_intro)

        def live_change():
            d.unmark()
            d.type_into("input[name=runs]", "134", delay=260)
            d.wait(0.8)
            d.mark(".verdict", 12)
            d.move_to(".verdict .big", steps=30)
            d.wait(1.6)
            d.mark(".facts", 8)
            d.move_to(".facts", steps=30)
            d.wait(1.5)
            d.type_into("input[name=wickets]", "5", delay=260)
            d.wait(1.2)
            d.mark(".verdict", 12)
        S("live_change", live_change)

        def next_ball():
            d.mark(".balls", 10)
            for i in range(1, 6):
                d.move_to(f".ball:nth-child({i})", steps=18)
                d.wait(0.9)
        S("next_ball", next_ball)

        def planner():
            d.unmark()
            d.scroll_to(".plan-table", 260)
            d.mark(".needs", 10)
            d.move_to(".needs li:nth-child(1)", steps=25); d.wait(1.6)
            d.move_to(".needs li:nth-child(3)", steps=25); d.wait(1.6)
            d.mark(".plan-table", 8)
            d.move_to(".plan-table td.level", steps=35); d.wait(1.5)
            d.move_to(".plan-table tr:nth-child(3) td.level", steps=25)
        S("planner", planner)

        def bowling_side():
            d.unmark()
            d.page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})"); d.wait(0.9)
            d.mark("[data-side=bowl]", 6)
            d.move_to("[data-side=bowl]", click=True)
            d.wait(1.2)
            d.unmark()
            d.scroll_to(".needs", 300)
            d.mark(".needs", 10)
            d.move_to(".needs li:nth-child(1)", steps=25)
        S("bowling_side", bowling_side)

        def opposition():
            d.unmark()
            d.page.evaluate("window.scrollTo({top: 0})")
            d.move_to(".tabs a[data-tab=opposition]", click=True)
            d.page.wait_for_selector("#who")
            d.overlay()
            d.wait(0.6)
            d.type_into("#who", "RR Pant", delay=150)
            d.page.keyboard.press("Enter")
            d.page.evaluate("location.hash = '#/opposition/RR%20Pant'")
            d.page.wait_for_selector(".notes li")
            d.overlay()
            d.wait(0.6)
            d.mark(".notes", 12)
            d.move_to(".notes li:nth-child(1) p", steps=30)
        S("opposition", opposition)

        def evidence():
            d.mark(".notes li:nth-child(1) .evidence", 8)
            d.move_to(".notes li:nth-child(1) .evidence", steps=30); d.wait(2.2)
            d.mark(".notes li:nth-child(3) .evidence", 8)
            d.move_to(".notes li:nth-child(3) .evidence", steps=25); d.wait(2.0)
            d.unmark()
            d.scroll_to(".matrix", 220)
            d.mark(".matrix", 8)
            d.move_to(".matrix tr:nth-child(2) td:nth-child(4)", steps=30)
        S("evidence", evidence)

        def details():
            d.move_to(".matrix tr:nth-child(3) td:nth-child(3)", steps=25); d.wait(1.4)
            d.unmark()
            d.scroll_to(".bar-row", 200)
            d.mark(".bar-row", 6)
            d.page.evaluate("""() => { const r = document.querySelectorAll('.sheet')[3];
                 const m = document.getElementById('__mark'); const b = r.getBoundingClientRect();
                 Object.assign(m.style,{left:(b.left-8)+'px',top:(b.top+scrollY-8)+'px',width:(b.width+16)+'px',height:(b.height+16)+'px'}); }""")
            d.move_to(".bar-row:nth-child(3)", steps=30); d.wait(1.6)
            d.page.evaluate("""() => { const r = document.querySelectorAll('.sheet')[4];
                 const m = document.getElementById('__mark'); const b = r.getBoundingClientRect();
                 Object.assign(m.style,{left:(b.left-8)+'px',top:(b.top+scrollY-8)+'px',width:(b.width+16)+'px',height:(b.height+16)+'px'}); }""")
            d.move_to(".sheet:nth-of-type(2) .bar-row", steps=30)
            d.wait(1.2)
            d.page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})"); d.wait(0.6)
            d.mark(".sheet:nth-child(2) .facts", 8)
        S("details", details)

        def grounds():
            d.unmark()
            d.page.evaluate("window.scrollTo({top: 0})")
            d.move_to(".tabs a[data-tab=grounds]", click=True)
            d.page.wait_for_selector("#gc svg")
            d.overlay()
            d.mark("#gl", 10)
            d.wait(2.5)
            box = d.page.locator("#gc svg").bounding_box()
            d.mark("#gc", 6)
            for frac in (0.55, 0.62, 0.76):
                d.page.mouse.move(box["x"] + box["width"] * frac, box["y"] + box["height"] * 0.5, steps=30)
                d.wait(1.1)
            d.unmark()
            d.page.select_option("#gv", "MA Chidambaram Stadium")
            d.page.wait_for_selector("#gc svg")
            d.overlay()
            d.mark("#gl", 10)
        S("grounds", grounds)

        def matches():
            d.unmark()
            d.move_to(".tabs a[data-tab=matches]", click=True)
            d.page.wait_for_selector("tr[data-id]")
            d.overlay()
            d.move_to("tr[data-id]", steps=25, click=True)
            d.page.wait_for_selector("#wc svg")
            d.overlay()
            d.wait(0.8)
            box = d.page.locator("#wc svg").bounding_box()
            d.mark("#wc", 6)
            y = box["y"] + box["height"] * 0.6
            d.page.mouse.move(box["x"] + 60, y, steps=10)
            d.page.mouse.move(box["x"] + box["width"] * 0.95, y, steps=140)
            d.unmark()
            d.scroll_to(".turns", 300)
            d.mark(".turns", 8)
            d.move_to(".turns li:nth-child(1)", steps=25)
        S("matches", matches)

        def honest():
            d.unmark()
            d.page.evaluate("window.scrollTo({top: 0})")
            d.move_to(".tabs a[data-tab=numbers]", click=True)
            d.page.wait_for_selector("#cal svg")
            d.overlay()
            d.mark(".lede", 8)
            d.wait(2.8)
            d.mark("#cal", 6)
            box = d.page.locator("#cal svg").bounding_box()
            d.page.mouse.move(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.6, steps=20)
            d.page.mouse.move(box["x"] + box["width"] * 0.8, box["y"] + box["height"] * 0.3, steps=80)
            d.wait(1.0)
            d.mark(".grid .sheet:nth-child(2) .ledger", 8)
        S("honest", honest)

        show_card(d, HOOD)
        S("hood", lambda: d.wait(0.5))
        show_card(d, END)
        S("end", lambda: d.wait(0.5))
        d.wait(1.0)

        total = time.monotonic() - d.t0
        offsets = d.offsets
        video_path = Path(page.video.path())
        ctx.close()
        browser.close()
    return video_path, offsets, total


def mux(video: Path, voice: Path) -> Path:
    out = OUT / "cricket_brain_promo.mp4"
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(video), "-i", str(voice),
                    # same fps=30 timeline as detect_scene_starts, then paint over the sync marker
                    "-vf", "fps=30,drawbox=x=0:y=0:w=18:h=18:color=0xf7f4ed:t=fill",
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                    "-af", "loudnorm=I=-16:TP=-1.5", "-shortest", "-movflags", "+faststart", str(out)], check=True)
    return out


def main() -> None:
    requests.get(APP + "/api/meta", timeout=10).raise_for_status()
    OUT.mkdir(parents=True, exist_ok=True)
    print("1/3 voice (Microsoft Heera)...")
    dur = make_voice()
    print(f"    narration: {sum(dur.values()):.0f}s over {len(dur)} scenes")
    print("2/3 recording the app...")
    video, offsets, total = record(dur)
    print("3/3 syncing voice to picture and mixing...")
    starts = detect_scene_starts(video)
    missing = [k for k, _ in SCENES if k not in starts]
    if missing:
        print(f"    sync marker not found for {missing}; using clock times for those")
    for k, _ in SCENES:
        if k in starts:
            print(f"    {k:13s} clock {offsets[k]:6.1f}s  video {starts[k]:6.1f}s  drift {starts[k] - offsets[k]:+.1f}s")
    aligned = {k: starts.get(k, offsets[k]) for k, _ in SCENES}
    # Never let one scene's voice run into the next: start it earlier if needed (but not before its clock start).
    keys = [k for k, _ in SCENES]
    for a, b in zip(keys, keys[1:]):
        latest = aligned[b] - dur[a] - 0.15
        if aligned[a] > latest:
            aligned[a] = max(offsets[a] - 0.3, latest)
            print(f"    {a}: voice moved to {aligned[a]:.1f}s to avoid overlapping '{b}'")
    out = mux(video, mix_voice(aligned, total + 5))
    print(f"done -> {out}  ({total:.0f}s)")


if __name__ == "__main__":
    main()
