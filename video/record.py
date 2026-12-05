"""Record the demo video by driving the real app, with narration timed to each scene.

usage: python video/record.py BASE_URL OUT_DIR
  1. edge-tts narrates each scene of video/scenes.json ({...} placeholders filled from site/data/eval.json)
  2. Playwright drives the app (Chromium fake camera fed with a still photo), waiting out each narration
  3. ffmpeg lays the narration under the screen recording -> OUT_DIR/demo.mp4 (+ demo.srt)
Captions are drawn by the page itself (bottom bar), so the video and the .srt say the same thing.
"""
import sys, os, json, time, subprocess, re, base64
from playwright.sync_api import sync_playwright

BASE, OUT = sys.argv[1].rstrip("/") + "/", os.path.abspath(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "..", "site")
os.makedirs(OUT, exist_ok=True)
W, H = 1280, 800
EDGE = os.path.expanduser("~/miniconda3/bin/edge-tts")
VOICE = "en-US-AndrewNeural"
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1200/chrome-linux64/chrome")

ev = json.load(open(os.path.join(SITE, "data", "eval.json")))
A = next(r for r in ev["tables"][1]["rows"] if r["label"].startswith("Shipped head"))
Q = next(r for r in ev["tables"][1]["rows"] if r["label"].startswith("Rightbin"))
fill = {"SEOUL_A": f"{round(100 * A['contamination'])} percent", "SEOUL_Q": f"{round(100 * Q['contamination'])} percent", "SEOUL_QPI": f"{Q['questions_per_item']:.1f}",
        "SEOUL_ACC0": f"{round(100 * A['accuracy'])} percent", "SEOUL_ACC1": f"{round(100 * Q['accuracy'])} percent"}
scenes = json.load(open(os.path.join(HERE, "scenes.json")))
for s in scenes:
    s["say"] = s["say"].format(**fill) if "{" in s["say"] else s["say"]

# 1. narration
for s in scenes:
    mp3 = os.path.join(OUT, f"tts_{s['id']}.mp3")
    subprocess.run([EDGE, "--voice", VOICE, "--rate=+4%", "--text", s["say"], "--write-media", mp3], check=True, capture_output=True)
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp3], capture_output=True, text=True).stdout
    s["dur"] = float(d.strip())
    print(s["id"], round(s["dur"], 1), flush=True)

# 2. fake camera: the sample bottle on a neutral background, 960x720
cam = os.path.join(OUT, "cam.y4m")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0xd9dde2:s=960x720:d=1", "-i", os.path.join(SITE, "samples", "water-bottle.jpg"),
                "-filter_complex", "[1]scale=600:600[f];[0][f]overlay=180:60,format=yuv420p", "-frames:v", "30", "-r", "15", cam], check=True)

OVERLAY = """
(() => { if (document.getElementById('demo-cap')) return;
  const st = document.createElement('style');
  st.textContent = `#demo-cap{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);max-width:1040px;background:rgba(25,31,40,.88);color:#fff;font:600 21px/1.4 Pretendard,-apple-system,Segoe UI,sans-serif;padding:12px 22px;border-radius:14px;z-index:2147483646;text-align:center;letter-spacing:-.01em;pointer-events:none}
  #demo-cap:empty{display:none} #demo-cur{position:fixed;left:640px;top:400px;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:rgba(49,130,246,.35);border:2px solid #3182f6;z-index:2147483647;pointer-events:none;transition:left .55s ease,top .55s ease,transform .15s}`;
  document.documentElement.appendChild(st);
  const c = document.createElement('div'); c.id = 'demo-cap'; document.documentElement.appendChild(c);
  const k = document.createElement('div'); k.id = 'demo-cur'; document.documentElement.appendChild(k);
})()"""

srt, t0 = [], None
PUMP = [None]


def nap(sec=0.05):
    if PUMP[0]: PUMP[0].wait_for_timeout(int(sec * 1000))
    else: time.sleep(sec)
items = json.load(open(os.path.join(SITE, "data", "items.json")))
QTEXT = {q["text"]: qid for qid, q in items["questions"].items()}


def now():
    return time.time() - t0


def cap(pg, text):
    pg.evaluate(OVERLAY)
    pg.evaluate("t => { document.getElementById('demo-cap').textContent = t }", text)


def chunks(text, n=2):
    """split narration into caption chunks of about n sentences/clauses"""
    parts = re.split(r"(?<=[.!?:])\s+", text)
    out, cur = [], ""
    for p in parts:
        if len(cur) + len(p) > 120 and cur:
            out.append(cur); cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        out.append(cur)
    return out


def scene(pg, sid, actions):
    s = next(x for x in scenes if x["id"] == sid)
    start = now()
    s["start"] = start
    parts = chunks(s["say"])
    total = sum(len(p) for p in parts)
    # schedule captions proportional to text length
    marks, acc = [], 0
    for p in parts:
        marks.append((start + s["dur"] * acc / total, p)); acc += len(p)
    state = {"i": 0}

    def tick():
        while state["i"] < len(marks) and now() >= marks[state["i"]][0]:
            cap(pg, marks[state["i"]][1]); state["i"] += 1

    tick()
    actions(tick)
    while now() < start + s["dur"] + 0.5:
        tick(); nap()
    for k, (t, p) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else start + s["dur"] + 0.3
        srt.append((t, end, p))


def move(pg, sel, tick=None):
    box = pg.locator(sel).first.bounding_box()
    if box:
        pg.evaluate("([x,y]) => { const c = document.getElementById('demo-cur'); if (c) { c.style.left = x + 'px'; c.style.top = y + 'px'; } }", [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2])
    t = time.time()
    while time.time() - t < 0.65:
        if tick: tick()
        nap(0.05)


def click(pg, sel, tick=None, pause=0.5):
    pg.evaluate(OVERLAY)
    move(pg, sel, tick)
    pg.locator(sel).first.click()
    wait(pause, tick)


def wait(sec, tick=None):
    t = time.time()
    while time.time() - t < sec:
        if tick: tick()
        nap(0.05)


def wait_for(pg, js, tick, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        if pg.evaluate(js): return True
        tick(); nap(0.1)
    raise RuntimeError("timeout: " + js)


def answered(pg, tick):
    wait_for(pg, "() => !!document.querySelector('#answer .binhero, #answer .qcard')", tick)
    return pg.evaluate("() => document.querySelector('#answer .binhero') ? 'answer' : 'question'")


def answer_truthfully(pg, truth, tick, pause=1.6):
    st = answered(pg, tick)
    while st == "question":
        wait(pause, tick)
        q = QTEXT.get(pg.inner_text("#answer .qcard h2").strip())
        val = truth.get(q, "Not sure")
        click(pg, f"#answer .opts button:has-text('{val}')", tick)
        st = answered(pg, tick)
    return st


def sample(pg, label, tick):
    click(pg, f"#samples button[title='{label}']", tick, pause=0.2)


TITLE = """<html><body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;background:#fff;font-family:Pretendard,-apple-system,Segoe UI,sans-serif">
<div style="max-width:980px;padding:40px"><div style="display:flex;align-items:center;gap:14px;margin-bottom:36px"><img src="%sicon.svg" width="56" height="56"><span style="font-size:40px;font-weight:800;letter-spacing:-.02em;color:#191f28">Rightbin</span></div>
<div style="font-size:%dpx;font-weight:800;line-height:1.15;letter-spacing:-.03em;color:#191f28">%s</div><div style="font-size:22px;color:#6b7684;margin-top:22px">%s</div></div></body></html>"""

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME, args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-video-capture={cam}"])
    ctx = b.new_context(viewport={"width": W, "height": H}, permissions=["camera"])
    # warm the model cache before the clock starts (separate page with its own, discarded, video)
    warm = ctx.new_page(); warm.goto(BASE + "?city=sf#scan"); warm.wait_for_function("() => document.querySelector('#model-status .chip')", timeout=300000)
    warm.close()
    pg = ctx.new_page()
    PUMP[0] = pg
    # screen capture with real (wall-clock) frame timestamps, so narration and picture stay in sync even under load
    fdir = os.path.join(OUT, "frames"); os.makedirs(fdir, exist_ok=True)
    for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
    frames = []
    cdp = ctx.new_cdp_session(pg)

    def on_frame(ev):
        fn = os.path.join(fdir, f"{len(frames):05d}.jpg")
        with open(fn, "wb") as fh: fh.write(base64.b64decode(ev["data"]))
        frames.append((ev["metadata"]["timestamp"], fn))
        try: cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception: pass
    cdp.on("Page.screencastFrame", on_frame)
    cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
    t0 = time.time()
    pg.set_default_timeout(120000)
    pg.on("dialog", lambda d: d.accept())
    icon = BASE + "img/"

    def title_actions(tick):
        pg.set_content(TITLE % (icon, 64, "17% of what goes in a US recycling cart<br>does not belong there.", "Inbound contamination, US curbside average (The Recycling Partnership, 2020). And every city has different rules."))
    scene(pg, "title", title_actions)

    pg.goto(BASE + "?city=sf#scan"); pg.wait_for_function("() => document.querySelector('#model-status .chip')", timeout=300000)

    def camera(tick):
        click(pg, "#btn-camera", tick, pause=1.5)
        pg.wait_for_function("() => document.querySelector('#video').videoWidth > 0", timeout=60000)
        click(pg, "#btn-shoot", tick)
        answer_truthfully(pg, {"material": "Plastic", "clear_drink": "Yes", "power": "No", "film": "No"}, tick)
    scene(pg, "camera", camera)

    def seoul(tick):
        click(pg, "#btn-other-city", tick, pause=0.3)
        answer_truthfully(pg, {"material": "Plastic", "clear_drink": "Yes", "power": "No", "film": "No"}, tick, pause=2.2)
    scene(pg, "seoul", seoul)

    def eggs(tick):
        pg.select_option("#city", "sf"); wait(0.4, tick)
        sample(pg, "Eggshells", tick)
        answer_truthfully(pg, {"material": "Food or plant", "hard_scrap": "Yes", "power": "No"}, tick)
        wait(2.5, tick)
        click(pg, "#btn-other-city", tick, pause=0.3)
        answer_truthfully(pg, {"material": "Food or plant", "hard_scrap": "Yes", "power": "No"}, tick)
        wait(1.5, tick)
        move(pg, "#answer .src a", tick)
    scene(pg, "eggs", eggs)

    def pizza(tick):
        pg.select_option("#city", "sf"); wait(0.3, tick)
        sample(pg, "Pizza box", tick)
        answer_truthfully(pg, {"material": "Paper or cardboard", "food": "Yes", "power": "No", "paper": "Yes", "carton": "No", "film": "No", "foam": "No"}, tick, pause=2.0)
    scene(pg, "pizza", pizza)

    def battery(tick):
        sample(pg, "Battery", tick)
        answer_truthfully(pg, {"power": "Yes", "material": "Metal", "metal": "Yes"}, tick, pause=2.4)
    scene(pg, "battery", battery)

    def audit(tick):
        click(pg, ".tabs a[data-tab='audit']", tick, pause=0.6)
        click(pg, "#a-name", tick, pause=0.1); pg.type("#a-name", "Dorm B kitchen", delay=35)
        click(pg, "#a-start", tick, pause=0.6)
        for q in ["plastic bag", "snack", "pizza", "bottle", "battery", "cardboard box", "paper cup"]:
            click(pg, "#a-add", tick, pause=0.3)
            pg.type("#sheet-q", q, delay=25); wait(0.25, tick)
            click(pg, "#sheet-list button >> nth=0", tick, pause=0.5)
    scene(pg, "audit", audit)

    def sign(tick):
        click(pg, "#a-finish", tick, pause=0.8)
        click(pg, "[data-sign] >> nth=-1", tick, pause=0.5)
    scene(pg, "sign", sign)

    def rules(tick):
        pg.evaluate("() => { const v = document.getElementById('signview'); if (v) v.hidden = true; }")
        pg.select_option("#city", "seoul"); wait(0.3, tick)
        click(pg, ".tabs a[data-tab='rules']", tick, pause=1.0)
        pg.mouse.wheel(0, 380); wait(1.2, tick)
        click(pg, "#rules-q", tick, pause=0.1); pg.type("#rules-q", "pizza", delay=60); wait(1.5, tick)
    scene(pg, "rules", rules)

    def numbers(tick):
        click(pg, ".tabs a[data-tab='about']", tick, pause=1.0)
        pg.mouse.wheel(0, 260); wait(2.0, tick)
    scene(pg, "numbers", numbers)

    def close(tick):
        pg.set_content(TITLE % (icon, 56, "Which bin, under your city's rules,<br>before it contaminates the load.", "rightbin.pages.dev · works offline · no account · photos stay on your phone · github.com/pineapplesour/rightbin"))
    scene(pg, "close", close)
    wait(1.0)
    t_end = time.time()
    cdp.send("Page.stopScreencast")
    ctx.close(); b.close()
    # concat list: each frame lasts until the next one (wall clock), starting at t0
    keep = [f for f in frames if f[0] >= t0]
    before = [f for f in frames if f[0] < t0]
    if before: keep = [(t0, before[-1][1])] + keep
    with open(os.path.join(OUT, "frames.txt"), "w") as fh:
        for k, (ts_, fn) in enumerate(keep):
            nxt = keep[k + 1][0] if k + 1 < len(keep) else t_end
            fh.write(f"file '{fn}'\nduration {max(nxt - ts_, 0.001):.4f}\n")
        fh.write(f"file '{keep[-1][1]}'\n")
    vid = os.path.join(OUT, "screen.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(OUT, "frames.txt"), "-vf", f"scale={W}:{H},fps=30",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", vid], check=True)
    print("frames", len(keep), "screen", round(t_end - t0, 1), "s")

# 3. mux narration under the recording
def ts(t):
    t = max(t, 0); h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

with open(os.path.join(OUT, "demo.srt"), "w") as f:
    for i, (a, bb, txt) in enumerate(srt, 1):
        f.write(f"{i}\n{ts(a)} --> {ts(bb)}\n{txt}\n\n")
inputs, fl = ["-i", vid], []
for k, s in enumerate(scenes):
    inputs += ["-i", os.path.join(OUT, f"tts_{s['id']}.mp3")]
    fl.append(f"[{k + 1}:a]adelay={int(s['start'] * 1000)}:all=1[a{k}]")
mix = "".join(f"[a{k}]" for k in range(len(scenes))) + f"amix=inputs={len(scenes)}:normalize=0,loudnorm=I=-16:TP=-1.5[a]"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(fl) + ";" + mix, "-map", "0:v", "-map", "[a]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "160k",
                os.path.join(OUT, "demo.mp4")], check=True)
json.dump([{k: s[k] for k in ("id", "say", "start", "dur")} for s in scenes], open(os.path.join(OUT, "timeline.json"), "w"), indent=1)
print("done", os.path.join(OUT, "demo.mp4"), round(now(), 1), "s")
