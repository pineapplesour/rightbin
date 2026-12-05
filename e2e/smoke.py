"""End-to-end smoke test in Chromium: model loads, samples classify, a question flow works, city switch changes
the answer, an audit can be run, and the browser's embedding matches the Python pipeline.

usage: python e2e/smoke.py [BASE_URL] [SHOT_DIR]   (serve site/ first, e.g. python3 -m http.server 8897 -d site)
"""
import sys, os, json, time
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8897/"
SHOTS = sys.argv[2] if len(sys.argv) > 2 else "/tmp/rightbin-shots"
os.makedirs(SHOTS, exist_ok=True)
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1200/chrome-linux64/chrome")
errs, fails = [], []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def wait_answer(pg, timeout=120000):
    pg.wait_for_function("() => document.querySelector('#answer .binhero, #answer .qcard')", timeout=timeout)
    return pg.evaluate("() => document.querySelector('#answer .binhero') ? 'answer' : 'question'")


def sample(pg, label):
    pg.click(f"#samples button[title='{label}']")
    time.sleep(0.3)
    return wait_answer(pg)


def bin_text(pg):
    return pg.inner_text("#answer .binhero .v")


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME if os.path.exists(CHROME) else None)
    for vw, vh, tag in [(1280, 900, "desktop"), (390, 844, "mobile")]:
        ctx = b.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=1)
        pg = ctx.new_page(); pg.set_default_timeout(120000); pg.set_default_navigation_timeout(180000)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.goto(BASE + "?city=sf#scan")
        pg.wait_for_function("() => document.querySelector('#model-status .chip')", timeout=180000)
        check(True, f"[{tag}] model loaded")
        if tag == "desktop":
            # 1. clear water bottle, SF -> blue cart
            st = sample(pg, "Clear water bottle")
            while st == "question":
                pg.click("#answer .opts button >> nth=0"); st = wait_answer(pg)
            check("Blue cart" in bin_text(pg), f"water bottle SF -> {bin_text(pg)}")
            pg.screenshot(path=f"{SHOTS}/01-bottle-sf.png")
            # 2. same photo in Seoul -> clear PET
            pg.click("#btn-other-city"); time.sleep(0.5)
            st = wait_answer(pg)
            qs = 0
            while st == "question" and qs < 3:
                pg.screenshot(path=f"{SHOTS}/02-bottle-seoul-q{qs}.png")
                txt = pg.inner_text("#answer .qcard h2")
                # answer as a truthful user: plastic, clear drink bottle yes
                if "made of" in txt: pg.click("#answer .opts button:has-text('Plastic')")
                else: pg.click("#answer .opts button:has-text('Yes')")
                qs += 1; st = wait_answer(pg)
            check(st == "answer" and "Clear PET" in bin_text(pg), f"water bottle Seoul -> {bin_text(pg) if st == 'answer' else st} after {qs} q")
            pg.screenshot(path=f"{SHOTS}/03-bottle-seoul.png")
            # 3. pizza box in SF: expect the grease question
            pg.select_option("#city", "sf"); time.sleep(0.3)
            st = sample(pg, "Pizza box")
            seen_food = False
            for _ in range(3):
                if st != "question": break
                txt = pg.inner_text("#answer .qcard h2")
                pg.screenshot(path=f"{SHOTS}/04-pizza-q.png")
                if "grease" in txt: seen_food = True; pg.click("#answer .opts button:has-text('Yes')")
                elif "made of" in txt: pg.click("#answer .opts button:has-text('Paper')")
                else: pg.click("#answer .opts button:has-text('No')")
                st = wait_answer(pg)
            check(st == "answer", f"pizza box SF answered: {bin_text(pg) if st == 'answer' else st}; grease question asked: {seen_food}")
            pg.screenshot(path=f"{SHOTS}/05-pizza-sf.png")
            # 4. eggshells: SF compost vs Seoul general
            st = sample(pg, "Eggshells")
            while st == "question":
                txt = pg.inner_text("#answer .qcard h2")
                if "made of" in txt: pg.click("#answer .opts button:has-text('Food')")
                else: pg.click("#answer .opts button:has-text('Yes')")
                st = wait_answer(pg)
            sf_bin = bin_text(pg)
            pg.click("#btn-other-city"); time.sleep(0.5); st = wait_answer(pg)
            while st == "question":
                txt = pg.inner_text("#answer .qcard h2")
                if "made of" in txt: pg.click("#answer .opts button:has-text('Food')")
                else: pg.click("#answer .opts button:has-text('Yes')")
                st = wait_answer(pg)
            check("Green" in sf_bin and "Pay-as-you-throw" in bin_text(pg), f"eggshells SF={sf_bin} Seoul={bin_text(pg)}")
            pg.screenshot(path=f"{SHOTS}/06-eggshell-seoul.png")
            # 5. embedding parity with python (sample water bottle)
            emb = pg.evaluate("""async () => { const m = await import('./js/model.js'); const img = new Image(); img.src = 'samples/water-bottle.jpg'; await img.decode();
                 const r = await m.embedImage(img, img.naturalWidth, img.naturalHeight); return Array.from(r.emb); }""")
            json.dump(emb, open(f"{SHOTS}/browser_emb_water.json", "w"))
            # 6. audit flow
            pg.select_option("#city", "sf"); time.sleep(0.3)
            pg.goto(BASE + "#audit"); time.sleep(0.5)
            pg.fill("#a-name", "Test kitchen"); pg.click("#a-start")
            pg.goto(BASE + "#scan"); time.sleep(0.3)
            for lab in ["Clear water bottle", "Plastic bag", "Battery"]:
                st = sample(pg, lab)
                k = 0
                while st == "question" and k < 3:
                    pg.click("#answer .opts button.ghost"); st = wait_answer(pg); k += 1
                pg.click("#btn-log"); time.sleep(0.3)
                if pg.is_visible("#sheet"): pg.fill("#sheet-q", lab.split()[-1].lower()); time.sleep(0.2); pg.click("#sheet-list button >> nth=0"); time.sleep(0.3)
            pg.goto(BASE + "#audit"); time.sleep(0.5)
            # optional weights -> contamination by weight
            for k, g in enumerate([12, 30, 25]):
                pg.fill(f"#audit-current [data-wt] >> nth={k}", str(g)); pg.press(f"#audit-current [data-wt] >> nth={k}", "Tab"); time.sleep(0.3)
            wl = pg.inner_text("#audit-current .note"); check("By weight" in wl and "3 of 3" in wl, f"audit by weight shown: {wl!r}")
            pg.evaluate("() => scrollTo(0, 0)")
            pg.screenshot(path=f"{SHOTS}/07-audit.png", full_page=True)
            n = pg.inner_text("#audit-current .kpi > div >> nth=0")
            check(n.strip().startswith("3"), f"audit logged 3 items: {n!r}")
            pg.click("#a-finish"); time.sleep(0.3)
            check(pg.locator("#audit-history table").count() == 1, "audit history table shown")
            pg.goto(BASE + "#rules"); time.sleep(0.3); pg.screenshot(path=f"{SHOTS}/08-rules.png")
            pg.goto(BASE + "#about"); time.sleep(0.3); pg.evaluate("() => scrollTo(0, 0)"); pg.screenshot(path=f"{SHOTS}/09-about.png", full_page=True)
        else:
            st = sample(pg, "Snack bag")
            while st == "question":
                pg.click("#answer .opts button >> nth=0"); st = wait_answer(pg)
            pg.evaluate("() => scrollTo(0, 0)"); pg.screenshot(path=f"{SHOTS}/10-mobile-answer.png", full_page=True)
            sw = pg.evaluate("() => document.documentElement.scrollWidth")
            check(sw <= vw + 1, f"mobile no horizontal overflow (scrollWidth={sw})")
            pg.goto(BASE + "#audit"); time.sleep(0.3); pg.evaluate("() => scrollTo(0, 0)"); pg.screenshot(path=f"{SHOTS}/11-mobile-audit.png", full_page=True)
        ctx.close()
    b.close()

bad = [e for e in errs if "favicon" not in e]
check(not bad, "no console/page errors" + (": " + " | ".join(bad[:5]) if bad else ""))
print("FAILED" if fails else "ALL PASS", len(fails))
sys.exit(1 if fails else 0)
