# Rightbin

**Which bin, under your city's rules, before it contaminates the load.**

Rightbin is a web app (installable, works offline) that looks at one item through your phone camera and tells you which bin it goes in **under the rules of the city you are in**. When a photo is not enough, it asks one or two quick questions instead of guessing. When it is still unsure, it says so and uses the city's own "when in doubt" bin, so a guess never lands in the recycling. A second mode lets a building manager **audit a bin** and track its contamination rate over time.

Everything runs on the device: a CLIP image encoder in WebAssembly, a small item head, a city rule pack (JSON) and a decision engine. No photo leaves the phone and there is no server.

- Live app: https://rightbin.pages.dev
- Demo video: https://youtu.be/Xm5sUGDLEWg
- Track: Arbiter Hacks V1, Theme track (Rethinking Waste)

## The waste problem we target

Wrong items in the recycling cart ("contamination") spoil bales and get landfilled after paying to collect and sort them. In US curbside programs, inbound contamination averages **16.9% by weight**, and only **about 35% of communities even know their own rate** ([The Recycling Partnership, 2020 State of Curbside Recycling](https://recyclingpartnership.org/wp-content/uploads/dlm_uploads/2020/02/2020-State-of-Curbside-Recycling.pdf), p.21). Most errors happen at the bin, and they happen because the rules are local: the same greasy pizza box is compost in San Francisco and general waste in Seoul, and eggshells are compost in one city and not food waste at all in the other.

Rightbin attacks the two ends of that problem:

1. **At the moment of disposal**: item-level, city-specific answers, with questions for what a camera cannot see (grease, "is it a clear drink bottle", "does it have a battery").
2. **Measurement**: a bin audit mode that turns a sample of a bin into a contamination rate, a list of the top wrong items, a before/after comparison and a printable sign that targets those items.

**How we measure whether it works.** Offline, on held-out photos of real litter, we measure the share of items (by count) Rightbin would send into a recycling or compost stream they do not belong in, and the share of recyclables it fails to send to recycling (results below). In the field, the measure is the audit mode itself: the contamination rate of the same bin before and after Rightbin and its targeted sign are introduced.

## Results (held-out, reproducible)

| City | Method | Right bin | Sent into the wrong recycling/compost stream | Recyclables missed | Questions per item |
|---|---|---|---|---|---|
| San Francisco | Zero-shot CLIP, top guess | 64.9% | 30.5% | 10.2% | 0.00 |
| San Francisco | Shipped head, top guess | 73.4% | 22.2% | 9.8% | 0.00 |
| San Francisco | **Rightbin** (head + questions + when-in-doubt) | 86.8% | 3.7% | 16.5% | 0.86 |
| Seoul | Zero-shot CLIP, top guess | 43.4% | 25.2% | 68.6% | 0.00 |
| Seoul | Shipped head, top guess | 55.7% | 27.5% | 46.2% | 0.00 |
| Seoul | **Rightbin** (head + questions + when-in-doubt) | 80.1% | 3.0% | 23.4% | 1.68 |

433 held-out crops of real litter from 254 TACO photos, split by photo. Contamination is by item count, not weight.

**What the numbers do and do not show.** Question answers come from a simulated user who answers from the item's attributes, which is optimistic. We bracket it: with 10% / 20% of answers wrong, Rightbin gets SF 83.1% / 80.4% right bin and 5.8% / 6.9% contaminating, Seoul 71.6% / 68.8% and 6.2% / 9.9%. With a user who answers "not sure" to everything, contamination stays at 2.1% (SF) / 0.5% (Seoul), because the fallback refuses to guess into recycling, but most items then fall back and recyclables are lost (SF 46%, Seoul 83% missed). So the fallback is what keeps recycling clean, and the questions are what recover the recyclables. The trade-off is visible even with truthful answers: in San Francisco, recyclables missed rise from 9.8% (top guess) to 16.5%; in Seoul they fall from 46.2% to 23.4%. Full tables, item top-1 and a material check on TrashNet and RealWaste: [eval/results.md](eval/results.md).

## How it works

```
photo -> CLIP ViT-B/32 image encoder (int8 ONNX, WebAssembly, on device)
      -> 512-d vector
      -> item head: 55 everyday items (text-anchored, fine-tuned on TACO litter crops)
      -> + on-device memory of your own corrections (nearest-neighbour cache)
      -> states = item x (unknown condition, e.g. greasy or not)
      -> city rule pack (JSON): item -> bin, preparation, citation
      -> P(bin). If max P(bin) >= 0.8: answer.
         else ask the question (of 11) with the highest expected gain in P(bin), Bayes update, repeat (max 3)
         battery/electronics with >= 5% probability: always asked first (fire risk)
         still unsure: city's "when in doubt" bin, and say so
```

- **Item, not material.** "Plastic" is not an answer: a clear water bottle, a snack bag and a foam cup are all plastic and go in three different bins in Seoul. The model predicts 55 shared items; packs map items to bins.
- **Text-anchored head.** The head starts from CLIP text prompts (5 templates x 2-5 descriptions per item) and learns a small correction on 1,120 TACO crops with an L2 pull back to the prompts. Its output is then blended with the untouched prompt head (geometric mean, weight 0.75 / 0.25), so items with few or no training photos (pizza boxes, batteries, receipts) are not drowned out. The regularisation, the blend weight and both temperatures were chosen on out-of-fold predictions from grouped 5-fold cross-validation on the training photos only.
- **Questions chosen by expected value.** Each question has a likelihood per item (yes/no or one of six materials). The engine picks the question that maximises the expected probability of the most likely bin after the answer. "Not sure" is always allowed.
- **Same code in the app and the evaluation.** `site/js/engine.js` is imported by the browser and by `eval/run_eval.mjs`. The browser and Python use the same area-average resize, so the embeddings used for training and evaluation match what the app computes (checked in `e2e/smoke.py`).

## Rule packs

| Pack | Bins | Items | Named in source | Our reading of a general rule | Depend on a question |
| --- | --- | --- | --- | --- | --- |
| San Francisco | 4 | 55 | 46 | 9 | 4 |
| Seoul | 13 | 55 | 45 | 10 | 7 |

- San Francisco: [Recology - Your three carts](https://www.recology.com/recology-san-francisco/your-three-carts/), [What Goes Where](https://www.recology.com/recology-san-francisco/what-goes-where/).
- Seoul: Korea's national separation rules, 「재활용가능자원의 분리수거 등에 관한 지침」 별표 1 (기후에너지환경부훈령 제18호, in force 2026-01-01) and the Ministry of Environment separation guideline (item dictionary and FAQ).

Every rule carries a source and page. Rules that the source does not name are marked `"conf": "inferred"` with the reason, and the app shows them as "our reading".

**Adding a city** is one JSON file: list the bins, map each of the 55 items to a bin (or to a yes/no branch), add the preparation text and the citation. The app validates and loads a pack from a file (City rules tab). No retraining.

## Run it

```sh
sh ml/fetch_model.sh                    # downloads the MIT-licensed CLIP vision model and splits it into <25 MB parts
python3 -m http.server 8897 -d site     # open http://localhost:8897
```

Deploy: `site/` is a static site (Cloudflare Pages; `_headers` enables cross-origin isolation for multi-threaded WebAssembly).

## Reproduce the numbers

```sh
# data: TACO annotations + 640px images, TrashNet (resized), RealWaste, CLIP ONNX + tokenizer (see ml/README.md)
python ml/build_text.py MODEL_DIR EMB/text.npz        # text prompts -> item vectors
python ml/embed_images.py DATA MODEL_DIR EMB          # image crops -> vectors (same preprocessing as the browser)
python ml/train_head.py EMB site/data EVALSET         # head + held-out export
node eval/run_eval.mjs EVALSET eval/results.json --site
python e2e/smoke.py http://localhost:8897/            # browser end-to-end test
```

## Privacy

No accounts, no uploads, no analytics. Photos are processed in memory. Corrections and audits are stored in the browser (localStorage) and can be exported as CSV.

## Limits

- The evaluation's question answers come from a simulated, truthful user (we also report 10% random wrong answers). We have not yet run a study with people at real bins.
- TACO crops are litter on the ground, which is harder than an item held up to a phone; the numbers are not a claim about every kitchen.
- The "when in doubt" fallback trades some recyclables lost to landfill for cleaner recycling. The threshold is one constant.
- First visit downloads the 89 MB int8 model (cached afterwards, then works offline). A smaller distilled encoder is the obvious next step for low-end phones and metered data.
- Seoul districts can add local details (collection days, district bags) on top of the national rules.

## What's next

1. A field pilot in a Yonsei University dormitory kitchen: audit the recycling and general bins for two weeks, introduce Rightbin plus the generated sign, audit again.
2. More packs written with the people who run the programs (haulers, district offices), (the pack validator already runs in CI on every push: `test/engine.test.mjs`).
3. Multi-item photos (a whole bin top) with an open-vocabulary detector, to speed up audits.

## Credits and licenses

- Code: MIT (this repository).
- Model: OpenAI CLIP ViT-B/32, MIT; ONNX export by Xenova (Hugging Face).
- Training/evaluation data (not redistributed): TACO (CC BY 4.0, Proença and Simões), TrashNet (MIT, Thung and Yang), RealWaste (CC BY-NC-SA 4.0, Single et al., used only for evaluation).
- Sample photos: TrashNet (MIT); "Box @ Speck Pizza @ Marco Polo @ Paris" by Guilhem Vellut (CC BY 2.0); "Empty egg shells" by Personal Creations (CC BY 2.0); "Fried chicken bones" by Shane Adams (CC BY 2.0), via Wikimedia Commons. See `site/samples/samples.json`.
- Runtime: onnxruntime-web (MIT).

Made by Hyeongbin Park, Yonsei University (Biomedical Engineering).
