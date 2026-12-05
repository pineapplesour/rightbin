"""Embed evaluation/training images with the browser's CLIP model.

usage: python ml/embed_images.py DATA_DIR MODEL_DIR OUT_DIR
  DATA_DIR has taco/annotations.json + taco/thumbs/<image_id>.jpg, trashnet/dataset-resized/<class>/*.jpg,
  realwaste/realwaste-main/RealWaste/<class>/*.jpg
Writes OUT_DIR/{taco,trashnet,realwaste}.npz with emb (N,512 float16) and labels/meta.
"""
import sys, os, json, glob, hashlib
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import square_crop, to_tensor, vision_session, embed, load_items

DATA, MODEL, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
sess = vision_session(MODEL)
B = 32


class Batcher:
    """Embeds tensors in batches as they arrive so we never hold thousands of 224x224 tensors in memory."""
    def __init__(self):
        self.buf, self.out = [], []

    def add(self, t):
        self.buf.append(t)
        if len(self.buf) == B:
            self.flush()

    def flush(self):
        if self.buf:
            self.out.append(embed(sess, self.buf))
            self.buf = []
            if len(self.out) % 10 == 0:
                print("  embedded", len(self.out) * B, flush=True)

    def result(self):
        self.flush()
        return np.concatenate(self.out).astype(np.float16)


def taco():
    d = json.load(open(os.path.join(DATA, "taco", "annotations.json")))
    tmap = load_items()["taco_map"]
    cats = {c["id"]: c["name"] for c in d["categories"]}
    ims = {im["id"]: im for im in d["images"]}
    rows, tens = [], Batcher()
    by_img = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for iid, anns in sorted(by_img.items()):
        p = os.path.join(DATA, "taco", "thumbs", f"{iid}.jpg")
        if not os.path.exists(p):
            continue
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        im = ims[iid]
        # thumbs keep the aspect ratio; EXIF-rotated originals can swap w/h
        sx, sy = img.size[0] / im["width"], img.size[1] / im["height"]
        if abs(sx - sy) > 0.02:
            sx, sy = img.size[0] / im["height"], img.size[1] / im["width"]
            if abs(sx - sy) > 0.02:
                continue
        split = "test" if int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 10 < 3 else "train"
        for a in anns:
            name = cats[a["category_id"]]
            if name not in tmap:
                continue
            x, y, w, h = [v * sx for v in a["bbox"]]
            if max(w, h) < 32:
                continue
            tens.add(to_tensor(square_crop(img, (x, y, w, h))))
            rows.append({"image_id": iid, "ann_id": a["id"], "taco": name, "item": tmap[name], "split": split})
    print("taco crops", len(rows), flush=True)
    emb = tens.result()
    np.savez_compressed(os.path.join(OUT, "taco.npz"), emb=emb, meta=json.dumps(rows))


def folder(name, root):
    rows, tens = [], Batcher()
    for cls in sorted(os.listdir(root)):
        for p in sorted(glob.glob(os.path.join(root, cls, "*.jpg"))):
            tens.add(to_tensor(Image.open(p)))
            rows.append({"cls": cls, "file": os.path.relpath(p, DATA)})
    print(name, len(rows), flush=True)
    emb = tens.result()
    np.savez_compressed(os.path.join(OUT, name + ".npz"), emb=emb, meta=json.dumps(rows))


which = sys.argv[4:] or ["taco", "trashnet", "realwaste"]
if "taco" in which:
    taco()
if "trashnet" in which:
    folder("trashnet", os.path.join(DATA, "trashnet", "dataset-resized"))
if "realwaste" in which:
    folder("realwaste", os.path.join(DATA, "realwaste", "realwaste-main", "RealWaste"))
