"""Encode every item's prompts with the CLIP text encoder (offline, once) -> per-item zero-shot classifier.

usage: python ml/build_text.py MODEL_DIR OUT.npz
The browser never runs the text encoder: it only needs these 512-d vectors.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_items

MODEL, OUT = sys.argv[1:3]
TEMPLATES = ["a photo of {}.", "a close-up photo of {}.", "{} in the trash.", "a photo of {} on the ground.", "{}."]

import onnxruntime as ort
import tokenizers
tok = tokenizers.Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
sess = ort.InferenceSession(os.path.join(MODEL, "onnx", "text_model_quantized.onnx"))


def enc(text):
    ids = np.array([tok.encode(text).ids], dtype=np.int64)
    v = sess.run(None, {"input_ids": ids})[0][0]
    return v / np.linalg.norm(v)


items = load_items()["items"]
W = []
for it in items:
    vs = [enc(t.format(p)) for p in it["prompts"] for t in TEMPLATES]
    m = np.mean(vs, axis=0)
    W.append(m / np.linalg.norm(m))
    print(it["id"], len(vs), flush=True)
W = np.stack(W).astype(np.float32)
np.savez(OUT, W=W, ids=np.array([it["id"] for it in items]))
print(W.shape)
