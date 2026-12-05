"""Shared helpers: CLIP ViT-B/32 (int8 ONNX, the exact file the browser runs) + preprocessing.

The browser (site/js/model.js) does the same steps: square crop around the centre,
resize to 224x224, scale to [0,1], normalise with the CLIP mean/std, NCHW float32.
"""
import json, os
import numpy as np
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "..", "site")


def load_items():
    return json.load(open(os.path.join(SITE, "data", "items.json")))


def load_pack(pid):
    return json.load(open(os.path.join(SITE, "packs", pid + ".json")))


def square_crop(img, box=None, pad=0.15):
    """box = (x, y, w, h) in pixels. Returns the square region around the box (padded), clipped to the image."""
    W, H = img.size
    if box is None:
        s = min(W, H)
        return img.crop(((W - s) // 2, (H - s) // 2, (W - s) // 2 + s, (H - s) // 2 + s))
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * (1 + 2 * pad)
    s = min(s, W, H)
    x0 = min(max(cx - s / 2, 0), W - s)
    y0 = min(max(cy - s / 2, 0), H - s)
    return img.crop((int(x0), int(y0), int(x0 + s), int(y0 + s)))


MAX_SIDE = 1344  # larger squares are first reduced to 896 px (the browser does the same with a canvas)


def area_matrix(n_in, n_out=224):
    """Exact area-average resampling weights (each output pixel averages the input span it covers)."""
    r = n_in / n_out
    M = np.zeros((n_out, n_in), np.float64)
    for i in range(n_out):
        a, b = i * r, (i + 1) * r
        j0, j1 = int(np.floor(a)), int(np.ceil(b))
        for j in range(j0, min(j1, n_in)):
            M[i, j] = min(b, j + 1) - max(a, j)
    return M / r


def to_tensor(img):
    """Same steps as site/js/model.js: centre square, area-average to 224x224, CLIP normalisation."""
    img = square_crop(img.convert("RGB"))
    if img.size[0] > MAX_SIDE:
        img = img.resize((896, 896), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float64)
    M = area_matrix(a.shape[0])
    a = np.einsum("ij,jkc->ikc", M, a)
    a = np.einsum("ij,kjc->kic", M, a)
    a = (a / 255.0).astype(np.float32)
    a = (a - MEAN) / STD
    return a.transpose(2, 0, 1)


def vision_session(model_dir, threads=4):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    f = os.path.join(model_dir, "onnx", "vision_model_quantized.onnx")
    if os.path.exists(f):
        return ort.InferenceSession(f, o)
    # otherwise use the split copy the website serves (site/model/vision.part*)
    parts = sorted(p for p in os.listdir(os.path.join(SITE, "model")) if p.startswith("vision.part"))
    data = b"".join(open(os.path.join(SITE, "model", p), "rb").read() for p in parts)
    return ort.InferenceSession(data, o)


def embed(sess, tensors):
    out = sess.run(None, {"pixel_values": np.stack(tensors).astype(np.float32)})[0]
    return out / np.linalg.norm(out, axis=1, keepdims=True)
