"""Train the text-anchored item head on TACO train crops and export heads + test embeddings.

usage: python ml/train_head.py EMB_DIR SITE_DATA_DIR EVAL_DATA_DIR

The head starts from the zero-shot text vectors W and learns a small correction:
    logits = scale * e . (W + D)^T + b,   loss = class-weighted cross-entropy + lam*|D|^2 + mu*|b|^2
so items with no training photos (batteries, receipts...) stay close to their text prompt.
Split is by TACO image (30% of images held out for testing, never seen in training or tuning).
"""
import sys, os, json, base64
import numpy as np

EMB, SITE_DATA, EVAL_DATA = sys.argv[1:4]
os.makedirs(EVAL_DATA, exist_ok=True)
t = np.load(os.path.join(EMB, "text.npz"))
W0, ids = t["W"].astype(np.float32), [str(i) for i in t["ids"]]
K, D = W0.shape
d = np.load(os.path.join(EMB, "taco.npz"))
E = d["emb"].astype(np.float32)
meta = json.loads(str(d["meta"]))
y = np.array([ids.index(r["item"]) for r in meta])
img = np.array([r["image_id"] for r in meta])
tr = np.array([r["split"] == "train" for r in meta])
te = ~tr
SCALE = 100.0


def train(E, y, lam, mu=1e-2, steps=400, lr=0.01):
    cnt = np.bincount(y, minlength=K).astype(np.float32)
    w = np.where(cnt > 0, 1 / np.sqrt(np.maximum(cnt, 1)), 0)
    sw = w[y]; sw = sw / sw.mean()
    Dl = np.zeros_like(W0); b = np.zeros(K, np.float32)
    mD = np.zeros_like(Dl); vD = np.zeros_like(Dl); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(K, dtype=np.float32)[y]
    for s in range(1, steps + 1):
        z = SCALE * E @ (W0 + Dl).T + b
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (p - Y) * sw[:, None] / len(y)
        gD = SCALE * g.T @ E + 2 * lam * Dl
        gb = g.sum(0) + 2 * mu * b
        for P, G, m, v in ((Dl, gD, mD, vD), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * G; v *= 0.999; v += 0.001 * G * G
            P -= lr * (m / (1 - 0.9 ** s)) / (np.sqrt(v / (1 - 0.999 ** s)) + 1e-8)
    return W0 + Dl, b


def acc(W, b, E, y):
    return float(((SCALE * E @ W.T + b).argmax(1) == y).mean())


def nll(W, b, E, y, T=1.0):
    z = (SCALE * E @ W.T + b) / T
    z -= z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean())


# choose lam by grouped 5-fold CV on the training images only
Etr, ytr, gtr = E[tr], y[tr], img[tr]
ug = np.unique(gtr); rng = np.random.default_rng(0); rng.shuffle(ug)
folds = np.array_split(ug, 5)
res, oof = {}, {}
for lam in [0.03, 0.1, 0.3, 1, 3]:
    a = []
    Z = np.zeros((len(ytr), K), np.float32)
    for f in folds:
        v = np.isin(gtr, f)
        Wl, bl = train(Etr[~v], ytr[~v], lam)
        a.append(acc(Wl, bl, Etr[v], ytr[v]))
        Z[v] = SCALE * Etr[v] @ Wl.T + bl
    res[lam] = float(np.mean(a)); oof[lam] = Z
    print("lam", lam, "cv acc", round(res[lam], 4), flush=True)
lam = max(res, key=res.get)
W, b = train(Etr, ytr, lam)
# temperature from the out-of-fold logits (never from data the head was fitted on), folded into scale/b
Ts = np.linspace(0.5, 3, 26)


def nll_z(Z, y, T):
    z = Z / T; z = z - z.max(1, keepdims=True)
    return float(-(z - np.log(np.exp(z).sum(1, keepdims=True)))[np.arange(len(y)), y].mean())


T = float(Ts[np.argmin([nll_z(oof[lam], ytr, T) for T in Ts])])
zs_T = float(Ts[np.argmin([nll(W0, np.zeros(K), Etr, ytr, T) for T in Ts])])
# Output ensemble with the zero-shot head (geometric mean of the two distributions), weight beta chosen on the
# out-of-fold logits. It keeps zero-shot evidence for items that have few or no training photos (pizza boxes, batteries).
Z0 = SCALE * Etr @ W0.T
def acc_z(Z, y): return float((Z.argmax(1) == y).mean())
betas = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
bres = {bt: (acc_z(bt * oof[lam] / T + (1 - bt) * Z0 / zs_T, ytr), nll_z(bt * oof[lam] / T + (1 - bt) * Z0 / zs_T, ytr, 1.0)) for bt in betas}
for bt, (a_, n_) in bres.items():
    print("beta", bt, "oof acc", round(a_, 4), "nll", round(n_, 4), flush=True)
beta = min(bres, key=lambda k: bres[k][1])
W_eff = (beta / T) * W + ((1 - beta) / zs_T) * W0
b_eff = (beta / T) * b
report = {
    "beta": beta, "beta_cv": {str(k): v for k, v in bres.items()},
    "test_item_top1_ensemble": float(((SCALE * E[te] @ W_eff.T + b_eff).argmax(1) == y[te]).mean()),
    "lam": lam, "cv": res, "T_trained": T, "T_zeroshot": zs_T,
    "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_train_images": int(len(np.unique(img[tr]))), "n_test_images": int(len(np.unique(img[te]))),
    "test_item_top1_zeroshot": acc(W0, np.zeros(K), E[te], y[te]), "test_item_top1_trained": acc(W, b, E[te], y[te]),
}
print(json.dumps(report, indent=1))


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def head_json(W, b, scale, name):
    return {"name": name, "ids": ids, "dim": D, "scale": scale, "W": b64(W), "b": b64(b)}


json.dump(head_json(W_eff, b_eff, SCALE, "trained+zeroshot ensemble"), open(os.path.join(SITE_DATA, "head.json"), "w"))
json.dump(head_json(W0, np.zeros(K), SCALE / zs_T, "zeroshot"), open(os.path.join(SITE_DATA, "head_zeroshot.json"), "w"))
json.dump(report, open(os.path.join(EVAL_DATA, "train_report.json"), "w"), indent=1)
json.dump({"emb": b64(E[te]), "dim": D, "meta": [m for m, k in zip(meta, te) if k]}, open(os.path.join(EVAL_DATA, "taco_test.json"), "w"))
# out-of-fold item logits of the shipped (blended) head on the training photos: used only to choose the decision
# policy (threshold, answer-error rate) without touching the test set (eval/select_policy.mjs)
Zoof = beta * oof[lam] / T + (1 - beta) * Z0 / zs_T
json.dump({"logits": b64(Zoof), "k": K, "meta": [m for m, k in zip(meta, tr) if k]}, open(os.path.join(EVAL_DATA, "taco_train_oof.json"), "w"))
for name in ["trashnet", "realwaste"]:
    p = os.path.join(EMB, name + ".npz")
    if os.path.exists(p):
        z = np.load(p)
        json.dump({"emb": b64(z["emb"].astype(np.float32)), "dim": D, "meta": json.loads(str(z["meta"]))}, open(os.path.join(EVAL_DATA, name + ".json"), "w"))
print("exported")
