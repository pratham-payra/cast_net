"""Numpy-only check of HA and Ridge baselines (no torch import)."""
import os
import pickle
import time

import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
N_LINK = 48
T_IN, H_OUT, STRIDE, WARMUP, FLOW_SCALE = 30, 30, 5, 20, 0.1


def build_windows(pack, split):
    eps = pack["ep_per_regime"]
    rng = pack["split"][split]
    idx = [k * eps + i for k in range(3) for i in rng]
    Xs, Ys, OCC, M0 = [], [], [], []
    lo, hi = WARMUP + T_IN - 1, 480 - H_OUT - 1
    for ei in idx:
        ep = pack["episodes"][ei]
        for m0 in range(lo, hi + 1, STRIDE):
            X = np.stack([ep["RHO"][m0 - T_IN + 1:m0 + 1],
                          ep["IOTA"][m0 - T_IN + 1:m0 + 1] * FLOW_SCALE,
                          ep["Y"][m0 - T_IN + 1:m0 + 1] * FLOW_SCALE], -1)
            Xs.append(X.astype(np.float32))
            Ys.append(ep["Y"][m0 + 1:m0 + 1 + H_OUT, :N_LINK]
                      .astype(np.float32))
            OCC.append(ep["RHO"][m0, :N_LINK].mean())
            M0.append(m0)
    return dict(X=np.stack(Xs), Y=np.stack(Ys), OCC=np.array(OCC),
                M0=np.array(M0))


def metrics(pred, Y):
    err = pred - Y
    m = Y > 1.0
    return dict(MAE=float(np.abs(err).mean()),
                RMSE=float(np.sqrt((err ** 2).mean())),
                MAPE=float((np.abs(err[m]) / Y[m]).mean() * 100),
                MAE5=float(np.abs(err[:, :5]).mean()),
                MAE15=float(np.abs(err[:, :15]).mean()),
                MAE30=float(np.abs(err[:, :30]).mean()))


with open(os.path.join(DATA, "episodes.pkl"), "rb") as f:
    pack = pickle.load(f)

t0 = time.time()
tr = build_windows(pack, "train")
va = build_windows(pack, "val")
w = build_windows(pack, "test")
print("windows:", tr["X"].shape[0], va["X"].shape[0], w["X"].shape[0],
      f"{time.time()-t0:.0f}s")

# ---- HA
eps_tr = [k * pack["ep_per_regime"] + i for k in range(3)
          for i in pack["split"]["train"]]
table = np.zeros((480, N_LINK))
for ei in eps_tr:
    table += pack["episodes"][ei]["Y"][:, :N_LINK]
table /= len(eps_tr)
pred_ha = np.stack([table[m0 + 1:m0 + 1 + H_OUT] for m0 in w["M0"]])
print("HA:", metrics(pred_ha, w["Y"]))

# ---- Ridge
A = pack["adj"][:N_LINK, :N_LINK]
F15 = 15


def feats(wd):
    y = wd["X"][:, -F15:, :N_LINK, 2] / FLOW_SCALE
    r = wd["X"][:, -F15:, :N_LINK, 0]
    nb = np.einsum("ntl,lj->ntj", y, A.T) / np.maximum(A.sum(1), 1)[None, :]
    return np.concatenate([y, r, nb], 1)


Ftr, Fva, Fte = feats(tr), feats(va), feats(w)


def ridge_fit(F, Yt, lam):
    """F: (n,45,48), Yt: (n,30,48) -> W: (48,46,30) per-link ridge."""
    Fb = np.concatenate([F, np.ones((F.shape[0], 1, N_LINK))], 1)
    Fp = Fb.transpose(2, 0, 1)                        # (48,n,46)
    G = Fp.transpose(0, 2, 1) @ Fp + lam * np.eye(46)
    Bm = Fp.transpose(0, 2, 1) @ Yt.transpose(2, 0, 1)
    return np.linalg.solve(G, Bm)


def ridge_pred(F, Wl):
    Fb = np.concatenate([F, np.ones((F.shape[0], 1, N_LINK))], 1)
    return np.einsum("nfl,lfo->nol", Fb, Wl)          # (n,30,48)


best = None
for lam in (0.1, 1.0, 10.0):
    Wl = ridge_fit(Ftr, tr["Y"], lam)
    mae = np.abs(ridge_pred(Fva, Wl) - va["Y"]).mean()
    print(f"lam={lam} valMAE={mae:.4f}")
    if best is None or mae < best[0]:
        best = (mae, lam, Wl)
pred_ridge = ridge_pred(Fte, best[2])
print("Ridge (lam=%s):" % best[1], metrics(pred_ridge, w["Y"]))
