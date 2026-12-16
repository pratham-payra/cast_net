"""Window building, training loop, and evaluation for SignalGrid."""
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn

from simulator import N_LINK, N_NODE, WARMUP

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RES, exist_ok=True)

T_IN, H_OUT, STRIDE = 30, 30, 5
FLOW_SCALE = 0.1


def load_data():
    with open(os.path.join(DATA, "episodes.pkl"), "rb") as f:
        return pickle.load(f)


def episode_indices(pack, split):
    eps = pack["ep_per_regime"]
    rng = pack["split"][split]
    return [k * eps + i for k in range(3) for i in rng]


def build_windows(pack, split):
    """Return tensors X,U,UF,GF,Y,occ,m0,ep for a split (cached npz)."""
    cache = os.path.join(DATA, f"windows_{split}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    idx = episode_indices(pack, split)
    Xs, Us, UFs, GFs, Ys, OCC, M0, EP = [], [], [], [], [], [], [], []
    lo, hi = WARMUP + T_IN - 1, 480 - H_OUT - 1
    for ei in idx:
        ep = pack["episodes"][ei]
        for m0 in range(lo, hi + 1, STRIDE):
            X = np.stack([ep["RHO"][m0 - T_IN + 1:m0 + 1],
                          ep["IOTA"][m0 - T_IN + 1:m0 + 1] * FLOW_SCALE,
                          ep["Y"][m0 - T_IN + 1:m0 + 1] * FLOW_SCALE], -1)
            U = ep["U"][m0 - T_IN + 1:m0 + 1]
            UF = ep["U"][m0 + 1:m0 + 1 + H_OUT]
            GF = ep["GFUT"][m0 + 1:m0 + 1 + H_OUT]
            Y = ep["Y"][m0 + 1:m0 + 1 + H_OUT, :N_LINK]
            Xs.append(X.astype(np.float32))
            Us.append(U.astype(np.float32))
            UFs.append(UF.astype(np.float32))
            GFs.append(GF.astype(np.float32))
            Ys.append(Y.astype(np.float32))
            OCC.append(ep["RHO"][m0, :N_LINK].mean())
            M0.append(m0)
            EP.append(ei)
    out = dict(X=np.stack(Xs), U=np.stack(Us), UF=np.stack(UFs),
               GF=np.stack(GFs), Y=np.stack(Ys), OCC=np.array(OCC),
               M0=np.array(M0), EP=np.array(EP))
    np.savez_compressed(cache, **out)
    return out


def edge_index(adj):
    src, dst = np.where(adj > 0)
    return torch.from_numpy(src).long(), torch.from_numpy(dst).long()


def prepare(name, w, device):
    """tensors for a window dict subset."""
    X = torch.from_numpy(w["X"]).to(device)
    U = torch.from_numpy(w["U"]).to(device)
    UF = torch.from_numpy(w["UF"]).to(device)
    GF = torch.from_numpy(w["GF"]).to(device)
    Y = torch.from_numpy(w["Y"]).to(device)
    return X, U, UF, GF, Y


def batch_iter(n, bs, rng=None):
    idx = np.arange(n)
    if rng is not None:
        rng.shuffle(idx)
    for s in range(0, n, bs):
        yield idx[s:s + bs]


def forward(model, name, X, U, UF, GF, A, ei):
    if name.startswith("CAST"):
        return model(X, U, UF, GF, A, ei)
    return model(X, U, UF, GF, A)


def train_model(name, seed, pack, device, epochs=30, bs=64, lr=1e-3,
                patience=5, tag=""):
    from models import build_model
    torch.manual_seed(seed)
    np.random.seed(seed)
    wtr = build_windows(pack, "train")
    wva = build_windows(pack, "val")
    A = torch.from_numpy(pack["adj"].astype(np.float32)).to(device)
    ei = tuple(t.to(device) for t in edge_index(pack["adj"]))
    model = build_model(name, T_IN, H_OUT, device)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.HuberLoss()
    rng = np.random.default_rng(seed)
    ntr = wtr["X"].shape[0]
    best, best_state, wait = np.inf, None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tl = 0.0
        for bidx in batch_iter(ntr, bs, rng):
            X, U, UF, GF, Y = prepare(name,
                                      {k: w[bidx] for k, w in
                                       [(k, wtr[k]) for k in
                                        ("X", "U", "UF", "GF", "Y")]},
                                      device)
            pred = forward(model, name, X, U, UF, GF, A, ei)
            loss = lossf(pred * FLOW_SCALE, Y * FLOW_SCALE)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += loss.item() * len(bidx)
        # validation
        model.eval()
        vl = 0.0
        nv = wva["X"].shape[0]
        with torch.no_grad():
            for bidx in batch_iter(nv, 256):
                X, U, UF, GF, Y = prepare(name,
                                          {k: wva[k][bidx] for k in
                                           ("X", "U", "UF", "GF", "Y")},
                                          device)
                pred = forward(model, name, X, U, UF, GF, A, ei)
                vl += (pred - Y).abs().sum().item()
        vmae = vl / (nv * H_OUT * N_LINK)
        print(f"  [{name} s{seed}{tag}] ep{ep} train {tl/ntr:.4f} "
              f"valMAE {vmae:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vmae < best - 1e-4:
            best, wait = vmae, 0
            best_state = {k: v.detach().clone() for k, v in
                          model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, dict(val_mae=best, params=nparams,
                       train_sec=time.time() - t0, epochs=ep + 1)


@torch.no_grad()
def predict(model, name, pack, split, device, bs=256, perturb=None,
            lookahead=None):
    """Predictions on a split. perturb: prob of flipping future green bits;
    lookahead: minutes of true plan kept (rest frozen at last known)."""
    w = build_windows(pack, split)
    A = torch.from_numpy(pack["adj"].astype(np.float32)).to(device)
    ei = tuple(t.to(device) for t in edge_index(pack["adj"]))
    n = w["X"].shape[0]
    preds = np.zeros((n, H_OUT, N_LINK), dtype=np.float32)
    rng = np.random.default_rng(0)
    model.eval()
    for bidx in batch_iter(n, bs):
        X, U, UF, GF, Y = prepare(name,
                                  {k: w[k][bidx] for k in
                                   ("X", "U", "UF", "GF", "Y")}, device)
        if lookahead is not None and lookahead < H_OUT:
            UF[:, lookahead:] = UF[:, lookahead - 1:lookahead]
            GF[:, lookahead:] = GF[:, lookahead - 1:lookahead]
        if perturb:
            flip = torch.from_numpy(
                (rng.random(UF[..., 0].shape) < perturb).astype(np.float32)
            ).to(device)
            UF[..., 0] = (1 - UF[..., 0]) * flip + UF[..., 0] * (1 - flip)
            GF = (1 - GF) * flip + GF * (1 - flip)
        preds[bidx] = forward(model, name, X, U, UF, GF, A, ei).cpu().numpy()
    return preds, w


def metrics(pred, w, mask=None):
    """MAE, RMSE, MAPE (flows>1), per-horizon MAE."""
    Y = w["Y"]
    if mask is not None:
        pred, Y = pred[mask], Y[mask]
    err = pred - Y
    mae = np.abs(err).mean()
    rmse = np.sqrt((err ** 2).mean())
    m = Y > 1.0
    mape = (np.abs(err[m]) / Y[m]).mean() * 100
    hmae = {h: np.abs(err[:, :h]).mean() for h in (5, 15, 30)}
    return dict(MAE=float(mae), RMSE=float(rmse), MAPE=float(mape),
                MAE5=float(hmae[5]), MAE15=float(hmae[15]),
                MAE30=float(hmae[30]))


def congested_mask(w, thr=0.55):
    return w["OCC"] > thr
