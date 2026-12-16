"""Full experiment suite for the revised manuscript.

Runs: HA, Ridge, and all torch models x seeds; ablations; plan-robustness;
perturbed-dynamics transfer; saves metrics JSON + prediction npz per run.

Usage: python run_experiments.py [phase]
  phase = main | ablation | robust | transfer | all
"""
import json
import os
import sys
import time

import numpy as np
import torch

import train_lib as tl
from train_lib import RES

MAIN_MODELS = ["GRU", "GRU-C", "GRU-FP", "GCN-GRU", "GCN-GRU-FP",
               "STGCN", "STGCN-FP", "GWNet", "GWNet-FP", "CAST-Net"]
ABLATIONS = ["CAST-noEmb", "CAST-noGate", "CAST-noPlan", "CAST-noBound"]
SEEDS = [0, 1, 2, 3, 4]


def jsave(obj, name):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=1)


def jload(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


# ------------------------------------------------------------- HA / Ridge
def run_ha(pack):
    tr = tl.build_windows(pack, "train")
    w = tl.build_windows(pack, "test")
    eps = tl.episode_indices(pack, "train")
    # mean flow per (link, minute-of-episode) over train episodes
    table = np.zeros((480, tl.N_LINK))
    cnt = np.zeros(480)
    for ei in eps:
        ep = pack["episodes"][ei]
        table += ep["Y"][:, :tl.N_LINK]
        cnt += 1
    table /= cnt[:, None]
    preds = np.stack([table[m0 + 1:m0 + 1 + tl.H_OUT] for m0 in w["M0"]])
    return preds


def run_ridge(pack):
    """Per-link multi-output ridge on [y(15), rho(15), nbr-mean y(15)]."""
    A = pack["adj"][:tl.N_LINK, :tl.N_LINK]
    tr = tl.build_windows(pack, "train")
    va = tl.build_windows(pack, "val")
    w = tl.build_windows(pack, "test")
    F15 = 15

    def feats(wd):
        n = wd["X"].shape[0]
        y = wd["X"][:, -F15:, :tl.N_LINK, 2] / tl.FLOW_SCALE     # (n,15,48)
        r = wd["X"][:, -F15:, :tl.N_LINK, 0]                   # (n,15,48)
        nb = y @ A.T / np.maximum(A.sum(1), 1)[None, :]        # neighbor mean
        return np.concatenate([y, r, nb], 1)                   # (n,45,48)

    def ridge_fit(F, Yt, lam):
        """F: (n,45,48), Yt: (n,30,48) -> W: (48,46,30)."""
        Fb = np.concatenate([F, np.ones((F.shape[0], 1, tl.N_LINK))], 1)
        Fp = Fb.transpose(2, 0, 1)                        # (48,n,46)
        G = Fp.transpose(0, 2, 1) @ Fp + lam * np.eye(46)
        B = Fp.transpose(0, 2, 1) @ Yt.transpose(2, 0, 1)
        return np.linalg.solve(G, B)

    def ridge_pred(F, Wl):
        Fb = np.concatenate([F, np.ones((F.shape[0], 1, tl.N_LINK))], 1)
        return np.einsum("nfl,lfo->nol", Fb, Wl)          # (n,30,48)

    Ftr, Fva, Fte = feats(tr), feats(va), feats(w)
    best = None
    for lam in (0.1, 1.0, 10.0):
        Wl = ridge_fit(Ftr, tr["Y"], lam)
        mae = np.abs(ridge_pred(Fva, Wl) - va["Y"]).mean()
        if best is None or mae < best[0]:
            best = (mae, lam, Wl)
    preds = ridge_pred(Fte, best[2])
    print(f"ridge: best lam={best[1]} valMAE={best[0]:.4f}", flush=True)
    return preds


# ------------------------------------------------------------- main phase
def phase_main(pack, device):
    out = jload("main.json") or {}
    for name in ["HA", "Ridge"]:
        if name in out:
            continue
        t0 = time.time()
        preds = run_ha(pack) if name == "HA" else run_ridge(pack)
        w = tl.build_windows(pack, "test")
        cm = tl.congested_mask(w)
        np.savez(os.path.join(RES, f"pred_{name}.npz"), preds=preds)
        out[name] = dict(all=tl.metrics(preds, w),
                         cong=tl.metrics(preds, w, cm), seeds=[0],
                         train_sec=time.time() - t0, params=0)
        jsave(out, "main.json")
        print(name, out[name]["all"], flush=True)

    for name in MAIN_MODELS:
        for seed in SEEDS:
            key = f"{name}|{seed}"
            if key in out:
                continue
            t0 = time.time()
            model, info = tl.train_model(name, seed, pack, device)
            preds, w = tl.predict(model, name, pack, "test", device)
            cm = tl.congested_mask(w)
            np.savez(os.path.join(RES, f"pred_{name}_s{seed}.npz"),
                     preds=preds)
            torch.save(model.state_dict(),
                       os.path.join(RES, f"model_{name}_s{seed}.pt"))
            out[key] = dict(all=tl.metrics(preds, w),
                            cong=tl.metrics(preds, w, cm), **info)
            jsave(out, "main.json")
            print(key, out[key]["all"], flush=True)


def phase_ablation(pack, device):
    out = jload("ablation.json") or {}
    for name in ABLATIONS:
        for seed in SEEDS[:3]:
            key = f"{name}|{seed}"
            if key in out:
                continue
            model, info = tl.train_model(name, seed, pack, device,
                                         tag="-abl")
            preds, w = tl.predict(model, name, pack, "test", device)
            out[key] = dict(all=tl.metrics(preds, w), **info)
            jsave(out, "ablation.json")
            print(key, out[key]["all"], flush=True)


def phase_robust(pack, device):
    """Perturbed plan + shortened lookahead on trained CAST-Net (seed 0-2)."""
    out = jload("robust.json") or {}
    from models import build_model
    w = tl.build_windows(pack, "test")
    for seed in SEEDS[:3]:
        mfile = os.path.join(RES, f"model_CAST-Net_s{seed}.pt")
        if not os.path.exists(mfile):
            print("missing", mfile, flush=True)
            continue
        model = build_model("CAST-Net", device=device)
        model.load_state_dict(torch.load(mfile, map_location=device))
        for tag, kw in [("clean", {}),
                        ("pert05", dict(perturb=0.05)),
                        ("pert15", dict(perturb=0.15)),
                        ("pert30", dict(perturb=0.30)),
                        ("look5", dict(lookahead=5)),
                        ("look10", dict(lookahead=10)),
                        ("look15", dict(lookahead=15))]:
            key = f"{tag}|{seed}"
            if key in out:
                continue
            preds, _ = tl.predict(model, "CAST-Net", pack, "test", device,
                                  **kw)
            out[key] = tl.metrics(preds, w)
            jsave(out, "robust.json")
            print("robust", key, out[key], flush=True)


def phase_transfer(pack, device):
    """Evaluate trained models on perturbed-dynamics episodes (independent
    mechanism check): jittered physics + detector noise, no retraining."""
    from simulator import gen_episode, phase_features, green_frac_minute
    from models import build_model
    out = jload("transfer.json") or {}
    if "_episodes" not in out:
        eps2, metas2 = [], []
        for i in range(6):
            d, m = gen_episode(9000 + i, "burst", jitter=0.15)
            U = np.stack([phase_features(m, mm) for mm in range(480)])
            d["U"] = U
            G = np.zeros((480, tl.N_NODE))
            for node in range(tl.N_NODE):
                G[:, node] = [green_frac_minute(m, node, mm)
                              for mm in range(480)]
            d["GFUT"] = G
            eps2.append(d)
        pack2 = dict(pack, episodes=eps2, metas=metas2,
                     split={"test": range(0, 6)}, ep_per_regime=6)
        # build windows without cache
        idx = range(6)
        Xs, Us, UFs, GFs, Ys, OCC, M0 = [], [], [], [], [], [], []
        lo, hi = tl.WARMUP + tl.T_IN - 1, 480 - tl.H_OUT - 1
        for ei in idx:
            ep = eps2[ei]
            for m0 in range(lo, hi + 1, tl.STRIDE):
                Xs.append(np.stack([ep["RHO"][m0 - tl.T_IN + 1:m0 + 1],
                                    ep["IOTA"][m0 - tl.T_IN + 1:m0 + 1]
                                    * tl.FLOW_SCALE,
                                    ep["Y"][m0 - tl.T_IN + 1:m0 + 1]
                                    * tl.FLOW_SCALE], -1).astype(np.float32))
                Us.append(ep["U"][m0 - tl.T_IN + 1:m0 + 1].astype(np.float32))
                UFs.append(ep["U"][m0 + 1:m0 + 1 + tl.H_OUT].astype(np.float32))
                GFs.append(ep["GFUT"][m0 + 1:m0 + 1 + tl.H_OUT]
                           .astype(np.float32))
                Ys.append(ep["Y"][m0 + 1:m0 + 1 + tl.H_OUT, :tl.N_LINK]
                          .astype(np.float32))
                OCC.append(ep["RHO"][m0, :tl.N_LINK].mean())
                M0.append(m0)
        np.savez(os.path.join(RES, "transfer_windows.npz"),
                 X=np.stack(Xs), U=np.stack(Us), UF=np.stack(UFs),
                 GF=np.stack(GFs), Y=np.stack(Ys), OCC=np.array(OCC),
                 M0=np.array(M0))
        out["_episodes"] = "generated"
        jsave(out, "transfer.json")
    z = np.load(os.path.join(RES, "transfer_windows.npz"))
    w = {k: z[k] for k in z.files}
    A = torch.from_numpy(pack["adj"].astype(np.float32)).to(device)
    ei = tuple(t.to(device) for t in tl.edge_index(pack["adj"]))

    for name in ["GRU", "GRU-C", "GCN-GRU", "STGCN", "GWNet", "GRU-FP",
                 "CAST-Net"]:
        for seed in SEEDS[:3]:
            key = f"{name}|{seed}"
            if key in out:
                continue
            mfile = os.path.join(RES, f"model_{name}_s{seed}.pt")
            if not os.path.exists(mfile):
                continue
            model = build_model(name, device=device)
            model.load_state_dict(torch.load(mfile, map_location=device))
            model.eval()
            n = w["X"].shape[0]
            preds = np.zeros((n, tl.H_OUT, tl.N_LINK), dtype=np.float32)
            with torch.no_grad():
                for bidx in tl.batch_iter(n, 256):
                    X, U, UF, GF, Y = tl.prepare(
                        name, {k: w[k][bidx] for k in ("X", "U", "UF", "GF",
                                                       "Y")}, device)
                    preds[bidx] = tl.forward(model, name, X, U, UF, GF,
                                             A, ei).cpu().numpy()
            out[key] = tl.metrics(preds, w)
            jsave(out, "transfer.json")
            print("transfer", key, out[key], flush=True)


def aggregate_episode(ep, agg=5):
    """Aggregate minute-level arrays into agg-minute blocks."""
    nb = 480 // agg
    out = {}
    for k in ("Y", "IOTA"):
        out[k] = ep[k][:nb * agg].reshape(nb, agg, -1).sum(1) / agg
    for k in ("RHO", "GAM", "GFUT"):
        out[k] = ep[k][:nb * agg].reshape(nb, agg, -1).mean(1)
    out["U"] = ep["U"][::agg]                    # phase at block start
    return out


def build_windows_eps(eps, idx, T, H, stride, warmup):
    Xs, Us, UFs, GFs, Ys, OCC, M0 = [], [], [], [], [], [], []
    lo, hi = warmup + T - 1, eps[0]["Y"].shape[0] - H - 1
    for ei in idx:
        ep = eps[ei]
        for m0 in range(lo, hi + 1, stride):
            Xs.append(np.stack([ep["RHO"][m0 - T + 1:m0 + 1],
                                ep["IOTA"][m0 - T + 1:m0 + 1]
                                * tl.FLOW_SCALE,
                                ep["Y"][m0 - T + 1:m0 + 1]
                                * tl.FLOW_SCALE], -1).astype(np.float32))
            Us.append(ep["U"][m0 - T + 1:m0 + 1].astype(np.float32))
            UFs.append(ep["U"][m0 + 1:m0 + 1 + H].astype(np.float32))
            GFs.append(ep["GFUT"][m0 + 1:m0 + 1 + H].astype(np.float32))
            Ys.append(ep["Y"][m0 + 1:m0 + 1 + H, :tl.N_LINK]
                      .astype(np.float32))
            OCC.append(ep["RHO"][m0, :tl.N_LINK].mean())
            M0.append(m0)
    return dict(X=np.stack(Xs), U=np.stack(Us), UF=np.stack(UFs),
                GF=np.stack(GFs), Y=np.stack(Ys), OCC=np.array(OCC),
                M0=np.array(M0))


def phase_agg5(pack, device):
    """Sensitivity to the 1-min aggregation interval: rerun at 5-min
    aggregation (T=H=6 blocks = same 30-min context/horizon)."""
    from models import build_model
    out = jload("agg5.json") or {}
    AGG, T5, H5 = 5, 6, 6
    eps5 = [aggregate_episode(ep, AGG) for ep in pack["episodes"]]
    warm = tl.WARMUP // AGG
    splits = {s: [k * pack["ep_per_regime"] + i for k in range(3)
                  for i in rng]
              for s, rng in pack["split"].items()}
    wtr = build_windows_eps(eps5, splits["train"], T5, H5, 1, warm)
    wva = build_windows_eps(eps5, splits["val"], T5, H5, 1, warm)
    wte = build_windows_eps(eps5, splits["test"], T5, H5, 1, warm)
    A = torch.from_numpy(pack["adj"].astype(np.float32)).to(device)
    ei = tuple(t.to(device) for t in tl.edge_index(pack["adj"]))
    import torch.nn as nn

    for name in ["GRU-C", "CAST-Net"]:
        for seed in SEEDS[:3]:
            key = f"{name}|{seed}"
            if key in out:
                continue
            torch.manual_seed(seed)
            model = build_model(name, T5, H5, device)
            opt = torch.optim.Adam(model.parameters(), 1e-3)
            lossf = nn.HuberLoss()
            rng = np.random.default_rng(seed)
            best, best_state, wait = np.inf, None, 0
            for ep_ in range(30):
                model.train()
                for bidx in tl.batch_iter(wtr["X"].shape[0], 64, rng):
                    X, U, UF, GF, Y = tl.prepare(
                        name, {k: wtr[k][bidx] for k in
                               ("X", "U", "UF", "GF", "Y")}, device)
                    loss = lossf(tl.forward(model, name, X, U, UF, GF, A, ei)
                                 * tl.FLOW_SCALE, Y * tl.FLOW_SCALE)
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                model.eval()
                vl = 0.0
                with torch.no_grad():
                    for bidx in tl.batch_iter(wva["X"].shape[0], 256):
                        X, U, UF, GF, Y = tl.prepare(
                            name, {k: wva[k][bidx] for k in
                                   ("X", "U", "UF", "GF", "Y")}, device)
                        vl += (tl.forward(model, name, X, U, UF, GF, A, ei)
                               - Y).abs().sum().item()
                vmae = vl / (wva["X"].shape[0] * H5 * tl.N_LINK)
                if vmae < best - 1e-4:
                    best, wait = vmae, 0
                    best_state = {k: v.detach().clone() for k, v in
                                  model.state_dict().items()}
                else:
                    wait += 1
                    if wait >= 5:
                        break
            model.load_state_dict(best_state)
            model.eval()
            preds = np.zeros((wte["X"].shape[0], H5, tl.N_LINK),
                             dtype=np.float32)
            with torch.no_grad():
                for bidx in tl.batch_iter(wte["X"].shape[0], 256):
                    X, U, UF, GF, Y = tl.prepare(
                        name, {k: wte[k][bidx] for k in
                               ("X", "U", "UF", "GF", "Y")}, device)
                    preds[bidx] = tl.forward(model, name, X, U, UF, GF,
                                             A, ei).cpu().numpy()
            out[key] = tl.metrics(preds, wte)
            jsave(out, "agg5.json")
            print("agg5", key, out[key], flush=True)


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    pack = tl.load_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    torch.backends.cudnn.benchmark = True
    if phase in ("main", "all"):
        phase_main(pack, device)
    if phase in ("ablation", "all"):
        phase_ablation(pack, device)
    if phase in ("robust", "all"):
        phase_robust(pack, device)
    if phase in ("transfer", "all"):
        phase_transfer(pack, device)
    if phase in ("agg5", "all"):
        phase_agg5(pack, device)
    print("DONE", phase, flush=True)
