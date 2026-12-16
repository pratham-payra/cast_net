"""Generate all figures and LaTeX table rows for manuscript2 from results/."""
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "figs")
os.makedirs(FIGS, exist_ok=True)

N_LINK = 48
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

C_MODEL = {"HA": "#999999", "Ridge": "#1f77b4", "GRU": "#2ca02c",
           "GRU-C": "#17becf", "GRU-FP": "#8c564b", "GCN-GRU": "#ff7f0e",
           "GCN-GRU-FP": "#e377c2", "STGCN": "#bcbd22", "STGCN-FP": "#7f7f7f",
           "GWNet": "#9467bd", "GWNet-FP": "#d62728", "CAST-Net": "#d62728"}


def jload(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def load_pack():
    with open(os.path.join(DATA, "episodes.pkl"), "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- figures
def fig_network(pack):
    """4x4 grid, directed links, boundary entries."""
    from simulator import DIRS, GRID, JID
    metas = pack["metas"][0]
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    for (r, c, d) in metas["links"]:
        dr, dc = DIRS[d]
        col = "#1f77b4" if d in (0, 2) else "#ff7f0e"
        ax.annotate("", xy=(c + 0.45 * dc, r + 0.45 * dr),
                    xytext=(c, r),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=col,
                                    shrinkA=6, shrinkB=6))
    for (r, c, d) in metas["bufs"]:
        dr, dc = DIRS[d]
        ax.annotate("", xy=(c, r), xytext=(c - 0.5 * dc, r - 0.5 * dr),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#888888",
                                    linestyle="dashed", shrinkA=2, shrinkB=6))
    for r in range(GRID):
        for c in range(GRID):
            ax.plot(c, r, "s", ms=14, color="#333333", zorder=5)
    ax.set_xlim(-0.8, GRID - 0.2)
    ax.set_ylim(-0.8, GRID - 0.2)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_network.pdf"))
    plt.close(fig)


def fig_regimes(pack):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for reg, col in [("free", "#2ca02c"), ("peak", "#ff7f0e"),
                     ("burst", "#d62728")]:
        idx = [k * pack["ep_per_regime"] + i for k, r in
               enumerate(pack["regimes"]) for i in
               range(pack["ep_per_regime"]) if r == reg]
        R = np.stack([pack["episodes"][i]["RHO"][:, :N_LINK].mean(1)
                      for i in idx])
        m, s = R.mean(0), R.std(0)
        t = np.arange(480)
        ax.plot(t, m, color=col, label=reg, lw=1.4)
        ax.fill_between(t, m - s, m + s, color=col, alpha=0.15)
    ax.axvspan(0, 20, color="#bbbbbb", alpha=0.4)
    ax.set_xlabel("episode minute"); ax.set_ylabel(r"mean occupancy $\bar\rho$")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_regimes.pdf"))
    plt.close(fig)


def fig_corridor(pack):
    """Occupancy heatmap along an E-W corridor, oversaturated episode."""
    metas = pack["metas"]
    ei = pack["ep_per_regime"] * 2  # burst[0]
    meta = metas[ei]
    # corridor = row 0, E-bound links (d=0) + W-bound (d=2)
    row = [i for i, (r, c, d) in enumerate(meta["links"]) if r == 0]
    east = sorted([i for i in row if meta["links"][i][2] == 0],
                  key=lambda i: meta["links"][i][1])
    west = sorted([i for i in row if meta["links"][i][2] == 2],
                  key=lambda i: meta["links"][i][1], reverse=True)
    nsteps = meta["n_steps"]                    # (steps,48), 5-s steps
    occ = nsteps / 22.0
    occ = occ.reshape(480, 12, -1).mean(1)       # minute-mean occupancy
    seq = occ[:, east + west].T                  # rows=links
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    im = ax.imshow(seq, aspect="auto", cmap="viridis", vmin=0, vmax=1,
                   extent=[0, 480, seq.shape[0], 0])
    ax.set_yticks(np.arange(seq.shape[0]) + 0.5)
    ax.set_yticklabels([f"L{i}" for i in east + west], fontsize=6)
    ax.set_xlabel("episode minute")
    ax.set_xticks(np.arange(0, 481, 60))
    fig.colorbar(im, ax=ax, label="occupancy")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_corridor.pdf"))
    plt.close(fig)


def fig_burst(pack):
    """Departure flow + occupancy of most loaded corridor link with green
    phases shaded (this is Fig. 5 the reviewer asked about)."""
    ei = pack["ep_per_regime"] * 2
    ep = pack["episodes"][ei]
    meta = pack["metas"][ei]
    occ = ep["RHO"][:, :N_LINK]
    li = int(occ.mean(0).argmax())
    lo_, hi_ = 200, 320
    t = np.arange(lo_, hi_)
    fig, ax1 = plt.subplots(figsize=(4.4, 2.8))
    ax2 = ax1.twinx()
    ax2.plot(t, ep["Y"][lo_:hi_, li], color="#1f77b4", lw=1.2,
             label="departure flow")
    ax1.plot(t, ep["RHO"][lo_:hi_, li], color="#d62728", lw=1.2,
             label="occupancy")
    g = ep["GAM"][lo_:hi_, li] > 0.5
    ax1.fill_between(t, 0, 1, where=g, color="#2ca02c", alpha=0.18,
                     label="green")
    ax1.set_ylim(0, 1.02)
    ax1.set_ylabel("occupancy", color="#d62728")
    ax2.set_ylabel("departure flow (veh/min)", color="#1f77b4")
    ax1.set_xlabel("episode minute")
    ax1.tick_params(axis="y", colors="#d62728")
    ax2.tick_params(axis="y", colors="#1f77b4")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_bursts.pdf"))
    plt.close(fig)


def fig_horizon(main):
    """MAE vs horizon per model (mean over seeds)."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    names = [n for n in ["Ridge", "GRU", "GRU-C", "GRU-FP", "GCN-GRU",
                         "GCN-GRU-FP", "STGCN", "STGCN-FP", "GWNet",
                         "GWNet-FP", "CAST-Net"]
             if any(k.startswith(n + "|") for k in main)]
    resdir = RES
    for n in names:
        p = os.path.join(resdir, f"pred_{n}_s0.npz")
        if not os.path.exists(p):
            p = os.path.join(resdir, f"pred_{n}.npz")
        if not os.path.exists(p):
            continue
        preds = np.load(p)["preds"]
        w = np.load(os.path.join(DATA, "windows_test.npz"))
        err = np.abs(preds - w["Y"])               # (nw,30,48)
        hmae = err.mean(axis=(0, 2))
        ax.plot(np.arange(1, 31), hmae, label=n, color=C_MODEL.get(n),
                lw=1.4 if n != "CAST-Net" else 2.2)
    ax.set_xlabel("horizon (min)"); ax.set_ylabel("MAE (veh/min)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "forecast_horizon2.png"), dpi=200)
    plt.close(fig)


def fig_linkwise(pack, main):
    """Per-link green-time variability vs CAST-Net error gap (Prop. 3 check)."""
    w = np.load(os.path.join(DATA, "windows_test.npz"))
    # per-link green variability: std of future green fraction over windows
    gvar = w["GF"][:, :, :N_LINK].std(axis=(0, 1))
    p_ref = np.load(os.path.join(RES, "pred_GRU_s0.npz"))["preds"]
    p_cast = np.load(os.path.join(RES, "pred_CAST-Net_s0.npz"))["preds"]
    gap = (np.abs(p_ref - w["Y"]).mean(axis=(0, 1))
           - np.abs(p_cast - w["Y"]).mean(axis=(0, 1)))
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.scatter(gvar, gap, s=22, c="#1f77b4", alpha=0.8)
    m_, b_ = np.polyfit(gvar, gap, 1)
    xs = np.linspace(gvar.min(), gvar.max(), 50)
    ax.plot(xs, m_ * xs + b_, color="#d62728", lw=1.4)
    r = np.corrcoef(gvar, gap)[0, 1]
    ax.set_xlabel(r"per-link green-time variability (std of $G_i$)")
    ax.set_ylabel("MAE gap GRU $-$ CAST-Net (veh/min)")
    ax.set_title(f"Pearson $r={r:.2f}$", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_linkwise.pdf"))
    plt.close(fig)
    return float(r)


def fig_phasetrans(pack):
    """Test error vs distance to nearest phase transition."""
    w = np.load(os.path.join(DATA, "windows_test.npz"))
    p_cast = np.load(os.path.join(RES, "pred_CAST-Net_s0.npz"))["preds"]
    p_gru = np.load(os.path.join(RES, "pred_GRU_s0.npz"))["preds"]
    p_gruc = np.load(os.path.join(RES, "pred_GRU-C_s0.npz"))["preds"]
    gf = w["GF"][:, :, :N_LINK]                     # (nw,30,48)
    trans = np.abs(np.diff((gf > 0.5).astype(np.int8), axis=1,
                           prepend=(gf[:, :1] > 0.5).astype(np.int8)))
    dist = np.zeros_like(gf)
    for k in range(30):
        left = np.argmax(trans[:, :k + 1][:, ::-1] > 0, axis=1)
        right = np.argmax(np.where(trans[:, k:] > 0, trans[:, k:], 0),
                          axis=1)
        dl = np.where(trans[:, :k + 1].any(1), left, 30)
        has_r = trans[:, k:].any(1)
        dr = np.where(has_r, right, 30)
        dist[:, k] = np.minimum(dl, dr)
    bins = [(0, 2), (2, 5), (5, 10), (10, 30)]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for name, p, col in [("GRU", p_gru, "#2ca02c"),
                         ("GRU-C", p_gruc, "#17becf"),
                         ("CAST-Net", p_cast, "#d62728")]:
        err = np.abs(p - w["Y"])
        ys = [err[(dist >= a) & (dist < b)].mean()
              if ((dist >= a) & (dist < b)).any() else np.nan
              for a, b in bins]
        ax.plot(range(len(bins)), ys, "o-", color=col, label=name)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(["0-2", "2-5", "5-10", ">10"])
    ax.set_xlabel("distance to nearest phase transition (min)")
    ax.set_ylabel("MAE (veh/min)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_phasetrans.pdf"))
    plt.close(fig)


def fig_robust(rob):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ps, ms = [], []
    for tag, x in [("clean", 0), ("pert05", 5), ("pert15", 15),
                   ("pert30", 30)]:
        vals = [v["MAE"] for k, v in rob.items() if k.startswith(tag + "|")]
        if vals:
            ps.append(x); ms.append(np.mean(vals))
    axes[0].plot(ps, ms, "o-", color="#d62728")
    axes[0].set_xlabel("plan corruption (%)")
    axes[0].set_ylabel("test MAE (veh/min)")
    axes[0].set_title("perturbed plan")
    ls, ms2 = [], []
    for tag, x in [("look5", 5), ("look10", 10), ("look15", 15),
                   ("clean", 30)]:
        vals = [v["MAE"] for k, v in rob.items() if k.startswith(tag + "|")]
        if vals:
            ls.append(x); ms2.append(np.mean(vals))
    axes[1].plot(ls, ms2, "o-", color="#1f77b4")
    axes[1].set_xlabel("published lookahead (min)")
    axes[1].set_ylabel("test MAE (veh/min)")
    axes[1].set_title("shortened plan")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_robust.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- tables
def fmt(ms):
    m_, s_ = np.mean(ms), np.std(ms)
    return f"{m_:.3f}$\\pm${s_:.3f}"


def table_main(main):
    """LaTeX rows: model & MAE+-sd & RMSE & MAPE & MAE@5/15/30 & cong MAE."""
    rows = []
    order = ["HA", "Ridge", "GRU", "GRU-C", "GRU-FP", "GCN-GRU",
             "GCN-GRU-FP", "STGCN", "STGCN-FP", "GWNet", "GWNet-FP",
             "CAST-Net"]
    for n in order:
        ks = [k for k in main if k == n or k.startswith(n + "|")]
        if not ks:
            continue
        mae = [main[k]["all"]["MAE"] for k in ks]
        rmse = [main[k]["all"]["RMSE"] for k in ks]
        mape = [main[k]["all"]["MAPE"] for k in ks]
        m5 = [main[k]["all"]["MAE5"] for k in ks]
        m15 = [main[k]["all"]["MAE15"] for k in ks]
        m30 = [main[k]["all"]["MAE30"] for k in ks]
        mc = [main[k]["cong"]["MAE"] for k in ks]
        rows.append(f"{n} & {fmt(mae)} & {np.mean(rmse):.3f} & "
                    f"{np.mean(mape):.1f} & {np.mean(m5):.3f} & "
                    f"{np.mean(m15):.3f} & {np.mean(m30):.3f} & "
                    f"{np.mean(mc):.3f} \\\\")
    return rows


def table_ablation(ab, main):
    rows = []
    ref = [v["all"]["MAE"] for k, v in main.items()
           if k.startswith("CAST-Net|")]
    rows.append(f"CAST-Net (full) & {fmt(ref)} \\\\")
    for n in ["CAST-noEmb", "CAST-noGate", "CAST-noPlan", "CAST-noBound"]:
        ks = [k for k in ab if k.startswith(n + "|")]
        if ks:
            mae = [ab[k]["all"]["MAE"] for k in ks]
            rows.append(f"\\quad $-$ {n[5:]} & {fmt(mae)} \\\\")
    return rows


def table_params(main):
    rows = []
    seen = {}
    for k, v in main.items():
        n = k.split("|")[0]
        if n in ("HA", "Ridge"):
            continue
        seen.setdefault(n, []).append((v.get("params", 0),
                                       v.get("train_sec", 0)))
    for n, vs in seen.items():
        p = np.mean([v[0] for v in vs]) / 1e3
        t = np.mean([v[1] for v in vs])
        rows.append(f"{n} & {p:.1f}k & {t:.0f}s \\\\")
    return rows


if __name__ == "__main__":
    pack = load_pack()
    main, ab, rob = jload("main.json"), jload("ablation.json"), \
        jload("robust.json")
    fig_network(pack); print("fig_network")
    fig_regimes(pack); print("fig_regimes")
    fig_corridor(pack); print("fig_corridor")
    fig_burst(pack); print("fig_burst")
    if main:
        fig_horizon(main); print("fig_horizon")
        r = fig_linkwise(pack, main); print("fig_linkwise r=", r)
        fig_phasetrans(pack); print("fig_phasetrans")
        print("\n".join(table_main(main)))
        print("---params---")
        print("\n".join(table_params(main)))
    if rob:
        fig_robust(rob); print("fig_robust")
    if ab and main:
        print("---ablation---")
        print("\n".join(table_ablation(ab, main)))
