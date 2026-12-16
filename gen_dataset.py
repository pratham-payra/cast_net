"""Generate the SignalGrid dataset: 60 episodes (20 per regime), minute
aggregates, phase features, adjacency, and split bookkeeping."""
import json
import os
import pickle
import time

import numpy as np

from simulator import (MIN_PER_EP, N_LINK, N_NODE, adjacency, gen_episode,
                       green_frac_minute, phase_features)

OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)

REGIMES = ["free", "peak", "burst"]
EP_PER_REGIME = 20
# episode-wise split: 14/3/3 per regime -> 42/9/9 overall
SPLIT_IDX = {"train": range(0, 14), "val": range(14, 17), "test": range(17, 20)}


def main():
    t0 = time.time()
    episodes = []
    metas = []
    for k, reg in enumerate(REGIMES):
        for i in range(EP_PER_REGIME):
            seed = 1000 * (k + 1) + i
            store = (i == 0)  # keep per-step occupancy for one episode/regime
            d, m = gen_episode(seed, reg, store_steps=store)
            # phase features for every minute
            U = np.stack([phase_features(m, mm) for mm in range(MIN_PER_EP)])
            d["U"] = U
            # per-node green fraction per minute (for readout bound)
            G = np.zeros((MIN_PER_EP, N_NODE))
            for node in range(N_NODE):
                G[:, node] = [green_frac_minute(m, node, mm)
                              for mm in range(MIN_PER_EP)]
            d["GFUT"] = G
            m["regime"] = reg
            m["seed"] = seed
            episodes.append(d)
            metas.append(m)
            rho = d["RHO"][:, :N_LINK].mean()
            print(f"{reg}[{i}] seed={seed} rho={rho:.3f} "
                  f"spill={m['spill_frac']*100:.1f}% "
                  f"({time.time()-t0:.0f}s)", flush=True)

    A = adjacency(metas[0])
    with open(os.path.join(OUT, "episodes.pkl"), "wb") as f:
        pickle.dump(dict(episodes=episodes, metas=metas, adj=A,
                         split=SPLIT_IDX, regimes=REGIMES,
                         ep_per_regime=EP_PER_REGIME), f)
    np.save(os.path.join(OUT, "adj.npy"), A)

    # summary statistics
    for reg in REGIMES:
        idx = [k * EP_PER_REGIME + i for k, r in enumerate(REGIMES)
               for i in range(EP_PER_REGIME) if r == reg]
        rho = np.mean([episodes[i]["RHO"][:, :N_LINK].mean() for i in idx])
        jam = np.mean([(episodes[i]["RHO"][:, :N_LINK] > 0.9).mean()
                       for i in idx])
        spill = np.mean([metas[i]["spill_frac"] for i in idx])
        entry = np.mean([episodes[i]["RHO"][:, N_LINK:].mean() for i in idx])
        print(f"{reg}: rho={rho:.3f} jam={jam*100:.1f}% spill={spill*100:.1f}% "
              f"entryq={entry:.2f}")
    print("saved to", OUT)


if __name__ == "__main__":
    main()
