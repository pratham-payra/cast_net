import time
import numpy as np
from simulator import gen_episode, N_LINK

for reg in ["free", "peak", "burst"]:
    t0 = time.time()
    d, m = gen_episode(1, reg)
    rho_l = d["RHO"][:, :N_LINK]
    rho_b = d["RHO"][:, N_LINK:]
    rho = rho_l.mean()
    p90 = np.percentile(rho_l, 90)
    jam = (rho_l > 0.9).mean()
    dy = np.abs(np.diff(d["Y"][:, :N_LINK], axis=0)).mean()
    print(f"{reg}: rho={rho:.3f} p90={p90:.2f} jam%={jam*100:.1f} "
          f"buf={rho_b.mean():.2f} spill={m['spill_frac']*100:.1f}% "
          f"dY={dy:.2f} t={time.time()-t0:.1f}s")
