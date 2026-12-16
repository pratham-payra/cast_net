"""SignalGrid: discrete-time control-conditioned CTM benchmark simulator.

Implements the model of the manuscript: 4x4 grid of signalized junctions,
48 directed internal links + 16 bounded boundary-entry buffers, randomized
fixed-time plans, Poisson boundary demand in three regimes.
"""
import numpy as np

# ---------------- global constants (manuscript Section 5) ----------------
DT = 5.0            # s, simulation step
S_PER_MIN = 12      # steps per minute
LEN = 150.0         # m, link length
NJAM = 22.0         # veh, storage
SAT = 0.5           # veh/s
VF, WB = 10.0, 6.0  # m/s
DF = DT * VF / LEN  # 1/3
DB = DT * WB / LEN  # 1/5
SDT = SAT * DT      # 2.5 veh/step
BBUF = 60.0         # boundary buffer bound (veh)
EXIT_DAMP = {"free": 1.0, "peak": 0.65, "burst": 0.50}  # outward share allowed to exit
EXIT_CAP = {"free": 1.0, "peak": 0.45, "burst": 0.35}   # max exit share
MIN_PER_EP = 480    # 8 h
WARMUP = 20         # minutes excluded
N_LINK = 48
N_BUF = 16
N_NODE = 64

DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]  # E, N, W, S
AXIS = [0, 1, 0, 1]                        # E/W -> EW(0), N/S -> NS(1)
OPP = [2, 3, 0, 1]
LEFT = [1, 2, 3, 0]
RIGHT = [3, 0, 1, 2]

GRID = 4
JID = lambda r, c: r * GRID + c


def junction_dirs(r, c):
    """direction indices leaving junction (r,c) that stay inside the grid."""
    out = []
    for d, (dr, dc) in enumerate(DIRS):
        rr, cc = r + dr, c + dc
        if 0 <= rr < GRID and 0 <= cc < GRID:
            out.append(d)
    return out


def build_topology():
    """Return link/buffer metadata and turning-share index structure."""
    links = []   # (src_r, src_c, d) : leaves junction (src), heading d, ends at (src+d)
    for r in range(GRID):
        for c in range(GRID):
            for d in junction_dirs(r, c):
                links.append((r, c, d))
    assert len(links) == N_LINK
    lid = {t: i for i, t in enumerate(links)}

    # boundary entries: one per perimeter junction per side it borders
    bufs = []    # (r, c, side_dir) : external approach entering junction (r,c) from side_dir
    for r in range(GRID):
        for c in range(GRID):
            for d, (dr, dc) in enumerate(DIRS):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < GRID and 0 <= cc < GRID):
                    bufs.append((r, c, d))
    assert len(bufs) == N_BUF
    bid = {t: i for i, t in enumerate(bufs)}

    # link -> (end junction r,c) and its axis
    link_end = [(links[i][0] + DIRS[links[i][2]][0],
                 links[i][1] + DIRS[links[i][2]][1]) for i in range(N_LINK)]
    link_axis = [AXIS[links[i][2]] for i in range(N_LINK)]
    link_jun = [JID(*link_end[i]) for i in range(N_LINK)]

    # buffer -> its junction and axis (= axis of first outgoing dir, its "approach")
    buf_jun = [JID(b[0], b[1]) for b in bufs]
    buf_axis = [AXIS[junction_dirs(b[0], b[1])[0]] for b in bufs]

    # downstream options per link: (through,left,right) relative dirs at end junction
    link_next = []   # list over links -> list of (rel, target_link_idx or -1 for exit)
    for i in range(N_LINK):
        jr, jc = link_end[i]
        d0 = links[i][2]                       # travel direction entering junction
        opts = []
        for rel, dd in (("T", d0), ("L", LEFT[d0]), ("R", RIGHT[d0])):
            rr, cc = jr + DIRS[dd][0], jc + DIRS[dd][1]
            if 0 <= rr < GRID and 0 <= cc < GRID:
                opts.append((rel, lid[(jr, jc, dd)]))
            else:
                opts.append((rel, -1))
        link_next.append(opts)

    buf_next = []    # buffer -> its junction's outgoing internal links
    for b in bufs:
        jr, jc = b[0], b[1]
        buf_next.append([lid[(jr, jc, d)] for d in junction_dirs(jr, jc)])

    return links, bufs, link_jun, link_axis, buf_jun, buf_axis, link_next, buf_next


def draw_plan(rng):
    """random fixed-time plan: C in {12,16} steps, one all-red step."""
    C = rng.choice([12, 16])
    lo, hi = int(np.ceil(0.25 * C)), int(np.floor(0.67 * C))
    aA = int(rng.integers(lo, hi + 1))
    aB = C - 1 - aA
    if aB / C < 0.25:  # keep both axes inside [0.25,0.67]
        aA = C - 1 - int(np.ceil(0.25 * C))
        aB = C - 1 - aA
    o = int(rng.integers(0, C))
    return C, aA, aB, o


def green_at(C, aA, o, axis, t):
    phi = (t + o) % C
    if axis == 0:
        return 1.0 if phi < aA else 0.0
    return 1.0 if phi > aA else 0.0


def gen_episode(seed, regime, store_steps=False, jitter=0.0):
    """Simulate one episode. Returns minute-aggregated arrays and metadata.
    jitter>0 perturbs physics (sat flow, wave speeds, jam density) per link by
    U(1-j,1+j) and adds detector noise to the minute aggregates."""
    rng = np.random.default_rng(seed)
    links, bufs, link_jun, link_axis, buf_jun, buf_axis, link_next, buf_next = build_topology()

    # junction plans (C, aA, aB, o)
    plans = [draw_plan(rng) for _ in range(GRID * GRID)]
    # turning shares: Dirichlet around (0.6,0.2,0.2)
    alpha = np.array([6.0, 2.0, 2.0])
    share_TLR = rng.dirichlet(alpha, size=N_LINK)
    share_buf = rng.dirichlet(np.ones(3) * 3.0, size=N_BUF)

    # demand profile per boundary entry (veh/step Poisson mean)
    lam_t = demand_profile(regime, rng)          # (steps, N_BUF)
    steps = MIN_PER_EP * S_PER_MIN

    # per-link physics (jittered for transfer validation)
    if jitter > 0:
        jf = lambda s: rng.uniform(1 - jitter, 1 + jitter, s)
        sat_i, vf_i, wb_i, nj_i = SAT * jf(N_LINK), VF * jf(N_LINK), \
            WB * jf(N_LINK), NJAM * jf(N_LINK)
        sat_b = SAT * rng.uniform(1 - jitter, 1 + jitter, N_BUF)
    else:
        sat_i = np.full(N_LINK, SAT); vf_i = np.full(N_LINK, VF)
        wb_i = np.full(N_LINK, WB); nj_i = np.full(N_LINK, NJAM)
        sat_b = np.full(N_BUF, SAT)
    df_i = DT * vf_i / LEN
    db_i = DT * wb_i / LEN
    sdt_i = sat_i * DT
    sdt_b = sat_b * DT * 2.0

    n = np.zeros(N_LINK)
    b = np.zeros(N_BUF)

    # minute aggregates
    Y = np.zeros((MIN_PER_EP, N_NODE))      # departures
    IOTA = np.zeros((MIN_PER_EP, N_NODE))   # entering flow
    RHO = np.zeros((MIN_PER_EP, N_NODE))    # time-mean occupancy
    GAM = np.zeros((MIN_PER_EP, N_NODE))    # green fraction
    Nrec = np.zeros((MIN_PER_EP, N_LINK)) if store_steps else None
    Nsteps = np.zeros((steps, N_LINK)) if store_steps else None

    spill_steps = 0
    tot_steps = 0

    for t in range(steps):
        m = t // S_PER_MIN
        # green per node this step
        g_link = np.array([green_at(plans[link_jun[i]][0], plans[link_jun[i]][1],
                                    plans[link_jun[i]][3], link_axis[i], t)
                           for i in range(N_LINK)])
        g_buf = np.array([green_at(plans[buf_jun[i]][0], plans[buf_jun[i]][1],
                                   plans[buf_jun[i]][3], buf_axis[i], t)
                          for i in range(N_BUF)])

        # desired discharge
        d = np.minimum(df_i * n, sdt_i)
        yhat_link = np.minimum(d, g_link * sdt_i)
        yhat_buf = np.minimum(b, g_buf * sdt_b)  # 2-lane boundary approach

        # demand matrix into downstream links and exits
        inflow = np.zeros(N_LINK)
        out_link = np.zeros(N_LINK)
        out_buf = np.zeros(N_BUF)
        # per downstream link: total desired movement D_j and per-source x
        D = np.zeros(N_LINK)
        contrib = []
        for i in range(N_LINK):
            if yhat_link[i] <= 0:
                continue
            int_sh = np.array([share_TLR[i, k] if link_next[i][k][1] >= 0
                               else 0.0 for k in range(3)])
            ex_raw = share_TLR[i].sum() - int_sh.sum()
            ex = min(EXIT_CAP[regime], EXIT_DAMP[regime] * ex_raw)
            if int_sh.sum() > 0:
                int_sh = int_sh / int_sh.sum() * (1.0 - ex)
            for k, (rel, tgt) in enumerate(link_next[i]):
                if tgt >= 0:
                    amt = yhat_link[i] * int_sh[k]
                    if amt > 0:
                        D[tgt] += amt
                        contrib.append((i, tgt, amt, int_sh[k]))
                else:
                    pass
            out_link[i] += yhat_link[i] * ex  # exit movement
        buf_contrib = []
        for i in range(N_BUF):
            if yhat_buf[i] <= 0:
                continue
            tgts = buf_next[i]
            if len(tgts) == 0:
                continue
            sh = share_buf[i, :len(tgts)]
            sh = sh / sh.sum()
            for k, tgt in enumerate(tgts):
                D[tgt] += yhat_buf[i] * sh[k]
                buf_contrib.append((i, tgt, yhat_buf[i] * sh[k]))

        r = np.minimum(db_i * (nj_i - n), sdt_i)   # receiving
        scale = np.where(D > 0, np.minimum(1.0, r / np.maximum(D, 1e-12)), 1.0)
        spill_steps += int(np.sum((D > 0) & (r < D)))
        tot_steps += int(np.sum(D > 0))

        for i, tgt, amt, sh in contrib:
            x = amt * scale[tgt]
            inflow[tgt] += x
            out_link[i] += x
        for i, tgt, amt in buf_contrib:
            x = amt * scale[tgt]
            inflow[tgt] += x
            out_buf[i] += x

        # state update
        n = n + inflow - out_link
        n = np.clip(n, 0.0, nj_i)
        lam = rng.poisson(lam_t[t])
        b = np.minimum(BBUF, b + lam - out_buf)

        # accumulate
        Y[m, :N_LINK] += out_link
        Y[m, N_LINK:] += out_buf
        IOTA[m, :N_LINK] += inflow
        IOTA[m, N_LINK:] += lam
        RHO[m, :N_LINK] += n / nj_i
        RHO[m, N_LINK:] += b / BBUF
        GAM[m, :N_LINK] += g_link
        GAM[m, N_LINK:] += g_buf
        if store_steps:
            Nsteps[t] = n
            Nrec[m] = n

    RHO /= S_PER_MIN
    GAM /= S_PER_MIN

    if jitter > 0:  # detector noise on the aggregated measurements
        Y *= (1 + rng.normal(0, 0.05, Y.shape))
        IOTA *= (1 + rng.normal(0, 0.05, IOTA.shape))
        RHO = np.clip(RHO + rng.normal(0, 0.02, RHO.shape), 0, 1)
        Y = np.clip(Y, 0, None); IOTA = np.clip(IOTA, 0, None)

    meta = dict(plans=plans, share_TLR=share_TLR, share_buf=share_buf,
                link_jun=link_jun, link_axis=link_axis,
                buf_jun=buf_jun, buf_axis=buf_axis,
                links=links, bufs=bufs,
                link_next=link_next, buf_next=buf_next,
                spill_frac=spill_steps / max(tot_steps, 1))
    if store_steps:
        meta["n_steps"] = Nsteps
    return dict(Y=Y, IOTA=IOTA, RHO=RHO, GAM=GAM), meta


def demand_profile(regime, rng):
    """Poisson mean per step for each boundary entry; (steps, N_BUF)."""
    steps = MIN_PER_EP * S_PER_MIN
    tmin = np.arange(steps) / S_PER_MIN
    prof = np.zeros((steps, N_BUF))
    if regime == "free":
        base = rng.uniform(3.5, 4.5, N_BUF)   # veh/min per entry
        prof[:] = base[None, :]
    elif regime == "peak":
        base = rng.uniform(3.8, 4.8, N_BUF)
        pk = rng.uniform(14.0, 16.0, N_BUF)   # sustained ~3 h peak
        w = np.clip((tmin - 120) / 30.0, 0, 1) * np.clip((360 - tmin) / 30.0, 0, 1)
        prof[:] = base[None, :] + (pk - base)[None, :] * w[:, None]
    elif regime == "burst":
        base = rng.uniform(4.5, 5.5, N_BUF)
        pk = rng.uniform(20.0, 24.0, N_BUF)   # strong surge
        w = np.clip((tmin - 170) / 20.0, 0, 1) * np.clip((350 - tmin) / 20.0, 0, 1)
        prof[:] = base[None, :] + (pk - base)[None, :] * w[:, None]
    return prof / 60.0 * DT  # veh/min -> veh/step


def phase_features(meta, m):
    """control features u_i(m) = [gamma, cos 2pi phi, sin 2pi phi], (N_NODE, 3).
    phi evaluated at the start of minute m (step S_PER_MIN*m)."""
    t = S_PER_MIN * m
    u = np.zeros((N_NODE, 3))
    plans = meta["plans"]
    for i in range(N_LINK):
        j = meta["link_jun"][i]
        C, aA, aB, o = plans[j]
        phi = ((t + o) % C) / C
        g = green_at(C, aA, o, meta["link_axis"][i], t)
        u[i] = [g, np.cos(2 * np.pi * phi), np.sin(2 * np.pi * phi)]
    for k in range(N_BUF):
        j = meta["buf_jun"][k]
        C, aA, aB, o = plans[j]
        phi = ((t + o) % C) / C
        g = green_at(C, aA, o, meta["buf_axis"][k], t)
        u[N_LINK + k] = [g, np.cos(2 * np.pi * phi), np.sin(2 * np.pi * phi)]
    return u


def green_frac_minute(meta, i_node, m):
    """green fraction of node i during minute m."""
    plans = meta["plans"]
    if i_node < N_LINK:
        j = meta["link_jun"][i_node]; ax = meta["link_axis"][i_node]
    else:
        j = meta["buf_jun"][i_node - N_LINK]; ax = meta["buf_axis"][i_node - N_LINK]
    C, aA, aB, o = plans[j]
    return np.mean([green_at(C, aA, o, ax, t) for t in range(S_PER_MIN * m,
                    S_PER_MIN * (m + 1))])


def adjacency(meta):
    """(N_NODE, N_NODE) adjacency A[i,j]=1 if flow can pass i -> j."""
    A = np.zeros((N_NODE, N_NODE))
    for i in range(N_LINK):
        for rel, tgt in meta["link_next"][i]:
            if tgt >= 0:
                A[i, tgt] = 1.0
    for i in range(N_BUF):
        for tgt in meta["buf_next"][i]:
            A[N_LINK + i, tgt] = 1.0
    return A
