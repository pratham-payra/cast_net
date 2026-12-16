"""Models: HA, Ridge (numpy) and torch forecasters.

Torch models share the interface
    forward(X, U, UF, GF, A) -> (B, H, 48)
where
    X  : (B, T, N, 3)   traffic features [rho, iota*0.1, y*0.1]
    U  : (B, T, N, 3)   past control features [gamma, cos, sin]
    UF : (B, H, N, 3)   future plan features (same encoding)
    GF : (B, H, N)      future per-minute green fraction in [0,1]
    A  : (N, N)         directed adjacency, A[i,j]=1 if flow may pass i->j
Targets are departure flows in veh/min on the 48 internal links.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_NODE = 64
N_LINK = 48
HID = 64
DCYC = 16
SAT_MIN = 30.0  # veh/min per-minute saturation bound (60*s_i)


# ---------------------------------------------------------------- baselines
class GRUForecaster(nn.Module):
    """Shared per-node GRU encoder + linear multi-horizon head.

    use_ctrl: append past control features (GRU-C).
    use_plan: non-autoregressive plan-conditioned decoder (GRU-FP).
    use_graph: two rounds of normalized-adjacency propagation (GCN-GRU).
    """

    def __init__(self, T, H, use_ctrl=False, use_plan=False, use_graph=False):
        super().__init__()
        self.T, self.H = T, H
        self.use_plan, self.use_graph = use_plan, use_graph
        fin = 3 + (3 if use_ctrl else 0)
        self.enc = nn.GRU(fin, HID, batch_first=True)
        if use_graph:
            self.W0 = nn.Linear(HID, HID)
            self.W1 = nn.Linear(HID, HID)
        if use_plan:
            self.cyc = nn.Sequential(nn.Linear(3, DCYC), nn.Tanh())
            self.dec = nn.GRUCell(1 + HID + DCYC, HID)
            self.head = nn.Linear(HID, 1)
        else:
            self.head = nn.Linear(HID, H)

    def forward(self, X, U, UF, GF, A):
        B, T, N, _ = X.shape
        feats = [X]
        if self.enc.input_size == 6:
            feats.append(U)
        inp = torch.cat(feats, -1)
        inp = inp.permute(0, 2, 1, 3).reshape(B * N, T, -1)  # (B*N,T,F)
        h = self.enc(inp)[1][-1]                            # (B*N, HID)
        if self.use_graph:
            An = A + torch.eye(N, device=A.device)
            deg = An.sum(1).clamp(min=1)
            An = An / deg.sqrt()[:, None] / deg.sqrt()[None, :]
            hn = h.view(B, N, HID)
            for _ in range(2):
                hn = F.relu(self.W0(hn) + An @ self.W1(hn))
            h = hn.reshape(B * N, HID)
        if not self.use_plan:
            out = self.head(h).view(B, N, self.H).permute(0, 2, 1)  # (B,H,N)
        else:
            e = self.cyc(UF)                      # (B,H,N,DCYC)
            yl = X[:, -1, :, 2:3]                 # last observed flow (scaled)
            dec_h = h
            outs = []
            for k in range(self.H):
                z = torch.cat([yl.reshape(B * N, 1), h,
                               e[:, k].reshape(B * N, DCYC)], -1)
                dec_h = self.dec(z, dec_h)
                outs.append(self.head(dec_h))
            out = torch.stack(outs, 1).view(B, N, self.H).permute(0, 2, 1)
        return out[:, :, :N_LINK] * 10.0          # back to veh/min


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.t1 = nn.Conv2d(cin, cout * 2, (1, k), padding=(0, k // 2))
        self.g = nn.Linear(cout, cout)
        self.t2 = nn.Conv2d(cout, cout, (1, k), padding=(0, k // 2))
        self.res = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x, An):
        # x: (B, C, N, T)
        r = x if self.res is None else self.res(x)
        x = F.glu(self.t1(x), dim=1)                       # (B,C,N,T)
        x = An @ self.g(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = F.relu(self.t2(x) + r)
        return x


class STGCNForecaster(nn.Module):
    """Simplified STGCN: two spatio-temporal blocks + horizon head.
    use_plan: per-step plan-conditioned MLP head (STGCN-FP)."""

    def __init__(self, T, H, use_plan=False):
        super().__init__()
        self.T, self.H, self.use_plan = T, H, use_plan
        self.b1 = STGCNBlock(3, HID)
        self.b2 = STGCNBlock(HID, HID)
        if use_plan:
            self.cyc = nn.Sequential(nn.Linear(3, DCYC), nn.Tanh())
            self.head = nn.Sequential(nn.Linear(HID + DCYC, HID), nn.ReLU(),
                                      nn.Linear(HID, 1))
        else:
            self.head = nn.Linear(HID, H)

    def forward(self, X, U, UF, GF, A):
        B, T, N, _ = X.shape
        x = X.permute(0, 3, 2, 1)                          # (B,3,N,T)
        An = A + torch.eye(N, device=A.device)
        An = An / An.sum(1, keepdim=True).clamp(min=1)
        x = self.b2(self.b1(x, An), An)                    # (B,HID,N,T)
        h = x[..., -1].permute(0, 2, 1)                    # (B,N,HID)
        if not self.use_plan:
            out = self.head(h).permute(0, 2, 1)            # (B,H,N)
        else:
            e = self.cyc(UF)                               # (B,H,N,DCYC)
            out = self.head(torch.cat([
                h[:, None, :, :].expand(B, self.H, N, HID), e], -1))
            out = out.squeeze(-1)                          # (B,H,N)
        return out[:, :, :N_LINK] * 10.0


class GWNetForecaster(nn.Module):
    """Simplified Graph WaveNet: adaptive adjacency + dilated gated temporal
    convs with graph mixing. use_plan: plan-conditioned head (GWNet-FP)."""

    def __init__(self, T, H, use_plan=False, nemb=10):
        super().__init__()
        self.T, self.H, self.use_plan = T, H, use_plan
        self.E1 = nn.Parameter(torch.randn(N_NODE, nemb) * 0.1)
        self.E2 = nn.Parameter(torch.randn(nemb, N_NODE) * 0.1)
        self.dils = [1, 2, 4, 8]
        self.filt = nn.ModuleList()
        self.gate = nn.ModuleList()
        self.gcn = nn.ModuleList()
        self.res = nn.ModuleList()
        cin = 3
        for dl in self.dils:
            self.filt.append(nn.Conv2d(cin, HID, (1, 2), dilation=(1, dl)))
            self.gate.append(nn.Conv2d(cin, HID, (1, 2), dilation=(1, dl)))
            self.gcn.append(nn.Linear(HID, HID))
            self.res.append(nn.Conv2d(cin, HID, 1))
            cin = HID
        self.skip = nn.Conv2d(HID, HID, 1)
        if use_plan:
            self.cyc = nn.Sequential(nn.Linear(3, DCYC), nn.Tanh())
            self.head = nn.Sequential(nn.Linear(HID + DCYC, HID), nn.ReLU(),
                                      nn.Linear(HID, 1))
        else:
            self.head = nn.Linear(HID + T * 0, H)  # over last-step embedding

    def forward(self, X, U, UF, GF, A):
        B, T, N, _ = X.shape
        x = X.permute(0, 3, 2, 1)                          # (B,3,N,T)
        adp = F.softmax(F.relu(self.E1 @ self.E2), dim=1)  # (N,N)
        skip = 0
        for d, (cf, cg, gc, rc) in enumerate(zip(
                self.filt, self.gate, self.gcn, self.res)):
            pad = (2 - 1) * self.dils[d]
            xf = cf(F.pad(x, (pad, 0)))
            xg = cg(F.pad(x, (pad, 0)))
            h = torch.tanh(xf) * torch.sigmoid(xg)         # (B,HID,N,T)
            h = adp @ gc(h.permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
            x = rc(x) + h                                  # residual
            skip = skip + h[..., -1]
        h = F.relu(self.skip(skip.permute(0, 2, 1).unsqueeze(-1))).squeeze(-1)
        h = h.permute(0, 2, 1)                             # (B,N,HID)
        if not self.use_plan:
            out = self.head(h).permute(0, 2, 1)
        else:
            e = self.cyc(UF)
            out = self.head(torch.cat([
                h[:, None, :, :].expand(B, self.H, N, HID), e], -1)).squeeze(-1)
        return out[:, :, :N_LINK] * 10.0


# ---------------------------------------------------------------- CAST-Net
class CASTNet(nn.Module):
    """Control-aware spatio-temporal graph network (manuscript Section 4).

    ablate: None | 'phaseemb' | 'gate' | 'plan' | 'bound'
    """

    def __init__(self, T, H, ablate=None, d=HID, dc=DCYC, L=2):
        super().__init__()
        self.T, self.H, self.L = T, H, L
        self.ablate = ablate
        fin = 3 if ablate == "phaseemb" else 6
        self.enc = nn.GRU(fin, d, batch_first=True)
        self.dc = dc
        if ablate != "phaseemb":
            self.cyc = nn.Sequential(nn.Linear(3, dc), nn.Tanh())
            self.wg = nn.Linear(2 * dc, 1)
        self.W0 = nn.Linear(d, d)
        self.W1 = nn.Linear(d, d)
        if ablate == "phaseemb":
            dec_in = 1 + d
        elif ablate == "plan":
            dec_in = 1 + d + dc
        else:
            dec_in = 1 + d + dc
        self.dec = nn.GRUCell(dec_in, d)
        self.head = nn.Linear(d, 1)
        nn.init.constant_(self.head.bias, -2.0)
        if ablate == "bound":
            self.lin = nn.Linear(d, 1)

    def forward(self, X, U, UF, GF, A, edge_index):
        B, T, N, _ = X.shape
        if self.ablate == "phaseemb":
            inp = X
        else:
            inp = torch.cat([X, U], -1)
        inp = inp.permute(0, 2, 1, 3).reshape(B * N, T, -1)  # (B*N,T,F)
        h = self.enc(inp)[1][-1].view(B, N, -1)

        # gates
        if self.ablate in ("phaseemb", "gate"):
            g = None
        else:
            e = self.cyc(U[:, -1])                          # (B,N,dc)
            es, ed = e[:, edge_index[0]], e[:, edge_index[1]]
            g = torch.sigmoid(self.wg(torch.cat([es, ed], -1)))[:, :, 0]  # (B,E)

        hn = h
        for _ in range(self.L):
            if g is None:
                agg = A @ self.W1(hn)
            else:
                msg = self.W1(hn)[:, edge_index[0]] * g[..., None]
                agg = torch.zeros_like(hn)
                agg.index_add_(1, edge_index[1], msg)
            hn = F.relu(self.W0(hn) + agg)
        h = h + hn                                          # residual

        dec_h = h.reshape(B * N, -1)
        hflat = h.reshape(B * N, -1)
        yl = X[:, -1, :, 2:3].reshape(B * N, 1)
        if self.ablate == "phaseemb":
            e_last = None
        else:
            e_last = self.cyc(U[:, -1]).reshape(B * N, self.dc)
            e_fut = self.cyc(UF)                            # (B,H,N,dc)
        outs = []
        for k in range(self.H):
            if self.ablate == "phaseemb":
                z = torch.cat([yl, hflat], -1)
            else:
                ek = (e_last if self.ablate == "plan"
                      else e_fut[:, k].reshape(B * N, self.dc))
                z = torch.cat([yl, hflat, ek], -1)
            dec_h = self.dec(z, dec_h)
            outs.append(dec_h)
        ht = torch.stack(outs, 1).view(B, N, self.H, -1).permute(0, 2, 1, 3)

        if self.ablate == "bound":
            out = self.lin(ht).squeeze(-1)
        else:
            s = torch.sigmoid(self.head(ht)).squeeze(-1)    # (B,H,N)
            gf = GF if self.ablate != "plan" else \
                U[:, -1, :, 0][:, None, :].expand(B, self.H, N)
            out = SAT_MIN * gf * s
        return out[:, :, :N_LINK]


# ---------------------------------------------------------------- registry
def build_model(name, T=30, H=30, device="cpu"):
    table = {
        "GRU": lambda: GRUForecaster(T, H),
        "GRU-C": lambda: GRUForecaster(T, H, use_ctrl=True),
        "GRU-FP": lambda: GRUForecaster(T, H, use_ctrl=True, use_plan=True),
        "GCN-GRU": lambda: GRUForecaster(T, H, use_graph=True),
        "GCN-GRU-FP": lambda: GRUForecaster(T, H, use_ctrl=True,
                                            use_graph=True, use_plan=True),
        "STGCN": lambda: STGCNForecaster(T, H),
        "STGCN-FP": lambda: STGCNForecaster(T, H, use_plan=True),
        "GWNet": lambda: GWNetForecaster(T, H),
        "GWNet-FP": lambda: GWNetForecaster(T, H, use_plan=True),
        "CAST-Net": lambda: CASTNet(T, H),
        "CAST-noEmb": lambda: CASTNet(T, H, ablate="phaseemb"),
        "CAST-noGate": lambda: CASTNet(T, H, ablate="gate"),
        "CAST-noPlan": lambda: CASTNet(T, H, ablate="plan"),
        "CAST-noBound": lambda: CASTNet(T, H, ablate="bound"),
    }
    return table[name]().to(device)
