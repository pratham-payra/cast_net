"""Export every .npz, .pt and .json under results/ (and data/*.npz) to CSV.

Outputs go to results/csv_exports/ and data/csv_exports/.
- .npz  -> one CSV per key, long format: i0..i_{d-1},value
- .pt   -> one CSV per file: param,flat_index,value
- .json -> one CSV per file: key_path,metric,value
"""
import json
import os

import numpy as np
import torch
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
DIRS = [os.path.join(ROOT, "results"), os.path.join(ROOT, "data")]


def npz_to_csv(path, outdir):
    z = np.load(path, allow_pickle=False)
    base = os.path.splitext(os.path.basename(path))[0]
    for k in z.files:
        a = z[k]
        if a.ndim == 0:
            continue
        a = a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a.reshape(-1, 1)
        # long format: rebuild full index grid
        idx = np.indices(z[k].shape).reshape(z[k].ndim, -1).T \
            if z[k].ndim > 0 else np.zeros((1, 0), int)
        df = pd.DataFrame(idx, columns=[f"i{d}" for d in range(z[k].ndim)])
        df["value"] = z[k].reshape(-1)
        out = os.path.join(outdir, f"{base}__{k}.csv")
        df.to_csv(out, index=False)
        print("wrote", out, df.shape, flush=True)


def pt_to_csv(path, outdir):
    sd = torch.load(path, map_location="cpu")
    base = os.path.splitext(os.path.basename(path))[0]
    rows = []
    for name, t in sd.items():
        flat = t.reshape(-1).numpy()
        rows.append(pd.DataFrame(
            {"param": name, "flat_index": np.arange(flat.size),
             "value": flat}))
    df = pd.concat(rows, ignore_index=True)
    out = os.path.join(outdir, f"{base}.csv")
    df.to_csv(out, index=False)
    print("wrote", out, df.shape, flush=True)


def flatten(obj, prefix=""):
    for k, v in obj.items():
        p = f"{prefix}|{k}" if prefix else str(k)
        if isinstance(v, dict):
            yield from flatten(v, p)
        elif isinstance(v, list):
            for i, x in enumerate(v):
                yield f"{p}|{i}", x
        else:
            yield p, v


def json_to_csv(path, outdir):
    d = json.load(open(path))
    base = os.path.splitext(os.path.basename(path))[0]
    rows = [{"key_path": p, "value": v} for p, v in flatten(d)]
    df = pd.DataFrame(rows)
    out = os.path.join(outdir, f"{base}.csv")
    df.to_csv(out, index=False)
    print("wrote", out, df.shape, flush=True)


def main():
    for d in DIRS:
        if not os.path.isdir(d):
            continue
        outdir = os.path.join(d, "csv_exports")
        os.makedirs(outdir, exist_ok=True)
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if not os.path.isfile(p):
                continue
            try:
                if f.endswith(".npz"):
                    npz_to_csv(p, outdir)
                elif f.endswith(".pt"):
                    pt_to_csv(p, outdir)
                elif f.endswith(".json"):
                    json_to_csv(p, outdir)
            except Exception as e:
                print("FAILED", p, e, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
