import time

import torch

import train_lib as tl


def main():
    pack = tl.load_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    t0 = time.time()
    model, info = tl.train_model("CAST-Net", 0, pack, device, epochs=2)
    print("trained", info, f"{time.time()-t0:.0f}s")
    preds, w = tl.predict(model, "CAST-Net", pack, "test", device)
    m = tl.metrics(preds, w)
    print("test metrics:", m)
    cm = tl.congested_mask(w)
    print("congested windows:", cm.sum())
    print("congested metrics:", tl.metrics(preds, w, cm))


if __name__ == "__main__":
    main()
