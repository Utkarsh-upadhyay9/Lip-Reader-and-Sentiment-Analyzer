"""Train the lip reader on GRID (unseen-speaker split) and keep the checkpoint with the lowest test WER.

Usage: python training/train_grid.py --data <dir with frames.npy and index.json> --out <run dir> [--epochs 40]
Writes <run dir>/best.pt, <run dir>/metrics.json (per epoch) and <run dir>/train.log.
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from vsr_model import LipReader, count_params, encode, greedy_decode
from metrics import cer, wer


class Grid(torch.utils.data.Dataset):
    def __init__(self, path, items, train):
        self.path, self.items, self.train, self._frames = path, items, train, None

    @property
    def frames(self):  # opened inside each worker, so the 11 GB array is never pickled
        if self._frames is None:
            self._frames = np.load(self.path, mmap_mode="r")
        return self._frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        k, it = self.items[i]
        x = np.asarray(self.frames[k], dtype=np.float32) / 255.0  # (T, H, W)
        n = max(it["n"], 1)
        if self.train:
            if random.random() < 0.5:
                x = x[:, :, ::-1]
            # one random scale, rotation and shift for the whole clip, so webcam crops that are framed a
            # little differently from GRID's still look familiar
            hh, ww = x.shape[1:]
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), random.uniform(-7, 7), random.uniform(0.85, 1.15))
            M[:, 2] += (random.uniform(-5, 5), random.uniform(-3, 3))
            x = np.stack([cv2.warpAffine(f, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE) for f in x])
            x = x * random.uniform(0.8, 1.2) + random.uniform(-0.08, 0.08)  # brightness and contrast
            if random.random() < 0.5:  # mask a short run of frames
                L = random.randint(1, 6)
                s = random.randint(0, max(0, n - L))
                x[s : s + L] = x[:n].mean(0)
        x = np.clip(x, 0, 1)
        y = encode(it["text"])
        return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0), torch.tensor(y), n, it["text"]


def collate(batch):
    xs, ys, ns, texts = zip(*batch)
    return torch.stack(xs), ys, torch.tensor(ns), list(texts)


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    refs, hyps = [], []
    for x, _, n, texts in loader:
        lp = model(x.to(dev)).float().cpu()
        hyps += greedy_decode(lp)
        refs += texts
    model.train()
    return wer(refs, hyps), cer(refs, hyps), list(zip(refs, hyps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="use only this many training clips (smoke test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0), np.random.seed(0), torch.manual_seed(0)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fpath = os.path.join(a.data, "frames.npy")
    index = json.load(open(os.path.join(a.data, "index.json")))
    tr = [(k, it) for k, it in enumerate(index) if it["split"] == "train"]
    te = [(k, it) for k, it in enumerate(index) if it["split"] == "test"]
    if a.limit:
        tr, te = tr[: a.limit], te[: max(64, a.limit // 8)]

    dl = torch.utils.data.DataLoader(Grid(fpath, tr, True), a.batch, shuffle=True, num_workers=a.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    tl = torch.utils.data.DataLoader(Grid(fpath, te, False), 64, num_workers=a.workers, collate_fn=collate)

    model = LipReader().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.08)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n"), log.flush()

    say(f"device {dev}, params {count_params(model):,}, train {len(tr)}, test {len(te)} (speakers s1 s2 s20 s22), "
        f"{len(dl)} steps/epoch")
    best, hist = 1e9, []
    for ep in range(1, a.epochs + 1):
        t0, tot = time.time(), 0.0
        for i, (x, ys, n, _) in enumerate(dl):
            lp = model(x.to(dev))  # (T, B, V)
            T = lp.size(0)
            loss = ctc(lp.float().cpu(), torch.cat(ys), torch.full((len(ys),), T, dtype=torch.long),
                       torch.tensor([len(y) for y in ys]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(), sched.step()
            tot += loss.item()
            if i % 100 == 0:
                say(f"ep {ep} step {i}/{len(dl)} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e}")
        w, c, pairs = evaluate(model, tl, dev)
        hist.append({"epoch": ep, "loss": tot / len(dl), "wer": w, "cer": c, "secs": round(time.time() - t0)})
        json.dump(hist, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
        say(f"== ep {ep} loss {tot / len(dl):.3f} test WER {w:.2%} CER {c:.2%} ({time.time() - t0:.0f}s); "
            f"e.g. '{pairs[0][0]}' -> '{pairs[0][1]}'")
        if w < best:
            best = w
            torch.save({"model": model.state_dict(), "epoch": ep, "wer": w, "cer": c}, os.path.join(a.out, "best.pt"))
            say(f"   saved best.pt (WER {w:.2%})")


if __name__ == "__main__":
    main()
