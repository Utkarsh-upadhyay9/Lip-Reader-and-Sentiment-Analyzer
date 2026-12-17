"""Score a checkpoint on every test sentence (held-out speakers s1, s2, s20, s22) with greedy and grammar decoding.

Usage: python training/evaluate_grid.py --data <data dir> --ckpt <run>/best.pt --out demo/model/metrics.json
"""
import argparse
import json
import os

import numpy as np
import torch

from grammar import decode as grammar_decode
from metrics import cer, wer
from vsr_model import LipReader, count_params, greedy_decode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = LipReader()
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    frames = np.load(os.path.join(a.data, "frames.npy"), mmap_mode="r")
    index = json.load(open(os.path.join(a.data, "index.json")))
    test = [(k, it) for k, it in enumerate(index) if it["split"] == "test"]
    train_spk = sorted({it["id"].split("/")[0] for it in index if it["split"] == "train"}, key=lambda s: int(s[1:]))

    rows = []
    with torch.no_grad():
        for i in range(0, len(test), 64):
            chunk = test[i : i + 64]
            x = torch.from_numpy(np.stack([frames[k] for k, _ in chunk]).astype(np.float32) / 255).unsqueeze(1)
            lp = model(x.to(dev)).float().cpu()
            g = greedy_decode(lp)
            for j, (k, it) in enumerate(chunk):
                rows.append((it["id"].split("/")[0], it["text"], g[j], grammar_decode(lp[:, j].numpy())[0]))

    def score(rs):
        refs = [r[1] for r in rs]
        return {"greedy": {"wer": wer(refs, [r[2] for r in rs]), "cer": cer(refs, [r[2] for r in rs])},
                "grammar": {"wer": wer(refs, [r[3] for r in rs]), "cer": cer(refs, [r[3] for r in rs])}}

    out = score(rows)
    # per-slot accuracy of the decoded sentence, and a guessing baseline: the most common training word in each slot
    hyp = [r[3].split() for r in rows]
    ref = [r[1].split() for r in rows]
    out["per_slot"] = [sum(h[i] == r[i] for h, r in zip(hyp, ref)) / len(rows) for i in range(6)]
    common = [max(set(c), key=c.count) for c in zip(*(it["text"].split() for it in index if it["split"] == "train"))]
    out["guess_wer"] = wer([r[1] for r in rows], [" ".join(common)] * len(rows))
    out["per_speaker"] = []
    for spk in sorted({r[0] for r in rows}, key=lambda s: int(s[1:])):
        rs = [r for r in rows if r[0] == spk]
        s = score(rs)["grammar"]
        out["per_speaker"].append({"speaker": spk, "n": len(rs), "wer": s["wer"], "cer": s["cer"]})
    out.update({"n_test": len(rows), "train_speakers": train_spk, "n_train": len(index) - len(rows),
                "params": count_params(model), "epochs": ck.get("epoch")})
    out["examples"] = [{"ref": r[1], "greedy": r[2], "grammar": r[3]} for r in rows[::400]]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("greedy", "grammar", "per_speaker", "n_test", "epochs")}, indent=1))
    print(len(train_spk), "training speakers:", " ".join(train_spk))


if __name__ == "__main__":
    main()
