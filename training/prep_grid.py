"""Pack the GRID mouth crops into one memory-mapped array for training.

Input (all in --src, from huggingface.co/datasets/luomingshuang/grid_lip_160_80 and .../GRID_text):
        lip.zip (the GRID_LIP_160x80_TXT.zip.00-.04 parts joined: one jpg per frame,
                 lip/<spk>/video/mpg_6000/<utt>/<n>.jpg)
        GRID_text_alignments.zip (official GRID word alignments, alignments/<spk>/<utt>.align)
        unseen_train.txt / unseen_val.txt (unseen-speaker split: s1, s2, s20, s22 held out)
Output: frames.npy (N, T, H, W) uint8 grayscale, T=75, H=48, W=96
        index.json  [{"id": "s14/lwwy5n", "split": "train", "text": "lay white with y five now", "n": 75}, ...]

Usage: python training/prep_grid.py --src <dir with the four inputs> --out <data dir>
"""
import argparse
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

T, H, W = 75, 48, 96


def read_alignments(path):
    texts = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".align") or "__MACOSX" in name:
                continue
            spk = name.split("/")[-2]
            utt = os.path.splitext(os.path.basename(name))[0]
            words = [ln.split()[2] for ln in z.read(name).decode().splitlines() if len(ln.split()) == 3]
            words = [w for w in words if w not in ("sil", "sp")]
            texts.setdefault(utt, {})[spk] = " ".join(words)
    return texts


_Z = None


def _open(zpath):
    global _Z
    _Z = zipfile.ZipFile(zpath)  # once per worker: the zip holds 2.5M entries, so its directory is slow to read


def load_clip(members):
    out = np.zeros((T, H, W), np.uint8)
    frames = sorted(members, key=lambda m: int(os.path.splitext(os.path.basename(m))[0]))
    n = 0
    for i, m in enumerate(frames[:T]):
        img = cv2.imdecode(np.frombuffer(_Z.read(m), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        out[i] = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        n = i + 1
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    split = {}
    for name, tag in (("unseen_train.txt", "train"), ("unseen_val.txt", "test")):
        for ln in open(os.path.join(a.src, name)):
            p = ln.strip().split("/")
            if len(p) >= 4:
                split[f"{p[0]}/{p[3]}"] = tag

    aligns = read_alignments(os.path.join(a.src, "GRID_text_alignments.zip"))

    zpath = os.path.join(a.src, "lip.zip")
    clips = {}
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if m.endswith(".jpg"):
                p = m.split("/")  # lip/s25/video/mpg_6000/srie8p/39.jpg
                clips.setdefault(f"{p[1]}/{p[4]}", []).append(m)

    items = []
    for cid in sorted(clips):
        spk, utt = cid.split("/")
        txt = aligns.get(utt, {})
        text = txt.get(spk) or (next(iter(txt.values())) if len(txt) == 1 else None)
        if cid in split and text:
            items.append((cid, text))
    print(f"{len(clips)} clips in the zip, {len(items)} with a split entry and a transcript", flush=True)

    arr = np.lib.format.open_memmap(os.path.join(a.out, "frames.npy"), mode="w+", dtype=np.uint8, shape=(len(items), T, H, W))
    index = []
    jobs = (clips[cid] for cid, _ in items)
    with ProcessPoolExecutor(a.workers, initializer=_open, initargs=(zpath,)) as ex:
        for k, ((cid, text), (clip, n)) in enumerate(zip(items, ex.map(load_clip, jobs, chunksize=32))):
            arr[k] = clip
            index.append({"id": cid, "split": split[cid], "text": text, "n": n})
            if k % 2000 == 0:
                print(f"{k}/{len(items)}", flush=True)
    arr.flush()
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"))
    tr = sum(1 for x in index if x["split"] == "train")
    print(f"done: {tr} train, {len(index) - tr} test, frames.npy {arr.nbytes / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
