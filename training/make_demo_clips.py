"""Pick test clips for the demo from the held-out speakers, at random with a fixed seed (not hand-picked).

For each clip it writes two sprite sheets of the 75 frames, 15 across and 5 down:
  <id>.png  the exact model input, 96x48 grayscale per frame, lossless
  <id>.jpg  the colour mouth crop, 160x80 per frame, for display
and clips.json with the id, speaker and reference transcript.

Usage: python training/make_demo_clips.py --data <dir with frames.npy, index.json> --zip <lip.zip> --out demo/clips
"""
import argparse
import json
import os
import random
import zipfile

import cv2
import numpy as np

COLS, ROWS = 15, 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-speaker", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frames = np.load(os.path.join(a.data, "frames.npy"), mmap_mode="r")
    index = json.load(open(os.path.join(a.data, "index.json")))
    rng = random.Random(7)
    by_spk = {}
    for k, it in enumerate(index):
        if it["split"] == "test":
            by_spk.setdefault(it["id"].split("/")[0], []).append(k)
    z = zipfile.ZipFile(a.zip)
    out = []
    for spk in sorted(by_spk, key=lambda s: int(s[1:])):
        for k in rng.sample(by_spk[spk], a.per_speaker):
            it = index[k]
            spk, utt = it["id"].split("/")
            name = f"{spk}_{utt}"
            g = frames[k]  # (75, 48, 96)
            sheet = g.reshape(ROWS, COLS, 48, 96).transpose(0, 2, 1, 3).reshape(ROWS * 48, COLS * 96)
            cv2.imwrite(os.path.join(a.out, name + ".png"), sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            col = np.zeros((ROWS * 80, COLS * 160, 3), np.uint8)
            for i in range(75):
                m = f"lip/{spk}/video/mpg_6000/{utt}/{i + 1}.jpg"
                try:
                    img = cv2.imdecode(np.frombuffer(z.read(m), np.uint8), cv2.IMREAD_COLOR)
                except KeyError:
                    continue
                r, c = divmod(i, COLS)
                col[r * 80:(r + 1) * 80, c * 160:(c + 1) * 160] = cv2.resize(img, (160, 80))
            cv2.imwrite(os.path.join(a.out, name + ".jpg"), col, [cv2.IMWRITE_JPEG_QUALITY, 72])
            out.append({"id": name, "speaker": spk, "text": it["text"]})
    json.dump(out, open(os.path.join(a.out, "clips.json"), "w"), indent=1)
    size = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out))
    print(f"{len(out)} clips, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
