"""Export a trained checkpoint to ONNX for the in-browser demo, and check it matches PyTorch.

Usage: python training/export_onnx.py --ckpt <run>/best.pt --out demo/model/lipreader.onnx
Input  "frames": (1, 1, 75, 48, 96) float32 in [0, 1].  Output "log_probs": (75, 1, 28).
"""
import argparse
import os

import numpy as np
import onnxruntime as ort
import torch

from vsr_model import LipReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    m = LipReader()
    m.load_state_dict(ck["model"])
    m.eval()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    x = torch.rand(1, 1, 75, 48, 96)
    torch.onnx.export(m, (x,), a.out, input_names=["frames"], output_names=["log_probs"], opset_version=17,
                      dynamo=False)
    with torch.no_grad():
        ref = m(x).numpy()
    got = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"]).run(None, {"frames": x.numpy()})[0]
    print(f"exported {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB), epoch {ck.get('epoch')}, "
          f"test WER {ck.get('wer', float('nan')):.2%}; max diff vs PyTorch {np.abs(ref - got).max():.2e}")


if __name__ == "__main__":
    main()
