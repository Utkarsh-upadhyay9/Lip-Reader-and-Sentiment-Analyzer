"""Sentence-level lip reader: spatiotemporal CNN front end, Transformer encoder, CTC over characters.

The first layer is a 3D convolution over 5 frames x 5 x 5 pixels. It is written as a 2D convolution whose 5
input channels are 5 neighbouring frames, the same operation, because Conv3d is slow on Apple GPUs (MPS).

Input:  (B, 1, T, 48, 96) grayscale mouth crops, T frames at 25 fps, values in [0, 1].
Output: (T, B, 28) log-probabilities over blank, space and a-z.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = ["_", " "] + [chr(c) for c in range(ord("a"), ord("z") + 1)]  # index 0 is the CTC blank
CHAR2ID = {c: i for i, c in enumerate(VOCAB)}
MEAN, STD = 0.554, 0.108  # grayscale mouth-crop statistics, measured on 400 GRID training clips


def encode(text):
    return [CHAR2ID[c] for c in text.lower() if c in CHAR2ID and c != "_"]


def greedy_decode(log_probs):
    """log_probs (T, B, V) -> list of strings: best path, repeats merged, blanks dropped."""
    best = log_probs.argmax(-1).transpose(0, 1).tolist()
    out = []
    for seq in best:
        prev, chars = 0, []
        for k in seq:
            if k != prev and k != 0:
                chars.append(VOCAB[k])
            prev = k
        out.append(" ".join("".join(chars).split()))
    return out


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):  # (B, T, d)
        return x + self.pe[: x.size(1)]


class LipReader(nn.Module):
    def __init__(self, d_model=256, layers=4, heads=4, ff=1024, dropout=0.2):
        super().__init__()

        self.stem = nn.Sequential(  # 3D conv, 5 frames x 5 x 5, stride 2 in space: 48x96 -> 24x48
            nn.Conv2d(5, 32, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.front = nn.Sequential(block(32, 64), block(64, 96), block(96, 128), nn.Dropout2d(0.1))  # -> 3x6
        self.proj = nn.Sequential(nn.Linear(128 * 3 * 6, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.pos = PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, len(VOCAB))

    def forward(self, x, pad_mask=None):
        x = (x - MEAN) / STD
        b, _, t, h, w = x.shape
        xp = F.pad(x[:, 0], (0, 0, 0, 0, 2, 2))                     # (B, T+4, H, W)
        st = torch.stack([xp[:, k : k + t] for k in range(5)], 2)  # (B, T, 5, H, W): frames t-2 .. t+2
        f = self.front(self.stem(st.reshape(b * t, 5, h, w)))  # (B*T, 128, 3, 6)
        f = f.reshape(b, t, -1)
        z = self.encoder(self.pos(self.proj(f)), src_key_padding_mask=pad_mask)
        return self.head(z).log_softmax(-1).transpose(0, 1)  # (T, B, V)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
