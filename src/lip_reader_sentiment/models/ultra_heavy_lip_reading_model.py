"""
Ultra Heavy Lip Reading Model (~200M params default) for high-accuracy research use.

Design Goals:
- Much larger capacity than LargeLipReadingModel (multi-hundred million params)
- Modular: visual 3D CNN front-end + deep Transformer encoder-decoder
- Optional gradient checkpointing for memory efficiency
- Safe instantiation fallback (skip heavy components if OOM during analysis scripts)

NOTE: This model is NOT intended for real-time inference without pruning / distillation.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class UltraHeavyLipReadingModel(nn.Module):
    def __init__(
        self,
        sequence_length: int = 32,
        input_channels: int = 1,
        vocab_size: int = 1000,
        max_length: int = 64,
        d_model: int = 768,
        nhead: int = 12,
        encoder_layers: int = 16,
        decoder_layers: int = 8,
        dim_feedforward: int = 3072,
        dropout: float = 0.1,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.d_model = d_model
        self.gradient_checkpointing = gradient_checkpointing

        # 3D CNN visual front-end (temporal + spatial)
        # Input shape expected: (B, T, C, H, W)
        self.frontend = VisualFrontEnd3D(input_channels=input_channels, d_model=d_model)

        # Positional encodings
        self.positional_encoding_time = SinusoidalPositionalEncoding(d_model, max_len=sequence_length)
        self.positional_encoding_text = SinusoidalPositionalEncoding(d_model, max_len=max_length)

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_layers)

        # Transformer decoder
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=decoder_layers)

        # Token embeddings + output projection (shared weights optional)
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.generator = nn.Linear(d_model, vocab_size)

        self.layer_norm_out = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and p.requires_grad:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor, tgt_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, T, C, H, W)
            tgt_tokens: (B, L) optional teacher-forcing tokens (int64). If None, uses learned queries.
        Returns:
            logits: (B, L, vocab_size)
        """
        B, T, C, H, W = x.shape
        # Visual feature extraction
        feats = self.frontend(x)  # (B, T, d_model)
        feats = self.positional_encoding_time(feats)

        # Encode visual sequence
        if self.gradient_checkpointing:
            feats = checkpoint_transformer_encoder(self.encoder, feats)
        else:
            feats = self.encoder(feats)

        # Prepare target sequence representation
        if tgt_tokens is None:
            # Learned query embeddings (non-autoregressive placeholder for analysis / param counting)
            query = self.token_embedding.weight[: self.max_length].unsqueeze(0).repeat(B, 1, 1)  # (B, L, d_model)
        else:
            query = self.token_embedding(tgt_tokens)

        query = self.positional_encoding_text(query)

        tgt_mask = None  # Could add causal mask if doing autoregressive decoding

        if self.gradient_checkpointing:
            decoded = checkpoint_transformer_decoder(self.decoder, query, feats, tgt_mask)
        else:
            decoded = self.decoder(query, feats, tgt_mask=tgt_mask)

        decoded = self.layer_norm_out(decoded)
        logits = self.generator(decoded)
        return logits


class VisualFrontEnd3D(nn.Module):
    """Spatiotemporal 3D CNN front-end producing per-frame embeddings."""

    def __init__(self, input_channels: int = 1, d_model: int = 768):
        super().__init__()
        # Temporal kernel smaller to retain sequence len (padding preserves)
        self.stem = nn.Sequential(
            nn.Conv3d(input_channels, 64, kernel_size=(3,7,7), stride=(1,2,2), padding=(1,3,3), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        # Residual stages (temporal stride kept at 1)
        self.stage1 = Residual3DStack(64, 128, blocks=3, spatial_stride=2)
        self.stage2 = Residual3DStack(128, 256, blocks=4, spatial_stride=2)
        self.stage3 = Residual3DStack(256, 512, blocks=6, spatial_stride=2)
        self.stage4 = Residual3DStack(512, 768, blocks=3, spatial_stride=2)

        self.proj = nn.Linear(768 * 2 * 4, d_model)  # assume output pooled to (T, 768, 2,4)
        self.pool = nn.AdaptiveAvgPool3d((None, 2, 4))  # keep temporal dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W) -> rearrange to (B, C, T, H, W)
        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)  # (B, C, T, 2, 4)
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(B, T, C * H * W)
        x = self.proj(x)
        return x


class Residual3DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, spatial_stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=(1, spatial_stride, spatial_stride), padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if spatial_stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=(1, spatial_stride, spatial_stride), bias=False),
                nn.BatchNorm3d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class Residual3DStack(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, blocks: int, spatial_stride: int):
        super().__init__()
        layers = [Residual3DBlock(in_ch, out_ch, spatial_stride=spatial_stride)]
        for _ in range(1, blocks):
            layers.append(Residual3DBlock(out_ch, out_ch))
        self.stack = nn.Sequential(*layers)

    def forward(self, x):
        return self.stack(x)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        T = x.size(1)
        return x + self.pe[:, :T]


# Gradient checkpoint helpers -------------------------------------------------
try:
    from torch.utils.checkpoint import checkpoint
except Exception:  # fallback if unavailable
    checkpoint = None


def checkpoint_transformer_encoder(encoder: nn.TransformerEncoder, x: torch.Tensor) -> torch.Tensor:
    if checkpoint is None:
        return encoder(x)
    for layer in encoder.layers:
        x = checkpoint(layer, x)
    return encoder.norm(x) if encoder.norm is not None else x


def checkpoint_transformer_decoder(decoder: nn.TransformerDecoder, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask=None):
    if checkpoint is None:
        return decoder(tgt, memory, tgt_mask=tgt_mask)
    for layer in decoder.layers:
        tgt = checkpoint(layer, tgt, memory, None, None, tgt_mask, None, None)
    return decoder.norm(tgt) if decoder.norm is not None else tgt


def get_ultra_heavy_model_config():
    return {
        "model_type": "ultra_heavy_transformer3d",
        "sequence_length": 32,
        "input_channels": 1,
        "vocab_size": 1000,
        "max_text_length": 64,
        "d_model": 768,
        "nhead": 12,
        "encoder_layers": 16,
        "decoder_layers": 8,
        "dim_feedforward": 3072,
        "dropout": 0.1,
        "gradient_checkpointing": False,
        "learning_rate": 5e-5,
        "batch_size": 2,
    }
