"""Lip Reading Dataset handling large-scale datasets (e.g., LRS2/LRS3) with lazy video decoding."""
from __future__ import annotations
import torch
from torch.utils.data import Dataset
from pathlib import Path
import random
import json
import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional


class LipReadingDataset(Dataset):
    """
    Generic lip reading dataset supporting a manifest file listing samples.
    Manifest format (JSONL): each line is a JSON object with keys:
      {
        "video_path": "relative/or/absolute/path.mp4",
        "text": "spoken transcription",
        "speaker_id": "optional speaker",
        "language": "en"
      }
    Pre-computed alignments or phonemes can be added later.
    """
    def __init__(
        self,
        manifest_path: str | Path,
        config: Dict[str, Any],
        max_samples: Optional[int] = None,
        shuffle: bool = False,
        preload_metadata: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.config = config
        self.video_cfg = config['video']
        self.model_cfg = config['lip_reader']
        self.sequence_length = self.model_cfg['sequence_length']
        self.target_size = tuple(self.video_cfg['lip_size'][::-1])  # (H,W)

        # Load manifest lines
        with open(self.manifest_path, 'r', encoding='utf-8') as f:
            lines = f.read().strip().splitlines()
        if max_samples:
            lines = lines[:max_samples]
        if shuffle:
            random.shuffle(lines)

        self.entries: List[Dict[str, Any]] = [json.loads(l) for l in lines]
        self.vocab_size = self.model_cfg['vocab_size']

    def __len__(self):
        return len(self.entries)

    def _load_video(self, path: Path) -> List[np.ndarray]:
        cap = cv2.VideoCapture(str(path))
        frames = []
        if not cap.isOpened():
            return frames
        fps_target = self.video_cfg['target_fps']
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or fps_target
        frame_interval = max(int(round(orig_fps / fps_target)), 1)
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_interval == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = cv2.resize(frame, (self.target_size[1], self.target_size[0]))
                frames.append(frame)
            idx += 1
        cap.release()
        return frames

    def _extract_lip_region(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        # Placeholder: currently returns full frame. Real implementation would detect face & crop lips.
        return frames

    def _sample_sequence(self, frames: List[np.ndarray]) -> np.ndarray:
        if len(frames) >= self.sequence_length:
            start = 0 if len(frames) == self.sequence_length else random.randint(0, len(frames)-self.sequence_length)
            seq = frames[start:start+self.sequence_length]
        else:
            # Pad by repeating last frame
            seq = frames + [frames[-1]] * (self.sequence_length - len(frames)) if frames else [np.zeros(self.target_size, dtype=np.uint8)] * self.sequence_length
        arr = np.stack(seq, axis=0)  # (T,H,W)
        return arr

    def _text_to_tokens(self, text: str) -> List[int]:
        # Simple charset mapping a-z + space
        text = text.lower()
        charset = " abcdefghijklmnopqrstuvwxyz'"
        token_ids = [charset.index(c) if c in charset else 0 for c in text[:self.model_cfg['max_text_length']]]
        # Pad
        while len(token_ids) < self.model_cfg['max_text_length']:
            token_ids.append(0)
        return token_ids

    def __getitem__(self, idx):
        entry = self.entries[idx]
        video_path = Path(entry['video_path'])
        if not video_path.is_absolute():
            video_path = self.manifest_path.parent / video_path

        frames = self._load_video(video_path)
        if not frames:
            # Return empty sample placeholder
            sequence = np.zeros((self.sequence_length, *self.target_size), dtype=np.uint8)
        else:
            lips = self._extract_lip_region(frames)
            sequence = self._sample_sequence(lips)

        tokens = self._text_to_tokens(entry.get('text', ''))

        # Convert to tensors
        sequence_tensor = torch.from_numpy(sequence).unsqueeze(1).float() / 255.0  # (T,1,H,W)
        target_tensor = torch.tensor(tokens, dtype=torch.long)

        return sequence_tensor, target_tensor


def collate_fn(batch):
    sequences, targets = zip(*batch)
    sequences = torch.stack(sequences, dim=0)  # (B,T,1,H,W)
    targets = torch.stack(targets, dim=0)      # (B,L)
    return sequences, targets
