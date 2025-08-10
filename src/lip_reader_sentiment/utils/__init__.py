"""
Utility functions and helpers

Lightweight mode: If OpenCV (cv2) is not installed, video-related utilities are
silently skipped so that model-only scripts (e.g., parameter counting) can run
in a minimal environment.
"""

from .logger import get_logger, setup_logging
from .text_utils import preprocess_text, decode_predictions, encode_text

# Attempt to import video utilities; ignore if cv2 stack missing
try:
    from .video_utils import extract_frames, resize_frame, normalize_frame
except Exception:  # Broad except acceptable for optional dependency pattern
    extract_frames = resize_frame = normalize_frame = None

from .config_utils import load_config, save_config, merge_configs

# Metrics (new)
from .metrics import compute_wer, compute_cer  # noqa: E402

__all__ = [
    "get_logger",
    "setup_logging", 
    "preprocess_text",
    "decode_predictions",
    "encode_text",
    "extract_frames",
    "resize_frame", 
    "normalize_frame",
    "load_config",
    "save_config",
    "merge_configs",
    "compute_wer",
    "compute_cer"
]
