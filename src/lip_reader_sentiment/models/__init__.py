"""Lip-reading models of the original pipeline (untrained; the trained GRID model is in training/)."""
from .lip_reading_model import LipReadingCNN_LSTM
from .large_lip_reading_model import LargeLipReadingModel, get_large_model_config

__all__ = ["LipReadingCNN_LSTM", "LargeLipReadingModel", "get_large_model_config"]
