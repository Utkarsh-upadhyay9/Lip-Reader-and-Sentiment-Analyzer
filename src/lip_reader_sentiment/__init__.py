"""
Lip Reader and Sentiment Analyzer Package
"""

__version__ = "0.1.0"
__author__ = "Utkarsh Upadhyay"
__email__ = "utkars95@gmail.com"

from .core import LipReaderSentimentAnalyzer
from .video_processor import VideoProcessor
from .lip_reader import LipReader
from .sentiment_analyzer import SentimentAnalyzer

__all__ = [
    "LipReaderSentimentAnalyzer",
    "VideoProcessor", 
    "LipReader",
    "SentimentAnalyzer"
]
