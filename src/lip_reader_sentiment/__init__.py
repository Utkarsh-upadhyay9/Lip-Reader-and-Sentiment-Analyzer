"""
Lip Reader and Sentiment Analyzer Package

Lightweight import: This package attempts to import the full runtime stack (which
includes OpenCV and other heavy CV/NLP deps). For lightweight utilities like
model size inspection where those deps may not be installed, imports are wrapped
in a safe try/except so that model submodules (e.g. lip_reader_sentiment.models)
can still be imported without raising ModuleNotFoundError (e.g. for cv2).
"""

__version__ = "0.1.0"
__author__ = "Utkarsh Upadhyay"
__email__ = "utkars95@gmail.com"

# Safe / lazy imports so that parameter counting scripts can run without cv2
LipReaderSentimentAnalyzer = None
VideoProcessor = None
LipReader = None
SentimentAnalyzer = None

try:
    from .core import LipReaderSentimentAnalyzer  # noqa: E402
    from .video_processor import VideoProcessor  # noqa: E402
    from .lip_reader import LipReader  # noqa: E402
    from .sentiment_analyzer import SentimentAnalyzer  # noqa: E402
except Exception:  # Broad except intentional for optional lightweight usage
    # Minimal environment (e.g. missing cv2); model-only imports will still work
    pass

__all__ = [
    "LipReaderSentimentAnalyzer",
    "VideoProcessor",
    "LipReader",
    "SentimentAnalyzer"
]
