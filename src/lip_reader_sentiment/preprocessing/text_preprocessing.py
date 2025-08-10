"""
Text preprocessing utilities for sentiment analysis
"""

import re
import string
from typing import List, Dict, Any, Optional
import logging

from ..utils.logger import get_logger
from ..utils.text_utils import preprocess_text, tokenize_text

logger = get_logger(__name__)


class TextPreprocessor:
    """
    Text preprocessing pipeline for sentiment analysis
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize text preprocessor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Processing parameters
        self.lowercase = self.config.get('lowercase', True)
        self.remove_punctuation = self.config.get('remove_punctuation', False)
        self.remove_stopwords = self.config.get('remove_stopwords', False)
        self.max_length = self.config.get('max_length', 512)
        
        # Load stopwords if needed
        if self.remove_stopwords:
            self.stopwords = self._load_stopwords()
        else:
            self.stopwords = set()
        
        logger.info("TextPreprocessor initialized")
    
    def _load_stopwords(self) -> set:
        """Load stopwords list"""
        # Basic English stopwords
        stopwords = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'i', 'me', 'my', 'myself', 'we', 'our',
            'ours', 'ourselves', 'you', 'your', 'yours', 'yourself', 'yourselves',
            'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself',
            'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves'
        }
        return stopwords
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for sentiment analysis
        
        Args:
            text: Raw input text
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        try:
            # Start with basic preprocessing
            processed = preprocess_text(text)
            
            # Apply additional preprocessing
            if self.lowercase:
                processed = processed.lower()
            
            if self.remove_punctuation:
                processed = processed.translate(str.maketrans('', '', string.punctuation))
            
            if self.remove_stopwords:
                words = processed.split()
                words = [word for word in words if word.lower() not in self.stopwords]
                processed = ' '.join(words)
            
            # Truncate if too long
            if len(processed) > self.max_length:
                processed = processed[:self.max_length]
            
            return processed.strip()
            
        except Exception as e:
            logger.error(f"Error preprocessing text: {str(e)}")
            return text
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts
        
        Args:
            texts: List of raw texts
            
        Returns:
            List of preprocessed texts
        """
        return [self.preprocess_text(text) for text in texts]
    
    def extract_features(self, text: str) -> Dict[str, Any]:
        """
        Extract features from text for analysis
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of extracted features
        """
        features = {
            'length': len(text),
            'word_count': len(text.split()),
            'avg_word_length': 0.0,
            'punctuation_count': 0,
            'uppercase_count': 0,
            'sentiment_words': {'positive': 0, 'negative': 0}
        }
        
        try:
            words = text.split()
            
            if words:
                features['avg_word_length'] = sum(len(word) for word in words) / len(words)
            
            # Count punctuation
            features['punctuation_count'] = sum(1 for char in text if char in string.punctuation)
            
            # Count uppercase letters
            features['uppercase_count'] = sum(1 for char in text if char.isupper())
            
            # Basic sentiment word counting
            positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'love', 'like', 'happy', 'joy']
            negative_words = ['bad', 'terrible', 'awful', 'horrible', 'hate', 'dislike', 'sad', 'angry', 'disappointed', 'frustrated']
            
            text_lower = text.lower()
            features['sentiment_words']['positive'] = sum(1 for word in positive_words if word in text_lower)
            features['sentiment_words']['negative'] = sum(1 for word in negative_words if word in text_lower)
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features: {str(e)}")
            return features
