"""
Text processing utilities
"""

import re
import string
from typing import List, Dict, Any, Optional
import unicodedata


def preprocess_text(text: str) -> str:
    """
    Clean and preprocess text for analysis
    
    Args:
        text: Raw input text
        
    Returns:
        Cleaned and preprocessed text
    """
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:\-\'"]', '', text)
    
    # Remove multiple punctuation
    text = re.sub(r'[.,!?;:]{2,}', lambda m: m.group()[0], text)
    
    # Strip whitespace
    text = text.strip()
    
    return text


def normalize_text(text: str) -> str:
    """
    Normalize text by removing accents and special characters
    
    Args:
        text: Input text
        
    Returns:
        Normalized text
    """
    # Remove accents
    text = unicodedata.normalize('NFD', text)
    text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')
    
    # Convert to ASCII if possible
    try:
        text = text.encode('ascii', 'ignore').decode('ascii')
    except:
        pass
    
    return text


def tokenize_text(text: str, method: str = "simple") -> List[str]:
    """
    Tokenize text into words or characters
    
    Args:
        text: Input text
        method: Tokenization method ("simple", "character", "subword")
        
    Returns:
        List of tokens
    """
    if method == "simple":
        # Simple word tokenization
        tokens = text.split()
        return [token.strip(string.punctuation) for token in tokens if token.strip()]
    
    elif method == "character":
        # Character-level tokenization
        return list(text.replace(' ', '_'))  # Replace spaces with special character
    
    elif method == "subword":
        # Simple subword tokenization (basic implementation)
        words = text.split()
        tokens = []
        for word in words:
            if len(word) > 6:  # Break long words into subwords
                for i in range(0, len(word), 3):
                    tokens.append(word[i:i+3])
            else:
                tokens.append(word)
        return tokens
    
    else:
        raise ValueError(f"Unknown tokenization method: {method}")


def decode_predictions(predictions: List[int], idx_to_char: Dict[int, str]) -> str:
    """
    Decode predicted indices to text
    
    Args:
        predictions: List of predicted character indices
        idx_to_char: Mapping from indices to characters
        
    Returns:
        Decoded text string
    """
    text = ""
    
    for idx in predictions:
        if idx in idx_to_char:
            char = idx_to_char[idx]
            
            # Stop at end token
            if char == '<EOS>':
                break
            
            # Skip special tokens except space
            if char not in ['<PAD>', '<UNK>', '<SOS>']:
                text += char
    
    # Clean up the text
    text = text.replace('_', ' ')  # Replace space placeholder
    text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
    text = text.strip()
    
    return text


def encode_text(text: str, char_to_idx: Dict[str, int], max_length: int = 50) -> List[int]:
    """
    Encode text to list of character indices
    
    Args:
        text: Input text
        char_to_idx: Mapping from characters to indices
        max_length: Maximum sequence length
        
    Returns:
        List of character indices
    """
    # Add start and end tokens
    text = '<SOS>' + text.lower() + '<EOS>'
    
    # Convert to indices
    indices = []
    for char in text:
        if char in char_to_idx:
            indices.append(char_to_idx[char])
        else:
            indices.append(char_to_idx.get('<UNK>', 0))
    
    # Pad or truncate to max length
    if len(indices) < max_length:
        pad_idx = char_to_idx.get('<PAD>', 0)
        indices.extend([pad_idx] * (max_length - len(indices)))
    else:
        indices = indices[:max_length]
    
    return indices


def create_vocabulary(texts: List[str], vocab_size: int = 1000) -> Dict[str, int]:
    """
    Create vocabulary from list of texts
    
    Args:
        texts: List of text strings
        vocab_size: Maximum vocabulary size
        
    Returns:
        Character to index mapping
    """
    # Count character frequencies
    char_counts = {}
    
    for text in texts:
        for char in text.lower():
            char_counts[char] = char_counts.get(char, 0) + 1
    
    # Sort by frequency
    sorted_chars = sorted(char_counts.items(), key=lambda x: x[1], reverse=True)
    
    # Create vocabulary with special tokens
    special_tokens = ['<PAD>', '<UNK>', '<SOS>', '<EOS>']
    vocab = {token: idx for idx, token in enumerate(special_tokens)}
    
    # Add most frequent characters
    for char, count in sorted_chars:
        if len(vocab) >= vocab_size:
            break
        if char not in vocab:
            vocab[char] = len(vocab)
    
    return vocab


def extract_keywords(text: str, top_k: int = 10) -> List[str]:
    """
    Extract important keywords from text
    
    Args:
        text: Input text
        top_k: Number of top keywords to return
        
    Returns:
        List of important keywords
    """
    # Simple keyword extraction based on word frequency
    words = tokenize_text(text, method="simple")
    
    # Remove common stop words (basic list)
    stop_words = {
        'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
        'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these',
        'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
    }
    
    # Filter and count words
    word_counts = {}
    for word in words:
        word_lower = word.lower()
        if word_lower not in stop_words and len(word_lower) > 2:
            word_counts[word_lower] = word_counts.get(word_lower, 0) + 1
    
    # Sort by frequency and return top k
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    return [word for word, count in sorted_words[:top_k]]


def calculate_text_metrics(text: str) -> Dict[str, Any]:
    """
    Calculate various text metrics
    
    Args:
        text: Input text
        
    Returns:
        Dictionary of text metrics
    """
    if not text:
        return {
            "character_count": 0,
            "word_count": 0,
            "sentence_count": 0,
            "avg_word_length": 0.0,
            "avg_sentence_length": 0.0
        }
    
    # Basic counts
    char_count = len(text)
    words = tokenize_text(text, method="simple")
    word_count = len(words)
    
    # Sentence count (simple approximation)
    sentence_count = max(1, len(re.split(r'[.!?]+', text)))
    
    # Average lengths
    avg_word_length = sum(len(word) for word in words) / max(1, word_count)
    avg_sentence_length = word_count / max(1, sentence_count)
    
    return {
        "character_count": char_count,
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": avg_word_length,
        "avg_sentence_length": avg_sentence_length
    }


def clean_speech_text(text: str) -> str:
    """
    Clean text that comes from speech recognition
    
    Args:
        text: Raw speech-to-text output
        
    Returns:
        Cleaned text
    """
    # Remove filler words common in speech
    filler_words = ['um', 'uh', 'er', 'ah', 'like', 'you know', 'well']
    
    for filler in filler_words:
        text = re.sub(r'\b' + re.escape(filler) + r'\b', '', text, flags=re.IGNORECASE)
    
    # Remove repeated words (common in speech)
    words = text.split()
    cleaned_words = []
    prev_word = None
    
    for word in words:
        if word.lower() != prev_word:
            cleaned_words.append(word)
        prev_word = word.lower()
    
    text = ' '.join(cleaned_words)
    
    # Standard preprocessing
    text = preprocess_text(text)
    
    return text


def detect_language(text: str) -> str:
    """
    Simple language detection (basic implementation)
    
    Args:
        text: Input text
        
    Returns:
        Detected language code
    """
    # Very basic language detection based on character patterns
    # In a real implementation, you'd use a proper language detection library
    
    if not text:
        return "unknown"
    
    # Count common English words
    english_words = {
        'the', 'and', 'a', 'to', 'of', 'in', 'is', 'it', 'you', 'that',
        'for', 'on', 'are', 'as', 'with', 'be', 'at', 'this', 'have', 'from'
    }
    
    words = tokenize_text(text.lower(), method="simple")
    english_count = sum(1 for word in words if word in english_words)
    english_ratio = english_count / max(1, len(words))
    
    if english_ratio > 0.1:  # If more than 10% are common English words
        return "en"
    else:
        return "unknown"
