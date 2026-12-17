"""
Text processing utilities
"""

import re
import string
from typing import List, Dict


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

