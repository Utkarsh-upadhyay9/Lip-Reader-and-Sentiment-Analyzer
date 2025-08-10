"""
Data augmentation techniques for training
"""

import cv2
import numpy as np
import random
from typing import List, Tuple, Dict, Any
import logging

from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataAugmentor:
    """
    Data augmentation for video and text data
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize data augmentor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Video augmentation parameters
        self.rotation_range = self.config.get('rotation_range', 10)
        self.brightness_range = self.config.get('brightness_range', 0.2)
        self.contrast_range = self.config.get('contrast_range', 0.2)
        self.noise_factor = self.config.get('noise_factor', 0.1)
        self.flip_probability = self.config.get('flip_probability', 0.1)
        
        # Text augmentation parameters
        self.synonym_probability = self.config.get('synonym_probability', 0.1)
        self.word_drop_probability = self.config.get('word_drop_probability', 0.05)
        
        logger.info("DataAugmentor initialized")
    
    def augment_video_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """
        Augment a video sequence
        
        Args:
            sequence: Input video sequence (T, H, W, C)
            
        Returns:
            Augmented sequence
        """
        try:
            augmented = sequence.copy()
            
            # Apply random transformations
            if random.random() < 0.7:  # 70% chance of augmentation
                
                # Rotation
                if random.random() < 0.3:
                    angle = random.uniform(-self.rotation_range, self.rotation_range)
                    augmented = self._rotate_sequence(augmented, angle)
                
                # Brightness adjustment
                if random.random() < 0.5:
                    factor = random.uniform(1 - self.brightness_range, 1 + self.brightness_range)
                    augmented = self._adjust_brightness(augmented, factor)
                
                # Contrast adjustment
                if random.random() < 0.5:
                    factor = random.uniform(1 - self.contrast_range, 1 + self.contrast_range)
                    augmented = self._adjust_contrast(augmented, factor)
                
                # Add noise
                if random.random() < 0.3:
                    augmented = self._add_noise(augmented)
                
                # Horizontal flip (rare for lip reading as it changes meaning)
                if random.random() < self.flip_probability:
                    augmented = self._flip_horizontal(augmented)
            
            return augmented
            
        except Exception as e:
            logger.error(f"Error augmenting video sequence: {str(e)}")
            return sequence
    
    def _rotate_sequence(self, sequence: np.ndarray, angle: float) -> np.ndarray:
        """Rotate all frames in sequence"""
        height, width = sequence.shape[1:3]
        center = (width // 2, height // 2)
        
        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        rotated_sequence = np.zeros_like(sequence)
        
        for i in range(sequence.shape[0]):
            if len(sequence.shape) == 4:  # Color
                rotated_sequence[i] = cv2.warpAffine(sequence[i], rotation_matrix, (width, height))
            else:  # Grayscale
                rotated_sequence[i] = cv2.warpAffine(sequence[i], rotation_matrix, (width, height))
        
        return rotated_sequence
    
    def _adjust_brightness(self, sequence: np.ndarray, factor: float) -> np.ndarray:
        """Adjust brightness of sequence"""
        adjusted = sequence.astype(np.float32) * factor
        adjusted = np.clip(adjusted, 0, 255)
        return adjusted.astype(sequence.dtype)
    
    def _adjust_contrast(self, sequence: np.ndarray, factor: float) -> np.ndarray:
        """Adjust contrast of sequence"""
        mean = np.mean(sequence)
        adjusted = (sequence.astype(np.float32) - mean) * factor + mean
        adjusted = np.clip(adjusted, 0, 255)
        return adjusted.astype(sequence.dtype)
    
    def _add_noise(self, sequence: np.ndarray) -> np.ndarray:
        """Add random noise to sequence"""
        noise = np.random.normal(0, self.noise_factor * 255, sequence.shape)
        noisy = sequence.astype(np.float32) + noise
        noisy = np.clip(noisy, 0, 255)
        return noisy.astype(sequence.dtype)
    
    def _flip_horizontal(self, sequence: np.ndarray) -> np.ndarray:
        """Flip sequence horizontally"""
        return np.flip(sequence, axis=2)  # Flip width dimension
    
    def augment_text(self, text: str) -> str:
        """
        Augment text data (simple techniques)
        
        Args:
            text: Input text
            
        Returns:
            Augmented text
        """
        try:
            words = text.split()
            
            if not words:
                return text
            
            # Word dropping
            if random.random() < self.word_drop_probability and len(words) > 2:
                drop_idx = random.randint(0, len(words) - 1)
                words = words[:drop_idx] + words[drop_idx + 1:]
            
            # Simple synonym replacement (basic implementation)
            if random.random() < self.synonym_probability:
                synonyms = {
                    'good': ['great', 'excellent', 'nice', 'fine'],
                    'bad': ['terrible', 'awful', 'poor', 'horrible'],
                    'big': ['large', 'huge', 'enormous', 'massive'],
                    'small': ['tiny', 'little', 'mini', 'compact'],
                    'happy': ['joyful', 'cheerful', 'glad', 'pleased'],
                    'sad': ['unhappy', 'depressed', 'sorrowful', 'melancholy']
                }
                
                for i, word in enumerate(words):
                    word_lower = word.lower()
                    if word_lower in synonyms and random.random() < 0.3:
                        replacement = random.choice(synonyms[word_lower])
                        # Preserve original case
                        if word.isupper():
                            replacement = replacement.upper()
                        elif word.istitle():
                            replacement = replacement.title()
                        words[i] = replacement
            
            return ' '.join(words)
            
        except Exception as e:
            logger.error(f"Error augmenting text: {str(e)}")
            return text
    
    def augment_batch(
        self, 
        video_sequences: List[np.ndarray], 
        texts: List[str]
    ) -> Tuple[List[np.ndarray], List[str]]:
        """
        Augment a batch of video sequences and texts
        
        Args:
            video_sequences: List of video sequences
            texts: List of corresponding texts
            
        Returns:
            Tuple of (augmented_sequences, augmented_texts)
        """
        augmented_videos = []
        augmented_texts = []
        
        for video, text in zip(video_sequences, texts):
            aug_video = self.augment_video_sequence(video)
            aug_text = self.augment_text(text)
            
            augmented_videos.append(aug_video)
            augmented_texts.append(aug_text)
        
        return augmented_videos, augmented_texts
    
    def create_augmented_dataset(
        self, 
        video_sequences: List[np.ndarray], 
        texts: List[str],
        augmentation_factor: int = 2
    ) -> Tuple[List[np.ndarray], List[str]]:
        """
        Create an augmented dataset with multiple variations
        
        Args:
            video_sequences: Original video sequences
            texts: Original texts
            augmentation_factor: Number of augmented versions per sample
            
        Returns:
            Tuple of (all_sequences, all_texts) including originals and augmented
        """
        all_sequences = video_sequences.copy()
        all_texts = texts.copy()
        
        for _ in range(augmentation_factor):
            aug_videos, aug_texts = self.augment_batch(video_sequences, texts)
            all_sequences.extend(aug_videos)
            all_texts.extend(aug_texts)
        
        logger.info(f"Created augmented dataset: {len(all_sequences)} samples from {len(video_sequences)} originals")
        
        return all_sequences, all_texts
