"""
Lip reading model implementation using deep learning
"""

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import List, Dict, Any, Optional
import pickle
import os

from .models.lip_reading_model import LipReadingCNN_LSTM
from .models.large_lip_reading_model import LargeLipReadingModel, get_large_model_config
from .utils.logger import get_logger
from .utils.text_utils import decode_predictions, preprocess_text

logger = get_logger(__name__)


class LipReader:
    """
    Lip reading model for converting lip movement sequences to text
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the lip reader
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model parameters
        self.sequence_length = self.config.get('sequence_length', 16)
        self.vocab_size = self.config.get('vocab_size', 1000)
        self.max_text_length = self.config.get('max_text_length', 50)
        
        # Initialize model
        self.model = None
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.is_trained = False
        
        # Load model if path provided
        model_path = self.config.get('model_path')
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self._initialize_model()
        
        logger.info(f"LipReader initialized on device: {self.device}")
    
    def _initialize_model(self):
        """Initialize the lip reading model architecture"""
        try:
            # Model architecture parameters
            model_type = self.config.get('model_type', 'large_cnn_lstm')
            
            if model_type == 'large_cnn_lstm':
                # Use large model with 5M+ parameters
                self.model = LargeLipReadingModel(
                    sequence_length=self.sequence_length,
                    input_channels=self.config.get('input_channels', 1),
                    vocab_size=self.vocab_size,
                    max_length=self.max_text_length,
                    dropout=self.config.get('dropout', 0.3)
                )
                logger.info("Initialized Large CNN-LSTM model with 5M+ parameters")
                
            else:
                # Use smaller original model
                input_channels = self.config.get('input_channels', 1)
                cnn_features = self.config.get('cnn_features', 512)
                lstm_hidden = self.config.get('lstm_hidden', 256)
                lstm_layers = self.config.get('lstm_layers', 2)
                
                self.model = LipReadingCNN_LSTM(
                    sequence_length=self.sequence_length,
                    input_channels=input_channels,
                    cnn_features=cnn_features,
                    lstm_hidden=lstm_hidden,
                    lstm_layers=lstm_layers,
                    vocab_size=self.vocab_size,
                    max_length=self.max_text_length
                )
                logger.info("Initialized standard CNN-LSTM model")
            
            self.model.to(self.device)
            
            # Count and log parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            logger.info(f"Model Parameters:")
            logger.info(f"  Total: {total_params:,}")
            logger.info(f"  Trainable: {trainable_params:,}")
            logger.info(f"  Memory (approx): {total_params * 4 / 1024 / 1024:.1f} MB")
            
            # Initialize vocabulary (basic character-level)
            self._initialize_vocabulary()
            
            logger.info("Lip reading model architecture initialized")
            
        except Exception as e:
            logger.error(f"Error initializing model: {str(e)}")
            raise
    
    def _initialize_vocabulary(self):
        """Initialize character-level vocabulary"""
        # Basic English characters, numbers, and common punctuation
        chars = list("abcdefghijklmnopqrstuvwxyz0123456789 .,!?'-")
        
        # Add special tokens
        special_tokens = ['<PAD>', '<UNK>', '<SOS>', '<EOS>']
        all_chars = special_tokens + chars
        
        self.char_to_idx = {char: idx for idx, char in enumerate(all_chars)}
        self.idx_to_char = {idx: char for idx, char in enumerate(all_chars)}
        self.vocab_size = len(all_chars)
        
        logger.info(f"Vocabulary initialized with {self.vocab_size} characters")
    
    def predict_text(self, lip_sequences: List[np.ndarray]) -> str:
        """
        Predict text from lip movement sequences
        
        Args:
            lip_sequences: List of lip image sequences
            
        Returns:
            Predicted text string
        """
        if not lip_sequences:
            return ""
        
        try:
            # Convert to model input format
            input_tensor = self._prepare_input(lip_sequences)
            
            if self.model is None or not self.is_trained:
                # Return dummy prediction if model not trained
                logger.warning("Model not trained, returning dummy prediction")
                return self._generate_dummy_prediction(len(lip_sequences))
            
            # Set model to evaluation mode
            self.model.eval()
            
            with torch.no_grad():
                # Forward pass
                predictions = self.model(input_tensor)
                
                # Decode predictions to text
                predicted_text = self._decode_predictions(predictions)
            
            return predicted_text
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            return ""
    
    def _prepare_input(self, lip_sequences: List[np.ndarray]) -> torch.Tensor:
        """
        Prepare lip sequences for model input
        
        Args:
            lip_sequences: List of lip image sequences
            
        Returns:
            Tensor ready for model input
        """
        # Create sequences of fixed length
        processed_sequences = []
        
        for i in range(0, len(lip_sequences), self.sequence_length):
            sequence = lip_sequences[i:i + self.sequence_length]
            
            # Pad if sequence is too short
            while len(sequence) < self.sequence_length:
                if sequence:
                    sequence.append(sequence[-1])  # Repeat last frame
                else:
                    # Add empty frame
                    empty_frame = np.zeros_like(lip_sequences[0]) if lip_sequences else np.zeros((64, 128))
                    sequence.append(empty_frame)
            
            processed_sequences.append(np.array(sequence))
        
        if not processed_sequences:
            # Create dummy sequence if empty
            dummy_sequence = np.zeros((self.sequence_length, 64, 128))
            processed_sequences = [dummy_sequence]
        
        # Convert to tensor
        batch_tensor = torch.FloatTensor(processed_sequences)
        
        # Add channel dimension if needed (B, T, H, W) -> (B, T, C, H, W)
        if len(batch_tensor.shape) == 4:
            batch_tensor = batch_tensor.unsqueeze(2)
        
        return batch_tensor.to(self.device)
    
    def _decode_predictions(self, predictions: torch.Tensor) -> str:
        """
        Decode model predictions to text
        
        Args:
            predictions: Model output tensor
            
        Returns:
            Decoded text string
        """
        try:
            # Get the most likely characters
            predicted_indices = torch.argmax(predictions, dim=-1)
            
            # Convert to text
            text_parts = []
            
            for batch_idx in range(predicted_indices.shape[0]):
                sequence_text = ""
                
                for char_idx in predicted_indices[batch_idx]:
                    char_idx = char_idx.item()
                    
                    if char_idx in self.idx_to_char:
                        char = self.idx_to_char[char_idx]
                        
                        # Stop at end token
                        if char == '<EOS>':
                            break
                        
                        # Skip special tokens except space
                        if char not in ['<PAD>', '<UNK>', '<SOS>']:
                            sequence_text += char
                
                text_parts.append(sequence_text)
            
            # Combine all sequences
            full_text = " ".join(text_parts).strip()
            
            # Clean up the text
            full_text = preprocess_text(full_text)
            
            return full_text
            
        except Exception as e:
            logger.error(f"Error decoding predictions: {str(e)}")
            return ""
    
    def _generate_dummy_prediction(self, num_sequences: int) -> str:
        """
        Generate dummy prediction when model is not trained
        
        Args:
            num_sequences: Number of input sequences
            
        Returns:
            Dummy text prediction
        """
        dummy_phrases = [
            "hello",
            "how are you",
            "thank you",
            "please",
            "yes",
            "no",
            "good morning",
            "goodbye"
        ]
        
        # Select based on number of sequences
        phrase_idx = min(num_sequences % len(dummy_phrases), len(dummy_phrases) - 1)
        return dummy_phrases[phrase_idx]
    
    def train(self, training_data: List[Dict[str, Any]], epochs: int = 10):
        """
        Train the lip reading model
        
        Args:
            training_data: List of training samples with 'sequences' and 'text'
            epochs: Number of training epochs
        """
        if self.model is None:
            self._initialize_model()
        
        try:
            logger.info(f"Starting training for {epochs} epochs")
            
            # Set model to training mode
            self.model.train()
            
            # Initialize optimizer and loss
            optimizer = torch.optim.Adam(self.model.parameters(), 
                                       lr=self.config.get('learning_rate', 0.001))
            criterion = nn.CrossEntropyLoss(ignore_index=self.char_to_idx['<PAD>'])
            
            for epoch in range(epochs):
                total_loss = 0
                num_batches = 0
                
                for sample in training_data:
                    try:
                        # Prepare input
                        sequences = sample['sequences']
                        target_text = sample['text']
                        
                        input_tensor = self._prepare_input(sequences)
                        target_tensor = self._encode_text(target_text)
                        
                        # Forward pass
                        optimizer.zero_grad()
                        predictions = self.model(input_tensor)
                        
                        # Calculate loss
                        loss = criterion(predictions.view(-1, self.vocab_size), 
                                       target_tensor.view(-1))
                        
                        # Backward pass
                        loss.backward()
                        optimizer.step()
                        
                        total_loss += loss.item()
                        num_batches += 1
                        
                    except Exception as e:
                        logger.warning(f"Error processing sample: {str(e)}")
                        continue
                
                avg_loss = total_loss / max(num_batches, 1)
                logger.info(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_loss:.4f}")
            
            self.is_trained = True
            logger.info("Training completed successfully")
            
        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            raise
    
    def _encode_text(self, text: str) -> torch.Tensor:
        """
        Encode text to tensor indices
        
        Args:
            text: Input text string
            
        Returns:
            Tensor of character indices
        """
        # Add start and end tokens
        text = '<SOS>' + text.lower() + '<EOS>'
        
        # Convert to indices
        indices = []
        for char in text:
            if char in self.char_to_idx:
                indices.append(self.char_to_idx[char])
            else:
                indices.append(self.char_to_idx['<UNK>'])
        
        # Pad or truncate to max length
        if len(indices) < self.max_text_length:
            indices.extend([self.char_to_idx['<PAD>']] * (self.max_text_length - len(indices)))
        else:
            indices = indices[:self.max_text_length]
        
        return torch.LongTensor(indices).to(self.device)
    
    def save_model(self, save_path: str):
        """
        Save the trained model and vocabulary
        
        Args:
            save_path: Path to save the model
        """
        try:
            save_dict = {
                'model_state_dict': self.model.state_dict() if self.model else None,
                'char_to_idx': self.char_to_idx,
                'idx_to_char': self.idx_to_char,
                'config': self.config,
                'is_trained': self.is_trained
            }
            
            torch.save(save_dict, save_path)
            logger.info(f"Model saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    def load_model(self, model_path: str):
        """
        Load a trained model and vocabulary
        
        Args:
            model_path: Path to the saved model
        """
        try:
            if not os.path.exists(model_path):
                logger.warning(f"Model file not found: {model_path}")
                return
            
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Load vocabulary
            self.char_to_idx = checkpoint.get('char_to_idx', {})
            self.idx_to_char = checkpoint.get('idx_to_char', {})
            self.vocab_size = len(self.char_to_idx)
            
            # Initialize model with correct vocab size
            self._initialize_model()
            
            # Load model weights
            if checkpoint.get('model_state_dict'):
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.is_trained = checkpoint.get('is_trained', False)
            
            logger.info(f"Model loaded from {model_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            # Initialize fresh model as fallback
            self._initialize_model()
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the lip reading model
        
        Returns:
            Dictionary with model information
        """
        return {
            "device": str(self.device),
            "vocab_size": self.vocab_size,
            "sequence_length": self.sequence_length,
            "max_text_length": self.max_text_length,
            "is_trained": self.is_trained,
            "model_parameters": sum(p.numel() for p in self.model.parameters()) if self.model else 0
        }
