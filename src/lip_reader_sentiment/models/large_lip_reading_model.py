"""
Large-scale CNN-LSTM model for lip reading with 5M+ parameters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import math


class LargeLipReadingModel(nn.Module):
    """
    Large-scale CNN-LSTM model for lip reading with 5+ million parameters
    
    Architecture:
    - Deep CNN backbone (ResNet-style) with ~3M parameters
    - Multi-layer bidirectional LSTM with ~1.5M parameters
    - Multi-head attention mechanism with ~0.5M parameters
    - Total: ~5+ million parameters
    """
    
    def __init__(
        self,
        sequence_length: int = 16,
        input_channels: int = 1,
        vocab_size: int = 1000,
        max_length: int = 50,
        dropout: float = 0.3
    ):
        """
        Initialize the large lip reading model
        
        Args:
            sequence_length: Length of input sequences
            input_channels: Number of input channels (1 for grayscale)
            vocab_size: Size of vocabulary
            max_length: Maximum output sequence length
            dropout: Dropout rate
        """
        super(LargeLipReadingModel, self).__init__()
        
        self.sequence_length = sequence_length
        self.input_channels = input_channels
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.dropout = dropout
        
        # Large CNN feature extractor (ResNet-style)
        self.cnn_backbone = self._build_large_cnn()
        
        # Feature dimension after CNN
        self.cnn_feature_dim = 1024  # Large feature dimension
        
        # Positional encoding for temporal information
        self.positional_encoding = PositionalEncoding(self.cnn_feature_dim, dropout)
        
        # Large bidirectional LSTM stack
        self.lstm_layers = 3
        self.lstm_hidden = 512
        
        self.lstm = nn.LSTM(
            input_size=self.cnn_feature_dim,
            hidden_size=self.lstm_hidden,
            num_layers=self.lstm_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # Multi-head attention mechanism
        self.attention_heads = 8
        self.attention_dim = self.lstm_hidden * 2  # Bidirectional
        
        self.multi_head_attention = nn.MultiheadAttention(
            embed_dim=self.attention_dim,
            num_heads=self.attention_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Large feed-forward network
        self.feed_forward = nn.Sequential(
            nn.Linear(self.attention_dim, 2048),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Output decoder with attention
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=512,
            nhead=8,
            num_layers=3,
            max_length=max_length,
            dropout=dropout
        )
        
        # Initialize weights
        self._initialize_weights()
        
        # Calculate and log parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Large Lip Reading Model initialized:")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
    
    def _build_large_cnn(self) -> nn.Module:
        """
        Build large CNN backbone (ResNet-style architecture)
        
        Returns:
            Large CNN module with ~3M parameters
        """
        class ResidualBlock(nn.Module):
            def __init__(self, in_channels, out_channels, stride=1):
                super(ResidualBlock, self).__init__()
                
                self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(out_channels)
                self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(out_channels)
                
                # Shortcut connection
                self.shortcut = nn.Sequential()
                if stride != 1 or in_channels != out_channels:
                    self.shortcut = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                        nn.BatchNorm2d(out_channels)
                    )
            
            def forward(self, x):
                residual = self.shortcut(x)
                out = F.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                out += residual
                return F.relu(out)
        
        # Build the large CNN
        layers = []
        
        # Initial convolution
        layers.extend([
            nn.Conv2d(self.input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        ])
        
        # ResNet blocks
        # Block 1: 64 -> 128 channels
        layers.extend([
            ResidualBlock(64, 128, stride=1),
            ResidualBlock(128, 128, stride=1),
            ResidualBlock(128, 128, stride=1)
        ])
        
        # Block 2: 128 -> 256 channels
        layers.extend([
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256, stride=1),
            ResidualBlock(256, 256, stride=1),
            ResidualBlock(256, 256, stride=1)
        ])
        
        # Block 3: 256 -> 512 channels
        layers.extend([
            ResidualBlock(256, 512, stride=2),
            ResidualBlock(512, 512, stride=1),
            ResidualBlock(512, 512, stride=1),
            ResidualBlock(512, 512, stride=1),
            ResidualBlock(512, 512, stride=1),
            ResidualBlock(512, 512, stride=1)
        ])
        
        # Block 4: 512 -> 1024 channels
        layers.extend([
            ResidualBlock(512, 1024, stride=2),
            ResidualBlock(1024, 1024, stride=1),
            ResidualBlock(1024, 1024, stride=1)
        ])
        
        # Global average pooling to get fixed size output
        layers.append(nn.AdaptiveAvgPool2d((2, 4)))  # Output: 1024 x 2 x 4
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize model weights using He initialization"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        torch.nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        torch.nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        param.data.fill_(0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch, sequence_length, channels, height, width)
            
        Returns:
            Output predictions of shape (batch, max_length, vocab_size)
        """
        batch_size, seq_len, channels, height, width = x.shape
        
        # Reshape for CNN processing
        x = x.view(batch_size * seq_len, channels, height, width)
        
        # CNN feature extraction
        cnn_features = self.cnn_backbone(x)  # (batch * seq_len, 1024, 2, 4)
        
        # Flatten CNN features
        cnn_features = cnn_features.view(batch_size * seq_len, -1)  # (batch * seq_len, 1024*2*4)
        
        # Project to feature dimension
        feature_projection = nn.Linear(cnn_features.size(1), self.cnn_feature_dim).to(x.device)
        cnn_features = feature_projection(cnn_features)  # (batch * seq_len, 1024)
        
        # Reshape back to sequences
        cnn_features = cnn_features.view(batch_size, seq_len, -1)  # (batch, seq_len, 1024)
        
        # Add positional encoding
        cnn_features = self.positional_encoding(cnn_features)
        
        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(cnn_features)  # (batch, seq_len, 1024)
        
        # Multi-head attention
        attended_features, attention_weights = self.multi_head_attention(
            lstm_out, lstm_out, lstm_out
        )  # (batch, seq_len, 1024)
        
        # Residual connection
        attended_features = attended_features + lstm_out
        
        # Feed-forward processing
        ff_features = self.feed_forward(attended_features)  # (batch, seq_len, 512)
        
        # Sequence-to-sequence decoding
        output = self.decoder(ff_features)  # (batch, max_length, vocab_size)
        
        return output


class PositionalEncoding(nn.Module):
    """Positional encoding for temporal sequences"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)


class TransformerDecoder(nn.Module):
    """Transformer decoder for sequence generation"""
    
    def __init__(
        self, 
        vocab_size: int, 
        d_model: int = 512, 
        nhead: int = 8, 
        num_layers: int = 3,
        max_length: int = 50,
        dropout: float = 0.1
    ):
        super(TransformerDecoder, self).__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_length = max_length
        
        # Embedding layer for output tokens
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout, max_length)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='relu'
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, encoder_output: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for decoder
        
        Args:
            encoder_output: Encoded features (batch, seq_len, d_model)
            
        Returns:
            Output logits (batch, max_length, vocab_size)
        """
        batch_size = encoder_output.size(0)
        
        # Create target sequence (start with SOS tokens)
        # For training, this would be the actual target sequence
        # For inference, this would be generated autoregressively
        
        # Simple approach: use a learnable query sequence
        query_sequence = nn.Parameter(torch.randn(self.max_length, self.d_model)).to(encoder_output.device)
        query_sequence = query_sequence.unsqueeze(0).repeat(batch_size, 1, 1)
        
        # Add positional encoding
        query_sequence = self.pos_encoding(query_sequence)
        
        # Transpose for transformer (seq_len, batch, d_model)
        encoder_output = encoder_output.transpose(0, 1)
        query_sequence = query_sequence.transpose(0, 1)
        
        # Transformer decoding
        decoded = self.transformer_decoder(
            tgt=query_sequence,
            memory=encoder_output
        )
        
        # Transpose back (batch, seq_len, d_model)
        decoded = decoded.transpose(0, 1)
        
        # Output projection
        output = self.output_projection(decoded)
        
        return output


# Update the default model configuration for larger model
def get_large_model_config():
    """Get configuration for the large model"""
    return {
        "model_type": "large_cnn_lstm",
        "sequence_length": 16,
        "vocab_size": 1000,
        "max_text_length": 50,
        "input_channels": 1,
        "dropout": 0.3,
        "learning_rate": 0.0001,  # Lower learning rate for large model
        "weight_decay": 1e-5,
        "gradient_clip": 1.0,
        "batch_size": 8,  # Smaller batch size due to memory requirements
    }
