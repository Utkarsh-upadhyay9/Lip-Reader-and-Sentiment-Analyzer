"""
CNN-LSTM model for lip reading
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class LipReadingCNN_LSTM(nn.Module):
    """
    CNN-LSTM model for lip reading that processes sequences of lip images
    and converts them to text
    """
    
    def __init__(
        self,
        sequence_length: int = 16,
        input_channels: int = 1,
        cnn_features: int = 512,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        vocab_size: int = 1000,
        max_length: int = 50,
        dropout: float = 0.3
    ):
        """
        Initialize the lip reading model
        
        Args:
            sequence_length: Length of input sequences
            input_channels: Number of input channels (1 for grayscale)
            cnn_features: Number of CNN features
            lstm_hidden: LSTM hidden size
            lstm_layers: Number of LSTM layers
            vocab_size: Size of vocabulary
            max_length: Maximum output sequence length
            dropout: Dropout rate
        """
        super(LipReadingCNN_LSTM, self).__init__()
        
        self.sequence_length = sequence_length
        self.input_channels = input_channels
        self.cnn_features = cnn_features
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.dropout = dropout
        
        # CNN feature extractor
        self.cnn = self._build_cnn()
        
        # Calculate CNN output size
        self.cnn_output_size = self._calculate_cnn_output_size()
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=self.cnn_output_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(lstm_hidden * 2)  # *2 for bidirectional
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, vocab_size)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _build_cnn(self) -> nn.Module:
        """
        Build CNN feature extractor
        
        Returns:
            CNN module
        """
        layers = []
        
        # First block
        layers.extend([
            nn.Conv2d(self.input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1)
        ])
        
        # Second block
        layers.extend([
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2)
        ])
        
        # Third block
        layers.extend([
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3)
        ])
        
        # Fourth block
        layers.extend([
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 8)),  # Fixed output size
            nn.Dropout2d(0.4)
        ])
        
        return nn.Sequential(*layers)
    
    def _calculate_cnn_output_size(self) -> int:
        """
        Calculate the output size of CNN for a given input
        
        Returns:
            CNN output feature size
        """
        # Assuming input size is (batch, channels, 64, 128)
        # After the CNN: (batch, 256, 4, 8)
        return 256 * 4 * 8  # 8192
    
    def _initialize_weights(self):
        """Initialize model weights"""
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
        
        # Reshape for CNN processing: (batch * seq_len, channels, height, width)
        x = x.view(batch_size * seq_len, channels, height, width)
        
        # Extract features with CNN
        cnn_features = self.cnn(x)  # (batch * seq_len, 256, 4, 8)
        
        # Flatten CNN features
        cnn_features = cnn_features.view(batch_size * seq_len, -1)  # (batch * seq_len, 8192)
        
        # Reshape back to sequences: (batch, seq_len, features)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)
        
        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(cnn_features)  # (batch, seq_len, lstm_hidden * 2)
        
        # Apply attention
        attended_features = self.attention(lstm_out)  # (batch, max_length, lstm_hidden * 2)
        
        # Generate output predictions
        output = self.output_projection(attended_features)  # (batch, max_length, vocab_size)
        
        return output


class AttentionLayer(nn.Module):
    """
    Attention mechanism for focusing on relevant time steps
    """
    
    def __init__(self, hidden_size: int):
        """
        Initialize attention layer
        
        Args:
            hidden_size: Size of hidden features
        """
        super(AttentionLayer, self).__init__()
        self.hidden_size = hidden_size
        
        # Attention weights
        self.attention_weights = nn.Linear(hidden_size, 1, bias=False)
        
        # Context transformation
        self.context_transform = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, lstm_output: torch.Tensor, target_length: int = 50) -> torch.Tensor:
        """
        Apply attention mechanism
        
        Args:
            lstm_output: LSTM output (batch, seq_len, hidden_size)
            target_length: Target output sequence length
            
        Returns:
            Attended features (batch, target_length, hidden_size)
        """
        batch_size, seq_len, hidden_size = lstm_output.shape
        
        # Calculate attention scores
        attention_scores = self.attention_weights(lstm_output)  # (batch, seq_len, 1)
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch, seq_len, 1)
        
        # Apply attention to get context vector
        context = torch.sum(lstm_output * attention_weights, dim=1)  # (batch, hidden_size)
        
        # Transform context
        transformed_context = self.context_transform(context)  # (batch, hidden_size)
        
        # Repeat context for target length
        output = transformed_context.unsqueeze(1).repeat(1, target_length, 1)  # (batch, target_length, hidden_size)
        
        return output


class LipReadingTransformer(nn.Module):
    """
    Alternative Transformer-based model for lip reading
    """
    
    def __init__(
        self,
        sequence_length: int = 16,
        input_channels: int = 1,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        vocab_size: int = 1000,
        max_length: int = 50,
        dropout: float = 0.1
    ):
        """
        Initialize Transformer model
        
        Args:
            sequence_length: Input sequence length
            input_channels: Number of input channels
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            vocab_size: Vocabulary size
            max_length: Maximum output length
            dropout: Dropout rate
        """
        super(LipReadingTransformer, self).__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_length = max_length
        
        # CNN feature extractor (reuse from CNN-LSTM model)
        self.cnn = self._build_cnn(input_channels)
        self.cnn_output_size = self._calculate_cnn_output_size()
        
        # Project CNN features to model dimension
        self.feature_projection = nn.Linear(self.cnn_output_size, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, dropout, sequence_length)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self._initialize_weights()
    
    def _build_cnn(self, input_channels: int) -> nn.Module:
        """Build CNN feature extractor (simplified version)"""
        return nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8))
        )
    
    def _calculate_cnn_output_size(self) -> int:
        """Calculate CNN output size"""
        return 256 * 4 * 8
    
    def _initialize_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch, seq_len, channels, height, width)
            
        Returns:
            Output predictions (batch, max_length, vocab_size)
        """
        batch_size, seq_len, channels, height, width = x.shape
        
        # CNN feature extraction
        x = x.view(batch_size * seq_len, channels, height, width)
        cnn_features = self.cnn(x)
        cnn_features = cnn_features.view(batch_size * seq_len, -1)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)
        
        # Project to model dimension
        x = self.feature_projection(cnn_features)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Transformer encoding (seq_len, batch, d_model)
        x = x.transpose(0, 1)
        encoded = self.transformer_encoder(x)
        encoded = encoded.transpose(0, 1)  # (batch, seq_len, d_model)
        
        # Generate output for target length
        # For simplicity, repeat the last encoded state
        last_state = encoded[:, -1:, :].repeat(1, self.max_length, 1)
        
        # Output projection
        output = self.output_projection(last_state)
        
        return output


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)
