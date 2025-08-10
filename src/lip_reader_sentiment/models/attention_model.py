"""
Attention mechanisms for improved model performance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class AttentionMechanism(nn.Module):
    """
    General attention mechanism that can be used in various models
    """
    
    def __init__(self, hidden_size: int, attention_type: str = "additive"):
        """
        Initialize attention mechanism
        
        Args:
            hidden_size: Size of hidden features
            attention_type: Type of attention ("additive", "multiplicative", "scaled_dot_product")
        """
        super(AttentionMechanism, self).__init__()
        self.hidden_size = hidden_size
        self.attention_type = attention_type
        
        if attention_type == "additive":
            self.attention_weights = nn.Linear(hidden_size, hidden_size)
            self.context_vector = nn.Linear(hidden_size, 1, bias=False)
        elif attention_type == "multiplicative":
            self.attention_weights = nn.Linear(hidden_size, hidden_size, bias=False)
        elif attention_type == "scaled_dot_product":
            self.scale = math.sqrt(hidden_size)
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply attention mechanism
        
        Args:
            query: Query tensor (batch, seq_len_q, hidden_size)
            key: Key tensor (batch, seq_len_k, hidden_size)
            value: Value tensor (batch, seq_len_v, hidden_size)
            mask: Optional attention mask
            
        Returns:
            Tuple of (attended_output, attention_weights)
        """
        if self.attention_type == "additive":
            return self._additive_attention(query, key, value, mask)
        elif self.attention_type == "multiplicative":
            return self._multiplicative_attention(query, key, value, mask)
        elif self.attention_type == "scaled_dot_product":
            return self._scaled_dot_product_attention(query, key, value, mask)
        else:
            raise ValueError(f"Unknown attention type: {self.attention_type}")
    
    def _additive_attention(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Additive (Bahdanau) attention
        """
        batch_size, seq_len_q, _ = query.shape
        seq_len_k = key.shape[1]
        
        # Expand query to match key sequence length
        query_expanded = query.unsqueeze(2).expand(-1, -1, seq_len_k, -1)  # (batch, seq_len_q, seq_len_k, hidden)
        key_expanded = key.unsqueeze(1).expand(-1, seq_len_q, -1, -1)  # (batch, seq_len_q, seq_len_k, hidden)
        
        # Additive attention scores
        combined = torch.tanh(self.attention_weights(query_expanded + key_expanded))
        attention_scores = self.context_vector(combined).squeeze(-1)  # (batch, seq_len_q, seq_len_k)
        
        # Apply mask if provided
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch, seq_len_q, seq_len_k)
        
        # Apply attention to values
        attended_output = torch.bmm(attention_weights, value)  # (batch, seq_len_q, hidden)
        
        return attended_output, attention_weights
    
    def _multiplicative_attention(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Multiplicative (Luong) attention
        """
        # Transform query
        transformed_query = self.attention_weights(query)  # (batch, seq_len_q, hidden)
        
        # Compute attention scores
        attention_scores = torch.bmm(transformed_query, key.transpose(1, 2))  # (batch, seq_len_q, seq_len_k)
        
        # Apply mask if provided
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention to values
        attended_output = torch.bmm(attention_weights, value)
        
        return attended_output, attention_weights
    
    def _scaled_dot_product_attention(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Scaled dot-product attention (used in Transformers)
        """
        # Compute attention scores
        attention_scores = torch.bmm(query, key.transpose(1, 2)) / self.scale
        
        # Apply mask if provided
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention to values
        attended_output = torch.bmm(attention_weights, value)
        
        return attended_output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism
    """
    
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Initialize multi-head attention
        
        Args:
            hidden_size: Size of hidden features
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(MultiHeadAttention, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        # Linear projections for Q, K, V
        self.query_projection = nn.Linear(hidden_size, hidden_size)
        self.key_projection = nn.Linear(hidden_size, hidden_size)
        self.value_projection = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_size, hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Scale factor
        self.scale = math.sqrt(self.head_dim)
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply multi-head attention
        
        Args:
            query: Query tensor (batch, seq_len, hidden_size)
            key: Key tensor (batch, seq_len, hidden_size)
            value: Value tensor (batch, seq_len, hidden_size)
            mask: Optional attention mask
            
        Returns:
            Tuple of (output, attention_weights)
        """
        batch_size, seq_len, _ = query.shape
        
        # Linear projections and reshape for multi-head
        Q = self.query_projection(query).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key_projection(key).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value_projection(value).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Apply mask if provided
        if mask is not None:
            # Expand mask for multi-head
            mask = mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            attention_scores.masked_fill_(mask == 0, -1e9)
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)
        
        # Reshape and apply output projection
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        output = self.output_projection(attended)
        
        return output, attention_weights.mean(dim=1)  # Average attention across heads


class SelfAttention(nn.Module):
    """
    Self-attention mechanism
    """
    
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Initialize self-attention
        
        Args:
            hidden_size: Size of hidden features
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(SelfAttention, self).__init__()
        self.multi_head_attention = MultiHeadAttention(hidden_size, num_heads, dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply self-attention
        
        Args:
            x: Input tensor (batch, seq_len, hidden_size)
            mask: Optional attention mask
            
        Returns:
            Output tensor with same shape as input
        """
        # Self-attention (Q, K, V are all the same)
        attended, _ = self.multi_head_attention(x, x, x, mask)
        
        # Residual connection and layer norm
        output = self.layer_norm(x + self.dropout(attended))
        
        return output


class TemporalAttention(nn.Module):
    """
    Temporal attention for sequence modeling
    """
    
    def __init__(self, hidden_size: int, max_length: int = 50):
        """
        Initialize temporal attention
        
        Args:
            hidden_size: Size of hidden features
            max_length: Maximum sequence length
        """
        super(TemporalAttention, self).__init__()
        self.hidden_size = hidden_size
        self.max_length = max_length
        
        # Temporal transformation
        self.temporal_transform = nn.Linear(hidden_size, hidden_size)
        self.attention_weights = nn.Linear(hidden_size, 1)
        
        # Position encoding
        self.position_encoding = nn.Parameter(torch.randn(max_length, hidden_size))
    
    def forward(self, sequence_features: torch.Tensor) -> torch.Tensor:
        """
        Apply temporal attention to generate output sequence
        
        Args:
            sequence_features: Input sequence (batch, seq_len, hidden_size)
            
        Returns:
            Output sequence (batch, max_length, hidden_size)
        """
        batch_size, seq_len, hidden_size = sequence_features.shape
        
        # Transform features
        transformed = self.temporal_transform(sequence_features)
        
        # Compute attention weights for each position
        attention_scores = self.attention_weights(transformed)  # (batch, seq_len, 1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Weighted sum of features
        context = torch.sum(transformed * attention_weights, dim=1)  # (batch, hidden_size)
        
        # Generate output sequence using position encoding
        position_encodings = self.position_encoding[:self.max_length]  # (max_length, hidden_size)
        
        # Combine context with position encodings
        output = context.unsqueeze(1) + position_encodings.unsqueeze(0)  # (batch, max_length, hidden_size)
        
        return output


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention for combining different modalities
    """
    
    def __init__(self, visual_dim: int, textual_dim: int, hidden_dim: int = 256):
        """
        Initialize cross-modal attention
        
        Args:
            visual_dim: Dimension of visual features
            textual_dim: Dimension of textual features
            hidden_dim: Hidden dimension for attention computation
        """
        super(CrossModalAttention, self).__init__()
        
        # Project features to common dimension
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.textual_projection = nn.Linear(textual_dim, hidden_dim)
        
        # Attention computation
        self.attention = MultiHeadAttention(hidden_dim, num_heads=8)
        
        # Output projections
        self.visual_output = nn.Linear(hidden_dim, visual_dim)
        self.textual_output = nn.Linear(hidden_dim, textual_dim)
    
    def forward(
        self, 
        visual_features: torch.Tensor, 
        textual_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply cross-modal attention
        
        Args:
            visual_features: Visual features (batch, seq_len, visual_dim)
            textual_features: Textual features (batch, seq_len, textual_dim)
            
        Returns:
            Tuple of enhanced (visual_features, textual_features)
        """
        # Project to common dimension
        visual_proj = self.visual_projection(visual_features)
        textual_proj = self.textual_projection(textual_features)
        
        # Cross-modal attention (visual queries textual)
        visual_attended, _ = self.attention(visual_proj, textual_proj, textual_proj)
        
        # Cross-modal attention (textual queries visual)
        textual_attended, _ = self.attention(textual_proj, visual_proj, visual_proj)
        
        # Project back to original dimensions
        enhanced_visual = self.visual_output(visual_attended)
        enhanced_textual = self.textual_output(textual_attended)
        
        # Residual connections
        enhanced_visual = visual_features + enhanced_visual
        enhanced_textual = textual_features + enhanced_textual
        
        return enhanced_visual, enhanced_textual
