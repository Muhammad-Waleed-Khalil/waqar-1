"""
LSTM with Attention mechanism for sentiment classification.
Takes BERT embeddings as input and outputs 3-class sentiment predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class AttentionLayer(nn.Module):
    """
    Attention mechanism to compute weighted representation of LSTM outputs.
    
    Args:
        hidden_size (int): Hidden size of LSTM
        attention_size (int): Size of attention layer
    """
    
    def __init__(self, hidden_size: int, attention_size: int = 128):
        super(AttentionLayer, self).__init__()
        
        self.hidden_size = hidden_size
        self.attention_size = attention_size
        
        # Attention weights
        self.attention = nn.Linear(hidden_size, attention_size)
        self.context_vector = nn.Linear(attention_size, 1, bias=False)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize attention weights."""
        nn.init.xavier_uniform_(self.attention.weight)
        nn.init.xavier_uniform_(self.context_vector.weight)
    
    def forward(self, lstm_outputs: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through attention layer.
        
        Args:
            lstm_outputs (torch.Tensor): LSTM outputs of shape (batch_size, seq_len, hidden_size)
            mask (torch.Tensor): Attention mask of shape (batch_size, seq_len)
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - Attended output of shape (batch_size, hidden_size)
                - Attention weights of shape (batch_size, seq_len)
        """
        # Compute attention scores
        attention_scores = torch.tanh(self.attention(lstm_outputs))  # (batch, seq_len, attention_size)
        attention_scores = self.context_vector(attention_scores).squeeze(-1)  # (batch, seq_len)
        
        # Apply mask to attention scores
        attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch, seq_len)
        
        # Compute weighted sum
        attended_output = torch.sum(
            lstm_outputs * attention_weights.unsqueeze(-1), 
            dim=1
        )  # (batch, hidden_size)
        
        return attended_output, attention_weights


class LSTMAttentionClassifier(nn.Module):
    """
    BiLSTM with Attention mechanism for sentiment classification.
    
    Args:
        input_size (int): Input embedding size (BERT hidden size)
        hidden_size (int): LSTM hidden size
        num_layers (int): Number of LSTM layers
        num_classes (int): Number of output classes (3 for pos/neg/neutral)
        dropout (float): Dropout probability
        attention_size (int): Size of attention layer
        bidirectional (bool): Whether to use bidirectional LSTM
    """
    
    def __init__(
        self,
        input_size: int = 768,  # BERT base hidden size
        hidden_size: int = 256,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        attention_size: int = 128,
        bidirectional: bool = True
    ):
        super(LSTMAttentionClassifier, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Calculate LSTM output size
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Attention layer
        self.attention = AttentionLayer(lstm_output_size, attention_size)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size // 2, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self, 
        embeddings: torch.Tensor, 
        attention_mask: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            embeddings (torch.Tensor): BERT embeddings of shape (batch_size, seq_len, input_size)
            attention_mask (torch.Tensor): Attention mask of shape (batch_size, seq_len)
            return_attention (bool): Whether to return attention weights
            
        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes)
            or Tuple[torch.Tensor, torch.Tensor]: (logits, attention_weights) if return_attention=True
        """
        batch_size, seq_len, _ = embeddings.size()
        
        # LSTM forward pass
        lstm_outputs, _ = self.lstm(embeddings)  # (batch, seq_len, hidden_size * 2)
        
        # Apply attention mechanism
        attended_output, attention_weights = self.attention(lstm_outputs, attention_mask)
        
        # Apply dropout
        attended_output = self.dropout(attended_output)
        
        # Classification
        logits = self.classifier(attended_output)  # (batch, num_classes)
        
        if return_attention:
            return logits, attention_weights
        else:
            return logits
    
    def predict_proba(self, embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Get prediction probabilities.
        
        Args:
            embeddings (torch.Tensor): BERT embeddings
            attention_mask (torch.Tensor): Attention mask
            
        Returns:
            torch.Tensor: Softmax probabilities of shape (batch_size, num_classes)
        """
        with torch.no_grad():
            logits = self.forward(embeddings, attention_mask)
            probabilities = F.softmax(logits, dim=1)
        return probabilities
    
    def predict(self, embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Get class predictions.
        
        Args:
            embeddings (torch.Tensor): BERT embeddings
            attention_mask (torch.Tensor): Attention mask
            
        Returns:
            torch.Tensor: Predicted class indices of shape (batch_size,)
        """
        with torch.no_grad():
            logits = self.forward(embeddings, attention_mask)
            predictions = torch.argmax(logits, dim=1)
        return predictions


class PositionalEncoding(nn.Module):
    """
    Optional positional encoding for transformer-like architectures.
    Can be used to enhance sequence understanding.
    """
    
    def __init__(self, d_model: int, max_len: int = 512):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings."""
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return x


def create_lstm_attention_model(
    input_size: int = 768,
    hidden_size: int = 256,
    num_layers: int = 2,
    num_classes: int = 3,
    dropout: float = 0.3,
    attention_size: int = 128,
    bidirectional: bool = True,
    device: str = 'cpu'
) -> LSTMAttentionClassifier:
    """
    Create and initialize LSTM Attention classifier.
    
    Args:
        input_size (int): Input embedding size
        hidden_size (int): LSTM hidden size
        num_layers (int): Number of LSTM layers
        num_classes (int): Number of output classes
        dropout (float): Dropout probability
        attention_size (int): Size of attention layer
        bidirectional (bool): Whether to use bidirectional LSTM
        device (str): Device to create model on
        
    Returns:
        LSTMAttentionClassifier: Initialized model
    """
    model = LSTMAttentionClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
        attention_size=attention_size,
        bidirectional=bidirectional
    )
    
    model.to(device)
    return model


if __name__ == "__main__":
    # Example usage
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model
    model = create_lstm_attention_model(device=device)
    
    # Sample input (batch_size=2, seq_len=10, input_size=768)
    batch_size, seq_len, input_size = 2, 10, 768
    embeddings = torch.randn(batch_size, seq_len, input_size).to(device)
    attention_mask = torch.ones(batch_size, seq_len).to(device)
    
    # Forward pass
    logits = model(embeddings, attention_mask)
    print(f"Output logits shape: {logits.shape}")
    
    # Get predictions
    predictions = model.predict(embeddings, attention_mask)
    print(f"Predictions: {predictions}")
    
    # Get probabilities
    probabilities = model.predict_proba(embeddings, attention_mask)
    print(f"Probabilities shape: {probabilities.shape}")
    
    # Get attention weights
    logits, attention_weights = model(embeddings, attention_mask, return_attention=True)
    print(f"Attention weights shape: {attention_weights.shape}")
