"""
Combined BERT + LSTM Attention classifier for sentiment analysis.
Integrates BERT embeddings with LSTM + Attention for final sentiment predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple, Union
import json
import os
from pathlib import Path

from .bert_embedder import BertEmbedder
from .lstm_attention import LSTMAttentionClassifier


class SentimentClassifier(nn.Module):
    """
    Complete sentiment classification pipeline combining BERT + LSTM + Attention.
    
    Args:
        bert_model_name (str): HuggingFace BERT model name
        bert_max_length (int): Maximum sequence length for BERT
        freeze_bert (bool): Whether to freeze BERT parameters
        lstm_hidden_size (int): LSTM hidden size
        lstm_num_layers (int): Number of LSTM layers
        num_classes (int): Number of sentiment classes
        dropout (float): Dropout probability
        attention_size (int): Size of attention layer
    """
    
    def __init__(
        self,
        bert_model_name: str = 'bert-base-uncased',
        bert_max_length: int = 512,
        freeze_bert: bool = False,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        attention_size: int = 128
    ):
        super(SentimentClassifier, self).__init__()
        
        # Store configuration
        self.config = {
            'bert_model_name': bert_model_name,
            'bert_max_length': bert_max_length,
            'freeze_bert': freeze_bert,
            'lstm_hidden_size': lstm_hidden_size,
            'lstm_num_layers': lstm_num_layers,
            'num_classes': num_classes,
            'dropout': dropout,
            'attention_size': attention_size
        }
        
        # Label mapping
        self.label_to_id = {'negative': 0, 'neutral': 1, 'positive': 2}
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}
        
        # BERT embedder
        self.bert_embedder = BertEmbedder(
            model_name=bert_model_name,
            max_length=bert_max_length,
            freeze_bert=freeze_bert
        )
        
        # LSTM + Attention classifier
        self.lstm_classifier = LSTMAttentionClassifier(
            input_size=self.bert_embedder.hidden_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            num_classes=num_classes,
            dropout=dropout,
            attention_size=attention_size
        )
    
    def forward(
        self, 
        texts: List[str], 
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through the complete pipeline.
        
        Args:
            texts (List[str]): List of input texts
            return_attention (bool): Whether to return attention weights
            
        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes)
            or Tuple[torch.Tensor, torch.Tensor]: (logits, attention_weights) if return_attention=True
        """
        # Get BERT embeddings
        embeddings, attention_mask = self.bert_embedder.get_embeddings(texts)
        
        # Pass through LSTM classifier
        if return_attention:
            logits, attention_weights = self.lstm_classifier(
                embeddings, attention_mask, return_attention=True
            )
            return logits, attention_weights
        else:
            logits = self.lstm_classifier(embeddings, attention_mask)
            return logits
    
    def predict_sentiment(self, texts: List[str]) -> List[Dict[str, Union[str, float]]]:
        """
        Predict sentiment for a list of texts.
        
        Args:
            texts (List[str]): List of input texts
            
        Returns:
            List[Dict[str, Union[str, float]]]: List of predictions with labels and confidence scores
        """
        self.eval()
        with torch.no_grad():
            # Get predictions
            logits = self.forward(texts)
            probabilities = F.softmax(logits, dim=1)
            predicted_classes = torch.argmax(logits, dim=1)
            
            # Convert to readable format
            predictions = []
            for i in range(len(texts)):
                pred_class = predicted_classes[i].item()
                pred_label = self.id_to_label[pred_class]
                confidence = probabilities[i][pred_class].item()
                
                # Get all class probabilities
                class_probs = {
                    self.id_to_label[j]: probabilities[i][j].item() 
                    for j in range(self.config['num_classes'])
                }
                
                predictions.append({
                    'text': texts[i],
                    'predicted_sentiment': pred_label,
                    'confidence': confidence,
                    'probabilities': class_probs
                })
            
            return predictions
    
    def predict_single(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Predict sentiment for a single text.
        
        Args:
            text (str): Input text
            
        Returns:
            Dict[str, Union[str, float]]: Prediction with label and confidence score
        """
        predictions = self.predict_sentiment([text])
        return predictions[0]
    
    def get_attention_weights(self, texts: List[str]) -> Tuple[List[Dict], torch.Tensor]:
        """
        Get attention weights for visualization.
        
        Args:
            texts (List[str]): List of input texts
            
        Returns:
            Tuple[List[Dict], torch.Tensor]: (predictions, attention_weights)
        """
        self.eval()
        with torch.no_grad():
            logits, attention_weights = self.forward(texts, return_attention=True)
            predictions = self.predict_sentiment(texts)
            return predictions, attention_weights
    
    def save_model(self, save_path: str, save_config: bool = True):
        """
        Save model checkpoint and configuration.
        
        Args:
            save_path (str): Path to save the model
            save_config (bool): Whether to save configuration
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(self.state_dict(), save_path)
        
        # Save configuration
        if save_config:
            config_path = save_path.parent / f"{save_path.stem}_config.json"
            with open(config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
        
        print(f"Model saved to {save_path}")
        if save_config:
            print(f"Configuration saved to {config_path}")
    
    def load_model(self, model_path: str, device: str = 'cpu'):
        """
        Load model checkpoint.
        
        Args:
            model_path (str): Path to the saved model
            device (str): Device to load model on
        """
        model_path = Path(model_path)
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        self.load_state_dict(state_dict)
        
        self.to(device)
        print(f"Model loaded from {model_path}")


def load_sentiment_classifier(
    model_path: str,
    config_path: Optional[str] = None,
    device: str = 'cpu'
) -> SentimentClassifier:
    """
    Load a trained sentiment classifier.
    
    Args:
        model_path (str): Path to the saved model
        config_path (Optional[str]): Path to configuration file
        device (str): Device to load model on
        
    Returns:
        SentimentClassifier: Loaded model
    """
    model_path = Path(model_path)
    
    # Load configuration
    if config_path is None:
        config_path = model_path.parent / f"{model_path.stem}_config.json"
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Create model with loaded configuration
        model = SentimentClassifier(**config)
    else:
        # Use default configuration
        print("Warning: Configuration file not found. Using default configuration.")
        model = SentimentClassifier()
    
    # Load model weights
    model.load_model(model_path, device)
    
    return model


def create_sentiment_classifier(
    bert_model_name: str = 'bert-base-uncased',
    bert_max_length: int = 512,
    freeze_bert: bool = False,
    lstm_hidden_size: int = 256,
    lstm_num_layers: int = 2,
    num_classes: int = 3,
    dropout: float = 0.3,
    attention_size: int = 128,
    device: str = 'cpu'
) -> SentimentClassifier:
    """
    Create a new sentiment classifier.
    
    Args:
        bert_model_name (str): HuggingFace BERT model name
        bert_max_length (int): Maximum sequence length for BERT
        freeze_bert (bool): Whether to freeze BERT parameters
        lstm_hidden_size (int): LSTM hidden size
        lstm_num_layers (int): Number of LSTM layers
        num_classes (int): Number of sentiment classes
        dropout (float): Dropout probability
        attention_size (int): Size of attention layer
        device (str): Device to create model on
        
    Returns:
        SentimentClassifier: Initialized model
    """
    model = SentimentClassifier(
        bert_model_name=bert_model_name,
        bert_max_length=bert_max_length,
        freeze_bert=freeze_bert,
        lstm_hidden_size=lstm_hidden_size,
        lstm_num_layers=lstm_num_layers,
        num_classes=num_classes,
        dropout=dropout,
        attention_size=attention_size
    )
    
    model.to(device)
    return model


if __name__ == "__main__":
    # Example usage
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model
    model = create_sentiment_classifier(device=device)
    
    # Sample texts with slang
    texts = [
        "This product is gr8! I luv it so much! 😊",
        "tbh this is the worst thing ever, smh 😞",
        "It's lit af, no cap! Definitely recommend. 🔥",
        "The quality is okay I guess, nothing special tho"
    ]
    
    # Get predictions
    predictions = model.predict_sentiment(texts)
    
    for pred in predictions:
        print(f"Text: {pred['text'][:50]}...")
        print(f"Sentiment: {pred['predicted_sentiment']} (confidence: {pred['confidence']:.3f})")
        print(f"Probabilities: {pred['probabilities']}")
        print("-" * 50)
    
    # Single prediction
    single_text = "This is absolutely amazing! Best purchase ever!"
    single_pred = model.predict_single(single_text)
    print(f"\nSingle prediction:")
    print(f"Text: {single_pred['text']}")
    print(f"Sentiment: {single_pred['predicted_sentiment']} (confidence: {single_pred['confidence']:.3f})")
