"""
BERT Embedder module for extracting contextualized embeddings from text.
Uses HuggingFace transformers library with bert-base-uncased model.
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer
from typing import Dict, List, Optional, Tuple


class BertEmbedder(nn.Module):
    """
    BERT-based text embedder that extracts final hidden state embeddings.
    
    Args:
        model_name (str): HuggingFace model name, default is 'bert-base-uncased'
        max_length (int): Maximum sequence length for tokenization
        freeze_bert (bool): Whether to freeze BERT parameters during training
    """
    
    def __init__(
        self, 
        model_name: str = 'bert-base-uncased',
        max_length: int = 512,
        freeze_bert: bool = False
    ):
        super(BertEmbedder, self).__init__()
        
        self.model_name = model_name
        self.max_length = max_length
        self.freeze_bert = freeze_bert
        
        # Load BERT model and tokenizer
        self.bert = BertModel.from_pretrained(model_name)
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
        # Freeze BERT parameters if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # BERT hidden size (768 for base model)
        self.hidden_size = self.bert.config.hidden_size
    
    def tokenize_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """
        Tokenize a list of texts using BERT tokenizer.
        
        Args:
            texts (List[str]): List of input texts
            
        Returns:
            Dict[str, torch.Tensor]: Dictionary containing input_ids, attention_mask, token_type_ids
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
            add_special_tokens=True
        )
        
        return encoded
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through BERT model.
        
        Args:
            input_ids (torch.Tensor): Token ids of shape (batch_size, seq_len)
            attention_mask (torch.Tensor): Attention mask of shape (batch_size, seq_len)
            
        Returns:
            torch.Tensor: BERT embeddings of shape (batch_size, seq_len, hidden_size)
        """
        with torch.set_grad_enabled(not self.freeze_bert):
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
        
        # Return last hidden states
        return outputs.last_hidden_state
    
    def get_embeddings(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get BERT embeddings for a list of texts.
        
        Args:
            texts (List[str]): List of input texts
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - BERT embeddings of shape (batch_size, seq_len, hidden_size)
                - Attention mask of shape (batch_size, seq_len)
        """
        # Tokenize texts
        encoded = self.tokenize_texts(texts)
        
        # Move to device if model is on GPU
        device = next(self.parameters()).device
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Get embeddings
        embeddings = self.forward(input_ids, attention_mask)
        
        return embeddings, attention_mask
    
    def get_pooled_embeddings(self, texts: List[str], pooling_strategy: str = 'cls') -> torch.Tensor:
        """
        Get pooled BERT embeddings for a list of texts.
        
        Args:
            texts (List[str]): List of input texts
            pooling_strategy (str): Pooling strategy - 'cls', 'mean', or 'max'
            
        Returns:
            torch.Tensor: Pooled embeddings of shape (batch_size, hidden_size)
        """
        embeddings, attention_mask = self.get_embeddings(texts)
        
        if pooling_strategy == 'cls':
            # Use [CLS] token embedding
            return embeddings[:, 0, :]
        
        elif pooling_strategy == 'mean':
            # Mean pooling over non-padded tokens
            mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
            sum_embeddings = torch.sum(embeddings * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            return sum_embeddings / sum_mask
        
        elif pooling_strategy == 'max':
            # Max pooling over non-padded tokens
            mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
            embeddings = embeddings * mask_expanded + (1 - mask_expanded) * -1e9
            return torch.max(embeddings, 1)[0]
        
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling_strategy}")


def load_bert_embedder(
    model_path: Optional[str] = None,
    model_name: str = 'bert-base-uncased',
    max_length: int = 512,
    freeze_bert: bool = False,
    device: str = 'cpu'
) -> BertEmbedder:
    """
    Load BERT embedder model.
    
    Args:
        model_path (Optional[str]): Path to saved model checkpoint
        model_name (str): HuggingFace model name
        max_length (int): Maximum sequence length
        freeze_bert (bool): Whether to freeze BERT parameters
        device (str): Device to load model on
        
    Returns:
        BertEmbedder: Loaded BERT embedder model
    """
    embedder = BertEmbedder(
        model_name=model_name,
        max_length=max_length,
        freeze_bert=freeze_bert
    )
    
    if model_path:
        embedder.load_state_dict(torch.load(model_path, map_location=device))
    
    embedder.to(device)
    embedder.eval()
    
    return embedder


if __name__ == "__main__":
    # Example usage
    embedder = BertEmbedder()
    
    # Sample texts with slang
    texts = [
        "This product is gr8! I luv it so much!",
        "tbh this is the worst thing ever, smh",
        "It's lit af, no cap! Definitely recommend."
    ]
    
    # Get embeddings
    embeddings, attention_mask = embedder.get_embeddings(texts)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Attention mask shape: {attention_mask.shape}")
    
    # Get pooled embeddings
    pooled = embedder.get_pooled_embeddings(texts, pooling_strategy='cls')
    print(f"Pooled embeddings shape: {pooled.shape}")
