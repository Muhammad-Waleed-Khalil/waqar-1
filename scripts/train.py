"""
Training script for BERT + LSTM + Attention sentiment analysis model.
"""

import os
import sys
import json
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import get_linear_schedule_with_warmup
import warnings
from tqdm.auto import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bert_embedder import BERTEmbedder
from models.lstm_attention import LSTMAttention
from models.classifier import SentimentClassifier
from scripts.preprocess import SentimentPreprocessor

warnings.filterwarnings('ignore')

class SentimentTrainer:
    """Main training class for sentiment analysis model."""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize components
        self.bert_embedder = BERTEmbedder()
        self.preprocessor = SentimentPreprocessor()
        self.label_encoder = LabelEncoder()
        
    def prepare_data(self, data_path=None):
        """Prepare training data from various sources."""
        if data_path and os.path.exists(data_path):
            # Load custom dataset
            print(f"Loading custom dataset from {data_path}...")
            df = pd.read_csv(data_path)
        else:
            # Check if processed datasets exist
            train_file = "data/train.csv"
            val_file = "data/validation.csv" 
            
            if os.path.exists(train_file) and os.path.exists(val_file):
                print("📁 Loading preprocessed datasets...")
                train_df = pd.read_csv(train_file)
                val_df = pd.read_csv(val_file)
                
                # Use processed text if available, otherwise preprocess
                train_texts = (train_df['processed_text'] if 'processed_text' in train_df.columns 
                             else train_df['text']).tolist()
                val_texts = (val_df['processed_text'] if 'processed_text' in val_df.columns 
                           else val_df['text']).tolist()
                
                # Encode labels
                all_labels = train_df['sentiment'].tolist() + val_df['sentiment'].tolist()
                self.label_encoder.fit(all_labels)
                
                train_labels = self.label_encoder.transform(train_df['sentiment'].tolist())
                val_labels = self.label_encoder.transform(val_df['sentiment'].tolist())
                
                print(f"✅ Loaded: {len(train_texts)} train, {len(val_texts)} validation samples")
                print(f"📊 Classes: {list(self.label_encoder.classes_)}")
                
                return train_texts, val_texts, train_labels.tolist(), val_labels.tolist()
            else:
                # Download dataset automatically
                print("📥 No processed dataset found. Downloading Amazon Polarity...")
                try:
                    from scripts.preprocess import SentimentPreprocessor
                    enhanced_preprocessor = SentimentPreprocessor()
                    datasets = enhanced_preprocessor.prepare_training_data(
                        dataset_name="amazon_polarity",
                        max_samples=self.config.get('max_samples', 10000)
                    )
                    
                    # Use the newly created datasets
                    train_df = datasets['train']
                    val_df = datasets['validation']
                    
                    train_texts = train_df['processed_text'].tolist()
                    val_texts = val_df['processed_text'].tolist()
                    
                    # Encode labels
                    all_labels = train_df['sentiment'].tolist() + val_df['sentiment'].tolist()
                    self.label_encoder.fit(all_labels)
                    
                    train_labels = self.label_encoder.transform(train_df['sentiment'].tolist())
                    val_labels = self.label_encoder.transform(val_df['sentiment'].tolist())
                    
                    print(f"✅ Downloaded and prepared: {len(train_texts)} train, {len(val_texts)} validation samples")
                    print(f"📊 Classes: {list(self.label_encoder.classes_)}")
                    
                    return train_texts, val_texts, train_labels.tolist(), val_labels.tolist()
                    
                except Exception as e:
                    print(f"❌ Failed to download dataset: {e}")
                    print("💡 Run 'python scripts/preprocess.py --download' first, or creating synthetic data...")
                    df = self._create_synthetic_data()
        
        # Fallback to synthetic data processing
        if 'df' in locals():
            print(f"Dataset loaded with {len(df)} samples")
            print("Label distribution:")
            print(df['sentiment'].value_counts())
            
            # Preprocess text
            print("Preprocessing text...")
            df['processed_text'] = df['text'].apply(self.preprocessor.preprocess_text)
            
            # Encode labels
            df['label'] = self.label_encoder.fit_transform(df['sentiment'])
            
            # Split data
            train_texts, val_texts, train_labels, val_labels = train_test_split(
                df['processed_text'].tolist(),
                df['label'].tolist(),
                test_size=0.2,
                random_state=42,
                stratify=df['label']
            )
            
            return train_texts, val_texts, train_labels, val_labels
        
        raise RuntimeError("Failed to prepare training data")
    
    def _create_synthetic_data(self):
        """Create synthetic dataset with slang for demonstration."""
        synthetic_data = [
            # Positive examples with slang
            ("This product is absolutely fire! Love it so much 🔥", "positive"),
            ("OMG this is lit! Best purchase ever tbh", "positive"),
            ("Ngl this is pretty dope, totally worth it", "positive"),
            ("This slaps! Gonna buy more for sure", "positive"),
            ("Lowkey obsessed with this, it's amazing", "positive"),
            ("This is bussin fr! 10/10 would recommend", "positive"),
            ("Sheesh this is good! No cap", "positive"),
            ("This hits different, absolutely love it", "positive"),
            ("Facts this is the goat product", "positive"),
            ("This understood the assignment perfectly", "positive"),
            
            # Negative examples with slang
            ("This is trash tbh, waste of money", "negative"),
            ("Nah this ain't it chief, pretty mid", "negative"),
            ("This is cap, doesn't work at all", "negative"),
            ("Bruh this is wack, returning asap", "negative"),
            ("This is sus af, feels like a scam", "negative"),
            ("Lowkey disappointed, this is trash", "negative"),
            ("This ain't giving what it promised", "negative"),
            ("Deadass this is the worst purchase ever", "negative"),
            ("This is straight up garbage, don't buy", "negative"),
            ("Fr this is terrible, complete waste", "negative"),
            
            # Neutral examples with slang
            ("It's okay I guess, nothing special tbh", "neutral"),
            ("Meh it's alright, kinda mid though", "neutral"),
            ("It works but nothing to write home about", "neutral"),
            ("Pretty average ngl, wouldn't buy again", "neutral"),
            ("It's fine I suppose, not bad not great", "neutral"),
            ("Decent enough, does what it says", "neutral"),
            ("It's whatever, prolly better options out there", "neutral"),
            ("Sorta okay, nothing crazy though", "neutral"),
            ("It's fine ig, met expectations", "neutral"),
            ("Average product, nothing more nothing less", "neutral"),
            
            # More positive examples
            ("Amazing quality! Highly recommend this", "positive"),
            ("Great value for money, very satisfied", "positive"),
            ("Excellent product, exceeded expectations", "positive"),
            ("Love this so much! Will buy again", "positive"),
            ("Perfect! Exactly what I needed", "positive"),
            
            # More negative examples  
            ("Terrible quality, broke immediately", "negative"),
            ("Worst product ever, complete ripoff", "negative"),
            ("Don't waste your money on this junk", "negative"),
            ("Poor quality, very disappointed", "negative"),
            ("Useless product, doesn't work at all", "negative"),
            
            # More neutral examples
            ("Product works as described, nothing special", "neutral"),
            ("Average quality for the price", "neutral"),
            ("It's okay, does the job I guess", "neutral"),
            ("Not bad but not great either", "neutral"),
            ("Decent product, meets basic needs", "neutral")
        ]
        
        # Expand dataset by creating variations
        expanded_data = []
        for text, sentiment in synthetic_data:
            expanded_data.append((text, sentiment))
            # Add some variations
            if "this" in text.lower():
                expanded_data.append((text.replace("this", "that"), sentiment))
        
        return pd.DataFrame(expanded_data, columns=['text', 'sentiment'])
    
    def create_data_loaders(self, train_texts, val_texts, train_labels, val_labels):
        """Create PyTorch data loaders."""
        print("Creating BERT embeddings...")
        
        # Get BERT embeddings
        with torch.no_grad():
            train_embeddings = []
            for i in tqdm(range(0, len(train_texts), self.config['batch_size']), 
                         desc="Train embeddings"):
                batch_texts = train_texts[i:i+self.config['batch_size']]
                batch_embeddings = self.bert_embedder.get_embeddings(batch_texts)
                train_embeddings.append(batch_embeddings)
            train_embeddings = torch.cat(train_embeddings, dim=0)
            
            val_embeddings = []
            for i in tqdm(range(0, len(val_texts), self.config['batch_size']), 
                         desc="Val embeddings"):
                batch_texts = val_texts[i:i+self.config['batch_size']]
                batch_embeddings = self.bert_embedder.get_embeddings(batch_texts)
                val_embeddings.append(batch_embeddings)
            val_embeddings = torch.cat(val_embeddings, dim=0)
        
        # Create datasets
        train_dataset = TensorDataset(
            train_embeddings, 
            torch.tensor(train_labels, dtype=torch.long)
        )
        val_dataset = TensorDataset(
            val_embeddings, 
            torch.tensor(val_labels, dtype=torch.long)
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=False
        )
        
        return train_loader, val_loader
    
    def train_epoch(self, model, train_loader, optimizer, scheduler, criterion):
        """Train for one epoch."""
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch_idx, (embeddings, labels) in enumerate(progress_bar):
            embeddings, labels = embeddings.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = model(embeddings)
            loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
        
        return total_loss / len(train_loader), 100 * correct / total
    
    def validate(self, model, val_loader, criterion):
        """Validate the model."""
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for embeddings, labels in tqdm(val_loader, desc="Validation"):
                embeddings, labels = embeddings.to(self.device), labels.to(self.device)
                outputs = model(embeddings)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        return total_loss / len(val_loader), 100 * correct / total
    
    def train(self, data_path=None):
        """Main training loop."""
        print("Starting training...")
        
        # Prepare data
        train_texts, val_texts, train_labels, val_labels = self.prepare_data(data_path)
        train_loader, val_loader = self.create_data_loaders(
            train_texts, val_texts, train_labels, val_labels
        )
        
        # Initialize model
        num_classes = len(self.label_encoder.classes_)
        lstm_model = LSTMAttention(
            input_size=768,  # BERT embedding size
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            num_classes=num_classes,
            dropout=self.config['dropout']
        )
        
        model = SentimentClassifier(self.bert_embedder, lstm_model)
        model = model.to(self.device)
        
        # Setup training
        criterion = CrossEntropyLoss()
        optimizer = AdamW(
            model.parameters(), 
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        
        total_steps = len(train_loader) * self.config['num_epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        # Training loop
        best_val_acc = 0
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        
        for epoch in range(self.config['num_epochs']):
            print(f"\nEpoch {epoch + 1}/{self.config['num_epochs']}")
            
            train_loss, train_acc = self.train_epoch(
                model, train_loader, optimizer, scheduler, criterion
            )
            val_loss, val_acc = self.validate(model, val_loader, criterion)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model(model, epoch, val_acc)
                print(f"New best model saved! Val Acc: {val_acc:.2f}%")
        
        print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%")
        return model, train_losses, val_losses, train_accs, val_accs
    
    def save_model(self, model, epoch, val_acc):
        """Save model checkpoint."""
        os.makedirs('checkpoints', exist_ok=True)
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
            'val_acc': val_acc,
            'label_encoder': self.label_encoder,
            'config': self.config
        }
        
        torch.save(checkpoint, f'checkpoints/best_model_epoch_{epoch}_acc_{val_acc:.2f}.pt')
        torch.save(checkpoint, 'checkpoints/best_model.pt')


def main():
    """Main training function."""
    config = {
        'batch_size': 16,
        'learning_rate': 2e-5,
        'num_epochs': 5,
        'hidden_size': 128,
        'num_layers': 2,
        'dropout': 0.3,
        'weight_decay': 0.01
    }
    
    trainer = SentimentTrainer(config)
    
    # Train the model
    # You can provide your own dataset path here
    model, train_losses, val_losses, train_accs, val_accs = trainer.train()
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
