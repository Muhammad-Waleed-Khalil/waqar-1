"""
Evaluation script for BERT + LSTM + Attention sentiment analysis model.
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.metrics import precision_score, recall_score, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bert_embedder import BERTEmbedder
from models.lstm_attention import LSTMAttention
from models.classifier import SentimentClassifier
from scripts.preprocess import SentimentPreprocessor


class SentimentEvaluator:
    """Evaluation class for sentiment analysis model."""
    
    def __init__(self, checkpoint_path='checkpoints/best_model.pt'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.preprocessor = SentimentPreprocessor()
        
        # Load model
        self.model, self.label_encoder, self.config = self.load_model()
        self.model.eval()
        
    def load_model(self):
        """Load trained model from checkpoint."""
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at {self.checkpoint_path}")
        
        print(f"Loading model from {self.checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Extract components
        label_encoder = checkpoint['label_encoder']
        config = checkpoint['config']
        
        # Initialize model architecture
        bert_embedder = BERTEmbedder()
        lstm_model = LSTMAttention(
            input_size=768,
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            num_classes=len(label_encoder.classes_),
            dropout=config['dropout']
        )
        
        model = SentimentClassifier(bert_embedder, lstm_model)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        
        print(f"Model loaded successfully!")
        print(f"Classes: {list(label_encoder.classes_)}")
        
        return model, label_encoder, config
    
    def create_test_data(self):
        """Create test dataset with slang examples."""
        test_data = [
            # Positive examples with slang
            ("This product absolutely slaps! Worth every penny fr", "positive"),
            ("Omg this is so fire I can't even", "positive"), 
            ("Ngl this exceeded all my expectations", "positive"),
            ("This hits different, totally obsessed", "positive"),
            ("Lowkey the best purchase I've made", "positive"),
            ("This is bussin no cap", "positive"),
            ("Sheesh this quality is insane", "positive"),
            ("Facts this is the goat product", "positive"),
            ("This understood the assignment perfectly", "positive"),
            ("Chef's kiss to whoever designed this", "positive"),
            
            # Negative examples with slang  
            ("This is straight trash tbh", "negative"),
            ("Nah this ain't it chief", "negative"),
            ("This is cap, waste of money", "negative"),
            ("Bruh this is mid at best", "negative"),
            ("This is sus, feels like a scam", "negative"),
            ("Lowkey disappointed with this", "negative"),
            ("This ain't giving what it promised", "negative"),
            ("Deadass the worst purchase ever", "negative"),
            ("This is wack, returning immediately", "negative"),
            ("Fr this is terrible quality", "negative"),
            
            # Neutral examples with slang
            ("It's okay I guess, nothing special", "neutral"),
            ("Meh it's alright, kinda mid", "neutral"),
            ("It works but nothing crazy", "neutral"),
            ("Pretty average ngl", "neutral"),
            ("It's fine I suppose", "neutral"),
            ("Does what it says ig", "neutral"),
            ("It's whatever, seen better", "neutral"),
            ("Sorta decent, not impressed", "neutral"),
            ("It's fine, met basic expectations", "neutral"),
            ("Average product, nothing more", "neutral"),
            
            # Additional test cases
            ("Amazing quality! Highly recommend", "positive"),
            ("Love love love this product!", "positive"),
            ("Perfect exactly what I needed", "positive"),
            ("Terrible quality, very disappointed", "negative"),
            ("Don't waste money on this junk", "negative"),
            ("Useless product, doesn't work", "negative"),
            ("Product works as described", "neutral"),
            ("Average quality for the price", "neutral"),
            ("Does the job I guess", "neutral")
        ]
        
        return pd.DataFrame(test_data, columns=['text', 'sentiment'])
    
    def predict_batch(self, texts):
        """Predict sentiment for a batch of texts."""
        # Preprocess texts
        processed_texts = [self.preprocessor.preprocess_text(text) for text in texts]
        
        # Get predictions
        with torch.no_grad():
            # Get BERT embeddings
            embeddings = self.model.bert_embedder.get_embeddings(processed_texts)
            embeddings = embeddings.to(self.device)
            
            # Get LSTM predictions
            outputs = self.model.lstm_model(embeddings)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            return predictions.cpu().numpy(), probabilities.cpu().numpy()
    
    def evaluate_on_dataset(self, test_df):
        """Evaluate model on test dataset."""
        print("Evaluating model on test dataset...")
        
        # Get true labels
        y_true = self.label_encoder.transform(test_df['sentiment'].tolist())
        
        # Get predictions in batches
        batch_size = 16
        all_predictions = []
        all_probabilities = []
        
        for i in tqdm(range(0, len(test_df), batch_size), desc="Evaluating"):
            batch_texts = test_df['text'].iloc[i:i+batch_size].tolist()
            pred_labels, pred_probs = self.predict_batch(batch_texts)
            all_predictions.extend(pred_labels)
            all_probabilities.extend(pred_probs)
        
        y_pred = np.array(all_predictions)
        probabilities = np.array(all_probabilities)
        
        return y_true, y_pred, probabilities
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate evaluation metrics."""
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision_macro = precision_score(y_true, y_pred, average='macro')
        recall_macro = recall_score(y_true, y_pred, average='macro')
        f1_macro = f1_score(y_true, y_pred, average='macro')
        
        # Per-class metrics
        precision_weighted = precision_score(y_true, y_pred, average='weighted')
        recall_weighted = recall_score(y_true, y_pred, average='weighted')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')
        
        metrics = {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted
        }
        
        return metrics
    
    def print_results(self, y_true, y_pred, probabilities):
        """Print detailed evaluation results."""
        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred)
        
        print("\n" + "="*60)
        print("SENTIMENT ANALYSIS MODEL EVALUATION RESULTS")
        print("="*60)
        
        print(f"\nOverall Metrics:")
        print(f"Accuracy:           {metrics['accuracy']:.4f}")
        print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
        print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
        print(f"F1-score (macro):   {metrics['f1_macro']:.4f}")
        print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
        print(f"Recall (weighted):    {metrics['recall_weighted']:.4f}")
        print(f"F1-score (weighted):  {metrics['f1_weighted']:.4f}")
        
        # Classification report
        print(f"\nDetailed Classification Report:")
        print("-" * 50)
        class_names = self.label_encoder.classes_
        print(classification_report(
            y_true, y_pred, 
            target_names=class_names,
            digits=4
        ))
        
        # Confusion matrix
        print(f"\nConfusion Matrix:")
        print("-" * 30)
        cm = confusion_matrix(y_true, y_pred)
        print(f"{'':>10}", end="")
        for name in class_names:
            print(f"{name:>10}", end="")
        print()
        
        for i, name in enumerate(class_names):
            print(f"{name:>10}", end="")
            for j in range(len(class_names)):
                print(f"{cm[i][j]:>10}", end="")
            print()
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """Plot and save confusion matrix visualization."""
        cm = confusion_matrix(y_true, y_pred)
        class_names = self.label_encoder.classes_
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title('Confusion Matrix - Sentiment Analysis')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def analyze_predictions(self, test_df, y_pred, probabilities):
        """Analyze individual predictions with confidence."""
        print(f"\nSample Predictions Analysis:")
        print("-" * 80)
        print(f"{'Text':<40} {'True':<10} {'Pred':<10} {'Confidence':<12}")
        print("-" * 80)
        
        class_names = self.label_encoder.classes_
        
        # Show some examples
        for i in range(min(15, len(test_df))):
            text = test_df.iloc[i]['text'][:37] + "..." if len(test_df.iloc[i]['text']) > 40 else test_df.iloc[i]['text']
            true_label = test_df.iloc[i]['sentiment']
            pred_label = class_names[y_pred[i]]
            confidence = probabilities[i].max()
            
            print(f"{text:<40} {true_label:<10} {pred_label:<10} {confidence:<12.4f}")
    
    def test_slang_understanding(self):
        """Test model's understanding of specific slang terms."""
        slang_tests = [
            ("This product is absolutely fire!", "positive"),
            ("This is complete trash tbh", "negative"),
            ("It's pretty mid ngl", "neutral"),
            ("This slaps no cap!", "positive"),
            ("This ain't it chief", "negative"),
            ("Lowkey disappointed", "negative"),
            ("This hits different fr", "positive"),
            ("It's bussin!", "positive"),
            ("This is sus af", "negative"),
            ("Pretty average ig", "neutral")
        ]
        
        print(f"\nSlang Understanding Test:")
        print("-" * 60)
        print(f"{'Slang Text':<30} {'Expected':<10} {'Predicted':<10} {'Conf':<8}")
        print("-" * 60)
        
        for text, expected in slang_tests:
            pred_labels, pred_probs = self.predict_batch([text])
            pred_label = self.label_encoder.classes_[pred_labels[0]]
            confidence = pred_probs[0].max()
            
            status = "✓" if pred_label == expected else "✗"
            print(f"{text:<30} {expected:<10} {pred_label:<10} {confidence:<8.3f} {status}")
    
    def evaluate(self, test_data_path=None):
        """Main evaluation function."""
        # Load test data
        if test_data_path and os.path.exists(test_data_path):
            test_df = pd.read_csv(test_data_path)
        else:
            print("Using built-in test dataset...")
            test_df = self.create_test_data()
        
        print(f"Test dataset loaded with {len(test_df)} samples")
        print("Test data distribution:")
        print(test_df['sentiment'].value_counts())
        
        # Evaluate model
        y_true, y_pred, probabilities = self.evaluate_on_dataset(test_df)
        
        # Print results
        metrics = self.print_results(y_true, y_pred, probabilities)
        
        # Plot confusion matrix
        os.makedirs('evaluation_results', exist_ok=True)
        self.plot_confusion_matrix(
            y_true, y_pred, 
            save_path='evaluation_results/confusion_matrix.png'
        )
        
        # Analyze predictions
        self.analyze_predictions(test_df, y_pred, probabilities)
        
        # Test slang understanding
        self.test_slang_understanding()
        
        # Save results
        results_df = test_df.copy()
        results_df['predicted_sentiment'] = self.label_encoder.inverse_transform(y_pred)
        results_df['confidence'] = probabilities.max(axis=1)
        results_df.to_csv('evaluation_results/detailed_results.csv', index=False)
        
        # Save metrics
        with open('evaluation_results/metrics.txt', 'w') as f:
            f.write("Sentiment Analysis Model Evaluation Metrics\n")
            f.write("=" * 50 + "\n\n")
            for metric, value in metrics.items():
                f.write(f"{metric}: {value:.4f}\n")
        
        print(f"\nEvaluation completed!")
        print(f"Results saved to 'evaluation_results/' directory")
        
        return metrics


def main():
    """Main evaluation function."""
    try:
        evaluator = SentimentEvaluator()
        metrics = evaluator.evaluate()
        
        print(f"\nFinal Results Summary:")
        print(f"Accuracy: {metrics['accuracy']:.3f}")
        print(f"F1-score (macro): {metrics['f1_macro']:.3f}")
        print(f"F1-score (weighted): {metrics['f1_weighted']:.3f}")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run training first to generate model checkpoints.")
    except Exception as e:
        print(f"Evaluation failed: {e}")


if __name__ == "__main__":
    main()
