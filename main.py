"""
Main entry point for the Slang-Aware Sentiment Analysis System.

This script provides a command-line interface for:
1. Training the model
2. Evaluating the model
3. Making predictions on new text
4. Starting the FastAPI server
"""

import os
import sys
import argparse
import torch
from typing import List, Optional

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.bert_embedder import BERTEmbedder
from models.lstm_attention import LSTMAttention
from models.classifier import SentimentClassifier
from scripts.preprocess import SentimentPreprocessor
from scripts.train import SentimentTrainer
from scripts.evaluate import SentimentEvaluator


class SentimentAnalysisSystem:
    """Main system class for sentiment analysis."""
    
    def __init__(self, checkpoint_path: str = 'checkpoints/best_model.pt'):
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.label_encoder = None
        self.config = None
        self.preprocessor = SentimentPreprocessor()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Try to load model if checkpoint exists
        if os.path.exists(checkpoint_path):
            self.load_model()
    
    def load_model(self):
        """Load trained model from checkpoint."""
        try:
            print(f"Loading model from {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            
            # Extract components
            self.label_encoder = checkpoint['label_encoder']
            self.config = checkpoint['config']
            
            # Initialize model architecture
            bert_embedder = BERTEmbedder()
            lstm_model = LSTMAttention(
                input_size=768,
                hidden_size=self.config['hidden_size'],
                num_layers=self.config['num_layers'],
                num_classes=len(self.label_encoder.classes_),
                dropout=self.config['dropout']
            )
            
            self.model = SentimentClassifier(bert_embedder, lstm_model)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"✓ Model loaded successfully!")
            print(f"✓ Device: {self.device}")
            print(f"✓ Classes: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            self.model = None
    
    def predict_single(self, text: str) -> dict:
        """Predict sentiment for a single text."""
        if self.model is None:
            raise ValueError("Model not loaded. Please train the model first or provide a valid checkpoint.")
        
        # Preprocess text
        processed_text = self.preprocessor.preprocess_text(text)
        
        # Get prediction
        with torch.no_grad():
            # Get BERT embeddings
            embeddings = self.model.bert_embedder.get_embeddings([processed_text])
            embeddings = embeddings.to(self.device)
            
            # Get LSTM predictions
            outputs = self.model.lstm_model(embeddings)
            probabilities = torch.softmax(outputs, dim=1)
            prediction = torch.argmax(outputs, dim=1)
            
            # Convert to numpy
            pred_label_idx = prediction.cpu().numpy()[0]
            pred_probs = probabilities.cpu().numpy()[0]
            
            # Get class names and probabilities
            predicted_sentiment = self.label_encoder.classes_[pred_label_idx]
            confidence = float(pred_probs.max())
            
            # Create probability dictionary
            prob_dict = {
                class_name: float(prob) 
                for class_name, prob in zip(self.label_encoder.classes_, pred_probs)
            }
            
            return {
                "text": text,
                "processed_text": processed_text,
                "sentiment": predicted_sentiment,
                "confidence": confidence,
                "probabilities": prob_dict
            }
    
    def predict_batch(self, texts: List[str]) -> List[dict]:
        """Predict sentiment for multiple texts."""
        return [self.predict_single(text) for text in texts]
    
    def interactive_mode(self):
        """Start interactive prediction mode."""
        if self.model is None:
            print("✗ Model not loaded. Please train the model first.")
            return
        
        print("\n🎯 Slang-Aware Sentiment Analysis - Interactive Mode")
        print("=" * 60)
        print("Enter text to analyze sentiment (or 'quit' to exit)")
        print("Examples:")
        print("  • 'This product is absolutely fire!'")
        print("  • 'This is trash tbh, waste of money'")
        print("  • 'It's okay I guess, nothing special'")
        print("-" * 60)
        
        while True:
            try:
                text = input("\n📝 Enter text: ").strip()
                
                if text.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not text:
                    print("❌ Please enter some text!")
                    continue
                
                result = self.predict_single(text)
                
                print(f"\n📊 Results:")
                print(f"   Sentiment: {result['sentiment'].upper()} ({result['confidence']:.3f})")
                print(f"   Probabilities:")
                for sentiment, prob in result['probabilities'].items():
                    bar = "█" * int(prob * 20)
                    print(f"     {sentiment:8}: {prob:.3f} {bar}")
                
                if result['processed_text'] != result['text']:
                    print(f"   Processed: '{result['processed_text']}'")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")


def train_model(args):
    """Train the sentiment analysis model."""
    print("🚀 Starting model training...")
    
    config = {
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'num_epochs': args.epochs,
        'hidden_size': args.hidden_size,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'weight_decay': args.weight_decay
    }
    
    trainer = SentimentTrainer(config)
    model, train_losses, val_losses, train_accs, val_accs = trainer.train(args.data_path)
    
    print("✅ Training completed successfully!")


def evaluate_model(args):
    """Evaluate the trained model."""
    print("📊 Starting model evaluation...")
    
    try:
        evaluator = SentimentEvaluator(args.checkpoint)
        metrics = evaluator.evaluate(args.test_data)
        
        print("✅ Evaluation completed successfully!")
        print(f"📈 Final Accuracy: {metrics['accuracy']:.3f}")
        print(f"📈 Final F1 (macro): {metrics['f1_macro']:.3f}")
        
    except FileNotFoundError:
        print("❌ Model checkpoint not found. Please train the model first.")


def predict_text(args):
    """Make predictions on provided text."""
    system = SentimentAnalysisSystem(args.checkpoint)
    
    if args.interactive:
        system.interactive_mode()
    elif args.text:
        result = system.predict_single(args.text)
        print(f"\n📊 Prediction Results:")
        print(f"Text: '{result['text']}'")
        print(f"Sentiment: {result['sentiment'].upper()}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Probabilities: {result['probabilities']}")
    elif args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        results = system.predict_batch(texts)
        
        print(f"\n📊 Batch Prediction Results ({len(results)} texts):")
        print("-" * 80)
        for i, result in enumerate(results, 1):
            print(f"{i:2}. {result['sentiment'].upper():<8} ({result['confidence']:.3f}) | {result['text'][:50]}...")
    else:
        print("❌ Please provide text via --text, --file, or use --interactive mode")


def start_api(args):
    """Start the FastAPI server."""
    print("🌐 Starting FastAPI server...")
    
    import uvicorn
    from app.api import app
    
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Slang-Aware Sentiment Analysis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train model
  python main.py train --epochs 10 --batch-size 32

  # Evaluate model
  python main.py evaluate

  # Interactive prediction
  python main.py predict --interactive

  # Predict single text
  python main.py predict --text "This product is absolutely fire!"

  # Batch predict from file
  python main.py predict --file texts.txt

  # Start API server
  python main.py serve --port 8000
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Training arguments
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--data-path', type=str, help='Path to training data CSV')
    train_parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    train_parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    train_parser.add_argument('--learning-rate', type=float, default=2e-5, help='Learning rate')
    train_parser.add_argument('--hidden-size', type=int, default=128, help='LSTM hidden size')
    train_parser.add_argument('--num-layers', type=int, default=2, help='Number of LSTM layers')
    train_parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    train_parser.add_argument('--weight-decay', type=float, default=0.01, help='Weight decay')
    
    # Evaluation arguments
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate the model')
    eval_parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                           help='Model checkpoint path')
    eval_parser.add_argument('--test-data', type=str, help='Test data CSV path')
    
    # Prediction arguments
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                              help='Model checkpoint path')
    predict_parser.add_argument('--text', type=str, help='Text to analyze')
    predict_parser.add_argument('--file', type=str, help='File with texts (one per line)')
    predict_parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    
    # API server arguments
    serve_parser = subparsers.add_parser('serve', help='Start API server')
    serve_parser.add_argument('--host', type=str, default='0.0.0.0', help='Host address')
    serve_parser.add_argument('--port', type=int, default=8000, help='Port number')
    serve_parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_model(args)
    elif args.command == 'evaluate':
        evaluate_model(args)
    elif args.command == 'predict':
        predict_text(args)
    elif args.command == 'serve':
        start_api(args)
    else:
        parser.print_help()
        
        # If no command provided, show quick demo
        print("\n" + "="*60)
        print("🎯 QUICK DEMO - Slang-Aware Sentiment Analysis")
        print("="*60)
        
        # Check if model exists
        if os.path.exists('checkpoints/best_model.pt'):
            print("✅ Found trained model. Starting interactive demo...")
            system = SentimentAnalysisSystem()
            
            # Demo predictions
            demo_texts = [
                "This product is absolutely fire! Love it so much 🔥",
                "This is trash tbh, waste of money",
                "It's okay I guess, nothing special",
                "Ngl this is pretty dope, totally worth it",
                "This ain't it chief, returning asap"
            ]
            
            print("\n📊 Demo Predictions:")
            print("-" * 50)
            
            for text in demo_texts:
                try:
                    result = system.predict_single(text)
                    sentiment = result['sentiment'].upper()
                    confidence = result['confidence']
                    print(f"{sentiment:<8} ({confidence:.3f}) | {text}")
                except Exception as e:
                    print(f"❌ Error predicting '{text}': {e}")
            
            print("\n💡 Try: python main.py predict --interactive")
        else:
            print("❌ No trained model found.")
            print("💡 Try: python main.py train")


if __name__ == "__main__":
    main()
