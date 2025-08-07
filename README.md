# 🎯 Slang-Aware Sentiment Analysis with BERT + LSTM + Attention

A sophisticated sentiment analysis system that understands internet slang and modern text expressions. Built with BERT embeddings, BiLSTM with attention mechanism, and comprehensive slang preprocessing.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.30%2B-green.svg)](https://huggingface.co/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-teal.svg)](https://fastapi.tiangolo.com)

## 🚀 Features

- **🧠 Advanced Architecture**: BERT + BiLSTM + Attention for contextual understanding
- **🗣️ Slang-Aware**: Comprehensive slang dictionary and normalization
- **📊 3-Class Sentiment**: Positive, Negative, Neutral classification
- **🎯 High Accuracy**: Optimized for modern social media text
- **🔥 Real-time API**: FastAPI server for production deployment
- **📈 Comprehensive Evaluation**: Detailed metrics and visualizations
- **💻 CLI Interface**: Easy command-line usage
- **📱 Interactive Mode**: Real-time sentiment testing

## 📁 Project Structure

```
slang_sentiment_bert/
│
├── app/
│   └── api.py                        # FastAPI for real-time sentiment analysis
│
├── data/
│   └── slang_dict.json              # JSON slang dictionary for normalization
│
├── models/
│   ├── bert_embedder.py             # BERT embedding extraction
│   ├── lstm_attention.py            # BiLSTM + Attention classifier  
│   └── classifier.py                # Combined BERT + LSTM model
│
├── notebooks/
│   └── exploratory.ipynb            # (Optional) EDA and examples
│
├── scripts/
│   ├── preprocess.py                # Text cleaning and slang normalization
│   ├── train.py                     # Full training pipeline
│   └── evaluate.py                  # Evaluation with F1/precision/recall
│
├── utils/
│   └── metrics.py                   # Custom metrics and visualizations
│
├── main.py                          # CLI entrypoint for all operations
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## ⚡ Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/slang_sentiment_bert.git
cd slang_sentiment_bert

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Datasets (Automatic)

```bash
# Download and preprocess datasets automatically
python scripts/preprocess.py --download

# This downloads:
# - Amazon Polarity reviews (10k samples)
# - TweetEval sentiment data (5k samples)
# - Applies slang normalization
# - Saves to data/train.csv, data/validation.csv, data/test.csv
```

### 3. Train the Model

```bash
# Train with automatically downloaded data
python main.py train

# Train with custom data
python main.py train --data-path data/your_dataset.csv --epochs 10 --batch-size 32

# Advanced training
python main.py train --epochs 20 --learning-rate 1e-5 --hidden-size 256
```

### 3. Evaluate the Model

```bash
# Evaluate on test set
python main.py evaluate

# Evaluate with custom test data
python main.py evaluate --test-data data/test.csv
```

### 4. Make Predictions

```bash
# Interactive mode (recommended for testing)
python main.py predict --interactive

# Single prediction
python main.py predict --text "This product is absolutely fire!"

# Batch prediction from file
python main.py predict --file texts.txt
```

### 5. Start API Server

```bash
# Start FastAPI server
python main.py serve --port 8000

# With auto-reload for development
python main.py serve --reload
```

Access the API at `http://localhost:8000` for interactive documentation.

## 🎯 API Usage

### Single Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely fire!"}'
```

### Batch Prediction
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["This is lit!", "This is trash tbh", "It's okay I guess"]}'
```

### Example Response
```json
{
  "text": "This product is absolutely fire!",
  "sentiment": "positive",
  "confidence": 0.92,
  "probabilities": {
    "positive": 0.92,
    "negative": 0.03,
    "neutral": 0.05
  },
  "processing_time_ms": 45.2
}
```

## 🗣️ Slang Understanding

The system understands modern internet slang and abbreviations:

| Slang | Normalized | Example |
|-------|------------|---------|
| fire, lit, bussin | excellent/amazing | "This is fire!" → positive |
| trash, wack, mid | bad/poor | "This is trash tbh" → negative |
| cap, sus | lie/suspicious | "This is cap" → negative |
| ngl, tbh, fr | honestly/truly | "Ngl this is good" → positive |
| lowkey, highkey | somewhat/very | "Lowkey love this" → positive |

## 🧠 Model Architecture

```
Input Text → Slang Normalization → BERT Embeddings → BiLSTM + Attention → Sentiment Classification
     ↓              ↓                    ↓                ↓                      ↓
"This is lit!" → "This is amazing" → [768-dim] → Context + Attention → [Positive: 0.95]
```

### Components:
1. **Preprocessing**: Slang normalization, cleaning, tokenization
2. **BERT Embedder**: `bert-base-uncased` for contextual embeddings
3. **BiLSTM**: Captures sequential patterns in normalized text
4. **Attention**: Focuses on important parts of the sequence
5. **Classifier**: 3-class sentiment prediction with confidence scores

## 📊 Performance Metrics

The model is evaluated using comprehensive metrics:

- **Accuracy**: Overall classification accuracy
- **F1-Score**: Macro and weighted F1 scores
- **Precision/Recall**: Per-class performance
- **Confidence Calibration**: Reliability of confidence scores
- **Slang Awareness**: Performance on slang-heavy text

## 🔧 Configuration

### Training Parameters
```python
config = {
    'batch_size': 16,           # Batch size for training
    'learning_rate': 2e-5,      # Learning rate
    'num_epochs': 5,            # Number of training epochs
    'hidden_size': 128,         # LSTM hidden dimension
    'num_layers': 2,            # Number of LSTM layers
    'dropout': 0.3,             # Dropout rate
    'weight_decay': 0.01        # Weight decay for regularization
}
```

### Model Architecture
- **BERT**: `bert-base-uncased` (768-dimensional embeddings)
- **BiLSTM**: 2-layer bidirectional LSTM with attention
- **Classes**: 3 classes (positive, negative, neutral)
- **Device**: Automatic GPU/CPU detection

## 📈 Training on Custom Data

### Data Format
Your CSV file should have columns: `text`, `sentiment`

```csv
text,sentiment
"This product is amazing!",positive
"Terrible quality, waste of money",negative
"It's okay I guess",neutral
"This slaps! Love it",positive
"This ain't it chief",negative
```

### Training Examples
```bash
# Basic training
python main.py train --data-path data/reviews.csv

# Advanced training with hyperparameter tuning
python main.py train \
  --data-path data/reviews.csv \
  --epochs 20 \
  --batch-size 32 \
  --learning-rate 1e-5 \
  --hidden-size 256 \
  --dropout 0.2
```

## 🌟 Kaggle Integration

Perfect for Kaggle competitions! The modular structure makes it easy to:

1. **Adapt to any sentiment dataset**
2. **Experiment with architectures**  
3. **Add custom preprocessing**
4. **Integrate with Kaggle kernels**
5. **Automatic dataset downloading**
6. **GPU-optimized training**

### 🚀 Quick Kaggle Setup

```bash
# In Kaggle notebook cell
!git clone https://github.com/yourusername/slang_sentiment_bert.git
%cd slang_sentiment_bert
!pip install -r requirements.txt

# Automatically download and preprocess data
!python scripts/preprocess.py --download

# Train the model (uses GPU automatically)
!python scripts/train.py
```

### 📊 Kaggle Notebook Template

```python
# Cell 1: Setup
import sys
sys.path.append('/kaggle/working/slang_sentiment_bert')

from scripts.preprocess import SentimentPreprocessor
from scripts.train import SentimentTrainer
from models.classifier import SentimentClassifier

# Cell 2: Download datasets (automatic)
preprocessor = SentimentPreprocessor()
datasets = preprocessor.prepare_training_data(
    dataset_name="amazon_polarity",  # or "tweet_eval"
    max_samples=50000  # Adjust based on Kaggle limits
)

# Cell 3: Train model
config = {
    'batch_size': 32,           # Larger batch for GPU
    'learning_rate': 2e-5,
    'num_epochs': 10,           # More epochs for better results
    'hidden_size': 256,         # Larger model
    'num_layers': 3,
    'dropout': 0.2,
    'weight_decay': 0.01,
    'max_samples': 50000        # Auto-limit dataset size
}

trainer = SentimentTrainer(config)
model, losses, accs = trainer.train()

# Cell 4: Evaluate and submit
from scripts.evaluate import SentimentEvaluator
evaluator = SentimentEvaluator()
metrics = evaluator.evaluate()

print(f"Final Accuracy: {metrics['accuracy']:.3f}")
print(f"F1 Score: {metrics['f1_macro']:.3f}")
```

### 🔧 Kaggle-Specific Features

- **Automatic GPU detection**: Uses CUDA when available
- **Memory optimization**: Efficient batch processing
- **Dataset caching**: Saves processed data to avoid re-downloading
- **Progress tracking**: Real-time training progress with tqdm
- **Model checkpointing**: Automatic saving of best models
- **Fast preprocessing**: Vectorized slang normalization

### 💾 Kaggle Data Integration

```python
# Use custom Kaggle dataset
trainer = SentimentTrainer(config)
model = trainer.train(data_path='/kaggle/input/your-dataset/train.csv')

# Or combine with downloaded data
preprocessor.prepare_training_data(
    dataset_name="amazon_polarity", 
    max_samples=20000
)
# Then add your custom data to data/train.csv
```

## 🛠️ Development

### Running Tests
```bash
# Test training pipeline
python scripts/train.py

# Test evaluation
python scripts/evaluate.py

# Test API
python app/api.py
```

### Adding New Slang
Edit `data/slang_dict.json`:
```json
{
  "new_slang_term": "normalized_meaning",
  "periodt": "period",
  "slay": "excellent"
}
```

### Custom Preprocessing
Modify `scripts/preprocess.py` to add domain-specific preprocessing.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **HuggingFace** for the amazing Transformers library
- **PyTorch** for the deep learning framework
- **FastAPI** for the modern API framework
- **The internet slang community** for keeping language evolving!

## 📞 Contact

- **GitHub**: [@yourusername](https://github.com/yourusername)
- **Email**: your.email@example.com
- **Twitter**: [@yourusername](https://twitter.com/yourusername)

---

⭐ If you found this project helpful, please give it a star!

🚀 **Ready to analyze some slang? Let's go!**
