"""
FastAPI application for real-time sentiment analysis of slang-heavy text.
"""

import os
import sys
import torch
import json
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bert_embedder import BERTEmbedder
from models.lstm_attention import LSTMAttention
from models.classifier import SentimentClassifier
from scripts.preprocess import SentimentPreprocessor


# Pydantic models for request/response
class SentimentRequest(BaseModel):
    """Request model for sentiment analysis."""
    text: str = Field(..., description="Text to analyze for sentiment", min_length=1, max_length=1000)
    
class BatchSentimentRequest(BaseModel):
    """Request model for batch sentiment analysis."""
    texts: List[str] = Field(..., description="List of texts to analyze", min_items=1, max_items=50)

class SentimentResponse(BaseModel):
    """Response model for sentiment analysis."""
    text: str
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]
    processing_time_ms: float

class BatchSentimentResponse(BaseModel):
    """Response model for batch sentiment analysis."""
    predictions: List[SentimentResponse]
    total_processing_time_ms: float
    
class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    version: str
    timestamp: str


class SentimentAnalysisAPI:
    """Main API class for sentiment analysis."""
    
    def __init__(self, checkpoint_path='checkpoints/best_model.pt'):
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.label_encoder = None
        self.config = None
        self.preprocessor = SentimentPreprocessor()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model on initialization
        self.load_model()
        
    def load_model(self):
        """Load the trained model."""
        try:
            if not os.path.exists(self.checkpoint_path):
                raise FileNotFoundError(f"Model checkpoint not found at {self.checkpoint_path}")
            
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
            
            print(f"Model loaded successfully!")
            print(f"Device: {self.device}")
            print(f"Classes: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            
    def predict_sentiment(self, text: str) -> Dict:
        """Predict sentiment for a single text."""
        if self.model is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        start_time = datetime.now()
        
        try:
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
                
                # Convert to numpy for JSON serialization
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
                
                end_time = datetime.now()
                processing_time = (end_time - start_time).total_seconds() * 1000
                
                return {
                    "text": text,
                    "sentiment": predicted_sentiment,
                    "confidence": confidence,
                    "probabilities": prob_dict,
                    "processing_time_ms": round(processing_time, 2)
                }
                
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    def predict_batch(self, texts: List[str]) -> Dict:
        """Predict sentiment for multiple texts."""
        if self.model is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        start_time = datetime.now()
        
        try:
            predictions = []
            
            # Process each text individually for now
            # Could be optimized to batch process BERT embeddings
            for text in texts:
                pred = self.predict_sentiment(text)
                predictions.append(pred)
            
            end_time = datetime.now()
            total_processing_time = (end_time - start_time).total_seconds() * 1000
            
            return {
                "predictions": predictions,
                "total_processing_time_ms": round(total_processing_time, 2)
            }
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


# Initialize API
api_instance = SentimentAnalysisAPI()

# Create FastAPI app
app = FastAPI(
    title="Slang-Aware Sentiment Analysis API",
    description="""
    A sophisticated sentiment analysis API that understands internet slang and modern text expressions.
    
    Built with:
    - BERT (bert-base-uncased) for contextual embeddings
    - BiLSTM + Attention for sentiment classification
    - Slang normalization preprocessing
    
    Supports 3-class sentiment analysis: positive, negative, neutral
    """,
    version="1.0.0",
    docs_url="/",
    redoc_url="/docs"
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=api_instance.model is not None,
        version="1.0.0",
        timestamp=datetime.now().isoformat()
    )


@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: SentimentRequest):
    """
    Analyze sentiment of a single text.
    
    Example slang texts:
    - "This product is absolutely fire! Love it so much 🔥"
    - "This is trash tbh, waste of money"
    - "It's okay I guess, nothing special"
    """
    result = api_instance.predict_sentiment(request.text)
    return SentimentResponse(**result)


@app.post("/predict/batch", response_model=BatchSentimentResponse)
async def predict_sentiment_batch(request: BatchSentimentRequest):
    """
    Analyze sentiment of multiple texts in batch.
    
    Useful for processing multiple reviews or comments at once.
    Maximum 50 texts per request.
    """
    result = api_instance.predict_batch(request.texts)
    return BatchSentimentResponse(**result)


@app.get("/examples")
async def get_examples():
    """Get example requests and responses."""
    examples = {
        "positive_examples": [
            "This product is absolutely fire! Love it so much 🔥",
            "OMG this is lit! Best purchase ever tbh",
            "Ngl this is pretty dope, totally worth it",
            "This slaps! Gonna buy more for sure",
            "Lowkey obsessed with this, it's amazing"
        ],
        "negative_examples": [
            "This is trash tbh, waste of money",
            "Nah this ain't it chief, pretty mid",
            "This is cap, doesn't work at all",
            "Bruh this is wack, returning asap",
            "This is sus af, feels like a scam"
        ],
        "neutral_examples": [
            "It's okay I guess, nothing special tbh",
            "Meh it's alright, kinda mid though",
            "It works but nothing to write home about",
            "Pretty average ngl, wouldn't buy again",
            "It's fine I suppose, not bad not great"
        ],
        "sample_request": {
            "text": "This product is absolutely fire! Love it so much"
        },
        "sample_response": {
            "text": "This product is absolutely fire! Love it so much",
            "sentiment": "positive",
            "confidence": 0.92,
            "probabilities": {
                "positive": 0.92,
                "negative": 0.03,
                "neutral": 0.05
            },
            "processing_time_ms": 45.2
        }
    }
    return examples


@app.get("/model/info")
async def get_model_info():
    """Get information about the loaded model."""
    if api_instance.model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_architecture": "BERT + BiLSTM + Attention",
        "bert_model": "bert-base-uncased",
        "classes": list(api_instance.label_encoder.classes_),
        "device": str(api_instance.device),
        "config": api_instance.config,
        "checkpoint_path": api_instance.checkpoint_path
    }


@app.get("/slang/dictionary")
async def get_slang_dictionary():
    """Get the slang dictionary used for text normalization."""
    slang_dict_path = "data/slang_dict.json"
    
    if os.path.exists(slang_dict_path):
        with open(slang_dict_path, 'r') as f:
            slang_dict = json.load(f)
        return {
            "total_entries": len(slang_dict),
            "sample_entries": dict(list(slang_dict.items())[:10]),
            "full_dictionary": slang_dict
        }
    else:
        return {"error": "Slang dictionary not found"}


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return {
        "error": True,
        "message": exc.detail,
        "status_code": exc.status_code,
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    print("Starting Slang-Aware Sentiment Analysis API...")
    print("API Documentation available at: http://localhost:8000/")
    print("Health check: http://localhost:8000/health")
    print("Examples: http://localhost:8000/examples")
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
