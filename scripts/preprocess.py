"""
Text preprocessing pipeline for slang-aware sentiment analysis.
Includes slang normalization, cleaning, tokenization, and automatic dataset downloading.
"""

import os
import re
import json
import string
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from pathlib import Path
import warnings

# Auto-install and import dependencies
try:
    from datasets import load_dataset
except ImportError:
    print("Installing datasets library...")
    os.system("pip install datasets")
    from datasets import load_dataset

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
except ImportError:
    print("Installing nltk...")
    os.system("pip install nltk")
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

try:
    from transformers import BertTokenizer
except ImportError:
    print("Installing transformers...")
    os.system("pip install transformers")
    from transformers import BertTokenizer

try:
    import torch
    from sklearn.model_selection import train_test_split
except ImportError:
    print("Installing required ML libraries...")
    os.system("pip install torch scikit-learn")
    import torch
    from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')


class TextPreprocessor:
    """
    Text preprocessing class for sentiment analysis with slang normalization.
    
    Args:
        slang_dict_path (str): Path to slang dictionary JSON file
        remove_stopwords (bool): Whether to remove stopwords
        remove_punctuation (bool): Whether to remove punctuation
        lowercase (bool): Whether to convert text to lowercase
        max_length (int): Maximum sequence length for tokenization
        bert_model_name (str): BERT model name for tokenizer
    """
    
    def __init__(
        self,
        slang_dict_path: str = "data/slang_dict.json",
        remove_stopwords: bool = False,  # Keep stopwords for BERT
        remove_punctuation: bool = False,  # Keep punctuation for BERT
        lowercase: bool = True,
        max_length: int = 512,
        bert_model_name: str = 'bert-base-uncased'
    ):
        self.slang_dict_path = slang_dict_path
        self.remove_stopwords = remove_stopwords
        self.remove_punctuation = remove_punctuation
        self.lowercase = lowercase
        self.max_length = max_length
        self.bert_model_name = bert_model_name
        
        # Load slang dictionary
        self.slang_dict = self._load_slang_dict()
        
        # Initialize NLTK components
        self._init_nltk()
        
        # Initialize BERT tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
    
    def _load_slang_dict(self) -> Dict[str, str]:
        """Load slang dictionary from JSON file."""
        try:
            with open(self.slang_dict_path, 'r', encoding='utf-8') as f:
                slang_dict = json.load(f)
            print(f"Loaded {len(slang_dict)} slang terms from {self.slang_dict_path}")
            return slang_dict
        except FileNotFoundError:
            print(f"Warning: Slang dictionary not found at {self.slang_dict_path}")
            return {}
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON format in {self.slang_dict_path}")
            return {}
    
    def _init_nltk(self):
        """Initialize NLTK components."""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        
        self.stop_words = set(stopwords.words('english'))
    
    def _compile_patterns(self):
        """Compile regex patterns for text cleaning."""
        # URL pattern
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        
        # Email pattern
        self.email_pattern = re.compile(r'\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Z|a-z]{2,}\\b')
        
        # Mention pattern (@username)
        self.mention_pattern = re.compile(r'@[A-Za-z0-9_]+')
        
        # Hashtag pattern (#hashtag)
        self.hashtag_pattern = re.compile(r'#[A-Za-z0-9_]+')
        
        # Multiple whitespace pattern
        self.whitespace_pattern = re.compile(r'\\s+')
        
        # Repeated character pattern (e.g., "sooooo" -> "so")
        self.repeated_char_pattern = re.compile(r'(.)\\1{2,}')
        
        # HTML tag pattern
        self.html_pattern = re.compile(r'<[^>]+>')
        
        # Emoji pattern (basic)
        self.emoji_pattern = re.compile(
            r'[\\U0001F600-\\U0001F64F]|[\\U0001F300-\\U0001F5FF]|[\\U0001F680-\\U0001F6FF]|[\\U0001F1E0-\\U0001F1FF]'
        )
    
    def normalize_slang(self, text: str) -> str:
        """
        Normalize slang terms in the text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Text with slang terms normalized
        """
        if not self.slang_dict:
            return text
        
        words = text.split()
        normalized_words = []
        
        for word in words:
            # Check exact match (case-insensitive)
            word_lower = word.lower()
            if word_lower in self.slang_dict:
                normalized_words.append(self.slang_dict[word_lower])
            else:
                # Check if word without punctuation matches
                word_clean = word.lower().strip(string.punctuation)
                if word_clean in self.slang_dict:
                    # Preserve punctuation
                    prefix = word[:len(word) - len(word.lstrip(string.punctuation))]
                    suffix = word[len(word.rstrip(string.punctuation)):]
                    normalized_words.append(prefix + self.slang_dict[word_clean] + suffix)
                else:
                    normalized_words.append(word)
        
        return ' '.join(normalized_words)
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            text = str(text)
        
        # Remove HTML tags
        text = self.html_pattern.sub('', text)
        
        # Replace URLs with placeholder
        text = self.url_pattern.sub(' URL ', text)
        
        # Replace emails with placeholder
        text = self.email_pattern.sub(' EMAIL ', text)
        
        # Replace mentions with placeholder
        text = self.mention_pattern.sub(' MENTION ', text)
        
        # Replace hashtags (keep the text part)
        text = self.hashtag_pattern.sub(lambda m: m.group(0)[1:], text)  # Remove # but keep text
        
        # Normalize repeated characters
        text = self.repeated_char_pattern.sub(r'\\1\\1', text)  # Limit to 2 repetitions
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)
        
        # Normalize slang
        text = self.normalize_slang(text)
        
        # Convert to lowercase if specified
        if self.lowercase:
            text = text.lower()
        
        # Remove punctuation if specified
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove stopwords if specified (not recommended for BERT)
        if self.remove_stopwords:
            word_tokens = word_tokenize(text)
            text = ' '.join([word for word in word_tokens if word.lower() not in self.stop_words])
        
        # Final whitespace normalization
        text = text.strip()
        text = re.sub(r'\\s+', ' ', text)
        
        return text
    
    def tokenize_texts(
        self, 
        texts: List[str], 
        labels: Optional[List[Union[str, int]]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Tokenize texts using BERT tokenizer.
        
        Args:
            texts (List[str]): List of texts to tokenize
            labels (Optional[List[Union[str, int]]]): Optional labels
            
        Returns:
            Dict[str, torch.Tensor]: Dictionary with tokenized data
        """
        # Clean texts
        cleaned_texts = [self.clean_text(text) for text in texts]
        
        # Tokenize with BERT tokenizer
        encoded = self.tokenizer(
            cleaned_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
            add_special_tokens=True
        )
        
        result = {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
            'original_texts': texts,
            'cleaned_texts': cleaned_texts
        }
        
        if labels is not None:
            result['labels'] = torch.tensor(labels, dtype=torch.long)
        
        return result
    
    def preprocess_dataset(
        self, 
        texts: List[str], 
        labels: List[Union[str, int]],
        label_mapping: Optional[Dict[str, int]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Preprocess a complete dataset.
        
        Args:
            texts (List[str]): List of texts
            labels (List[Union[str, int]]): List of labels
            label_mapping (Optional[Dict[str, int]]): Mapping from string labels to integers
            
        Returns:
            Dict[str, torch.Tensor]: Preprocessed dataset
        """
        # Convert string labels to integers if needed
        if label_mapping and isinstance(labels[0], str):
            numeric_labels = [label_mapping[label] for label in labels]
        else:
            numeric_labels = labels
        
        return self.tokenize_texts(texts, numeric_labels)
    
    def create_data_loaders(
        self,
        texts: List[str],
        labels: List[Union[str, int]],
        test_size: float = 0.2,
        val_size: float = 0.1,
        batch_size: int = 16,
        label_mapping: Optional[Dict[str, int]] = None,
        random_state: int = 42
    ) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
        """
        Create train, validation, and test data loaders.
        
        Args:
            texts (List[str]): List of texts
            labels (List[Union[str, int]]): List of labels
            test_size (float): Proportion of test set
            val_size (float): Proportion of validation set
            batch_size (int): Batch size for data loaders
            label_mapping (Optional[Dict[str, int]]): Label mapping
            random_state (int): Random state for reproducibility
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        from torch.utils.data import TensorDataset, DataLoader
        
        # Convert string labels if needed
        if label_mapping and isinstance(labels[0], str):
            numeric_labels = [label_mapping[label] for label in labels]
        else:
            numeric_labels = labels
        
        # Split into train and temp
        train_texts, temp_texts, train_labels, temp_labels = train_test_split(
            texts, numeric_labels, test_size=test_size + val_size, 
            random_state=random_state, stratify=numeric_labels
        )
        
        # Split temp into validation and test
        val_texts, test_texts, val_labels, test_labels = train_test_split(
            temp_texts, temp_labels, test_size=test_size / (test_size + val_size),
            random_state=random_state, stratify=temp_labels
        )
        
        # Preprocess each split
        train_data = self.tokenize_texts(train_texts, train_labels)
        val_data = self.tokenize_texts(val_texts, val_labels)
        test_data = self.tokenize_texts(test_texts, test_labels)
        
        # Create datasets
        train_dataset = TensorDataset(
            train_data['input_ids'], 
            train_data['attention_mask'], 
            train_data['labels']
        )
        val_dataset = TensorDataset(
            val_data['input_ids'], 
            val_data['attention_mask'], 
            val_data['labels']
        )
        test_dataset = TensorDataset(
            test_data['input_ids'], 
            test_data['attention_mask'], 
            test_data['labels']
        )
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader


class DatasetDownloader:
    """
    Automated dataset downloader for sentiment analysis.
    Supports Amazon Polarity and TweetEval datasets from HuggingFace.
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def download_amazon_polarity(self, max_samples: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Download and process Amazon Polarity dataset.
        
        Args:
            max_samples: Maximum number of samples per split (None for all)
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
        """
        print("📥 Downloading Amazon Polarity dataset...")
        
        try:
            dataset = load_dataset("amazon_polarity")
            
            # Process train set
            train_data = dataset['train']
            if max_samples:
                train_indices = np.random.choice(len(train_data), min(max_samples, len(train_data)), replace=False)
                train_data = train_data.select(train_indices)
            
            train_texts = train_data['content']
            train_labels = ["negative" if label == 0 else "positive" for label in train_data['label']]
            
            # Process test set
            test_data = dataset['test']
            if max_samples:
                test_indices = np.random.choice(len(test_data), min(max_samples, len(test_data)), replace=False)
                test_data = test_data.select(test_indices)
            
            test_texts = test_data['content']
            test_labels = ["negative" if label == 0 else "positive" for label in test_data['label']]
            
            # Create DataFrames
            train_df = pd.DataFrame({'text': train_texts, 'sentiment': train_labels})
            test_df = pd.DataFrame({'text': test_texts, 'sentiment': test_labels})
            
            print(f"✅ Amazon Polarity downloaded: {len(train_df)} train, {len(test_df)} test samples")
            return train_df, test_df
            
        except Exception as e:
            print(f"❌ Error downloading Amazon Polarity: {e}")
            raise
    
    def download_tweet_eval(self, max_samples: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Download and process TweetEval sentiment dataset.
        
        Args:
            max_samples: Maximum number of samples per split (None for all)
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
        """
        print("📥 Downloading TweetEval sentiment dataset...")
        
        try:
            dataset = load_dataset("tweet_eval", "sentiment")
            
            # Label mapping: 0=negative, 1=neutral, 2=positive
            label_map = {0: "negative", 1: "neutral", 2: "positive"}
            
            # Process train set
            train_data = dataset['train']
            if max_samples:
                train_indices = np.random.choice(len(train_data), min(max_samples, len(train_data)), replace=False)
                train_data = train_data.select(train_indices)
            
            train_texts = train_data['text']
            train_labels = [label_map[label] for label in train_data['label']]
            
            # Process test set
            test_data = dataset['test']
            if max_samples:
                test_indices = np.random.choice(len(test_data), min(max_samples, len(test_data)), replace=False)
                test_data = test_data.select(test_indices)
            
            test_texts = test_data['text']
            test_labels = [label_map[label] for label in test_data['label']]
            
            # Create DataFrames
            train_df = pd.DataFrame({'text': train_texts, 'sentiment': train_labels})
            test_df = pd.DataFrame({'text': test_texts, 'sentiment': test_labels})
            
            print(f"✅ TweetEval downloaded: {len(train_df)} train, {len(test_df)} test samples")
            return train_df, test_df
            
        except Exception as e:
            print(f"❌ Error downloading TweetEval: {e}")
            raise
    
    def save_datasets(self, train_df: pd.DataFrame, test_df: pd.DataFrame, 
                     train_file: str = "train.csv", test_file: str = "test.csv"):
        """
        Save datasets to CSV files.
        
        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame
            train_file: Training file name
            test_file: Test file name
        """
        train_path = self.data_dir / train_file
        test_path = self.data_dir / test_file
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        print(f"💾 Datasets saved:")
        print(f"   Train: {train_path} ({len(train_df)} samples)")
        print(f"   Test: {test_path} ({len(test_df)} samples)")
        
        # Print label distribution
        print(f"\n📊 Label Distribution:")
        print(f"   Train: {dict(train_df['sentiment'].value_counts())}")
        print(f"   Test: {dict(test_df['sentiment'].value_counts())}")
    
    def download_and_save(self, dataset_name: str = "amazon_polarity", 
                         max_samples: Optional[int] = None) -> Tuple[str, str]:
        """
        Download dataset and save to CSV files.
        
        Args:
            dataset_name: 'amazon_polarity' or 'tweet_eval'
            max_samples: Maximum samples per split
            
        Returns:
            Tuple[str, str]: (train_file_path, test_file_path)
        """
        if dataset_name == "amazon_polarity":
            train_df, test_df = self.download_amazon_polarity(max_samples)
        elif dataset_name == "tweet_eval":
            train_df, test_df = self.download_tweet_eval(max_samples)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        # Save datasets
        train_file = f"{dataset_name}_train.csv"
        test_file = f"{dataset_name}_test.csv"
        self.save_datasets(train_df, test_df, train_file, test_file)
        
        return str(self.data_dir / train_file), str(self.data_dir / test_file)


class SentimentPreprocessor(TextPreprocessor):
    """
    Enhanced preprocessor for sentiment analysis with dataset downloading.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.downloader = DatasetDownloader()
    
    def preprocess_text(self, text: str) -> str:
        """Enhanced preprocessing with better slang normalization."""
        return self.clean_text(text)
    
    def load_or_download_dataset(self, dataset_name: str = "amazon_polarity",
                               max_samples: Optional[int] = None,
                               force_download: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load existing dataset or download if not available.
        
        Args:
            dataset_name: Dataset to load/download
            max_samples: Maximum samples per split
            force_download: Force re-download even if files exist
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
        """
        train_file = self.downloader.data_dir / f"{dataset_name}_train.csv"
        test_file = self.downloader.data_dir / f"{dataset_name}_test.csv"
        
        if not force_download and train_file.exists() and test_file.exists():
            print(f"📁 Loading existing {dataset_name} dataset...")
            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)
            
            if max_samples:
                train_df = train_df.sample(min(max_samples, len(train_df))).reset_index(drop=True)
                test_df = test_df.sample(min(max_samples, len(test_df))).reset_index(drop=True)
            
            print(f"✅ Loaded: {len(train_df)} train, {len(test_df)} test samples")
        else:
            print(f"📥 Downloading {dataset_name} dataset...")
            self.downloader.download_and_save(dataset_name, max_samples)
            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)
        
        return train_df, test_df
    
    def prepare_training_data(self, dataset_name: str = "amazon_polarity",
                            max_samples: Optional[int] = None,
                            test_size: float = 0.2) -> Dict[str, pd.DataFrame]:
        """
        Prepare complete training data pipeline.
        
        Args:
            dataset_name: Dataset to use
            max_samples: Maximum samples to use
            test_size: Test split ratio
            
        Returns:
            Dict containing train, validation, and test DataFrames
        """
        # Load/download dataset
        train_df, test_df = self.load_or_download_dataset(dataset_name, max_samples)
        
        # Create validation split from training data
        train_texts = train_df['text'].tolist()
        train_labels = train_df['sentiment'].tolist()
        
        # Split training data into train/validation
        train_texts_split, val_texts, train_labels_split, val_labels = train_test_split(
            train_texts, train_labels, test_size=test_size, random_state=42, 
            stratify=train_labels
        )
        
        # Create final DataFrames
        final_train_df = pd.DataFrame({'text': train_texts_split, 'sentiment': train_labels_split})
        val_df = pd.DataFrame({'text': val_texts, 'sentiment': val_labels})
        
        # Apply preprocessing to all texts
        print("🔄 Preprocessing texts with slang normalization...")
        final_train_df['processed_text'] = final_train_df['text'].apply(self.preprocess_text)
        val_df['processed_text'] = val_df['text'].apply(self.preprocess_text)
        test_df['processed_text'] = test_df['text'].apply(self.preprocess_text)
        
        # Save processed datasets
        final_train_df.to_csv(self.downloader.data_dir / "train.csv", index=False)
        val_df.to_csv(self.downloader.data_dir / "validation.csv", index=False)
        test_df.to_csv(self.downloader.data_dir / "test.csv", index=False)
        
        print(f"💾 Processed datasets saved to {self.downloader.data_dir}/")
        print(f"   Train: {len(final_train_df)} samples")
        print(f"   Validation: {len(val_df)} samples")
        print(f"   Test: {len(test_df)} samples")
        
        return {
            'train': final_train_df,
            'validation': val_df,
            'test': test_df
        }


def load_sample_data() -> Tuple[List[str], List[str]]:
    """
    Load sample data for testing preprocessing.
    
    Returns:
        Tuple[List[str], List[str]]: (texts, labels)
    """
    # Sample slang-heavy reviews
    texts = [
        "OMG this product is so lit! Best purchase ever fr 🔥",
        "tbh the quality is mid af, wouldn't recommend smh",
        "Yo this is absolutely fire! No cap, it's the goat! 💯",
        "The delivery was quick but the product was trash ngl",
        "It's okay I guess, nothing special tho",
        "This is actually pretty good! Worth the money imo",
        "Worst purchase ever! Total waste, don't buy this",
        "Amazing quality! Super happy with this product",
        "Product is decent but overpriced af",
        "Love it so much! Definitely buying again! 😍"
    ]
    
    labels = [
        "positive", "negative", "positive", "negative", "neutral",
        "positive", "negative", "positive", "negative", "positive"
    ]
    
    return texts, labels


def download_datasets():
    """Download and prepare datasets for training."""
    print("🚀 Starting automatic dataset download and preprocessing...")
    
    # Initialize enhanced preprocessor
    preprocessor = SentimentPreprocessor()
    
    # Download and prepare Amazon Polarity dataset
    print("\n=" * 60)
    print("📥 DOWNLOADING AMAZON POLARITY DATASET")
    print("=" * 60)
    
    try:
        datasets = preprocessor.prepare_training_data(
            dataset_name="amazon_polarity",
            max_samples=10000  # Limit for faster processing
        )
        print("✅ Amazon Polarity dataset ready for training!")
        
        # Show sample processed data
        print("\n📝 Sample processed data:")
        sample_df = datasets['train'].head(3)
        for i, row in sample_df.iterrows():
            print(f"{i+1}. Original: {row['text'][:80]}...")
            print(f"   Processed: {row['processed_text'][:80]}...")
            print(f"   Sentiment: {row['sentiment']}\n")
            
    except Exception as e:
        print(f"❌ Failed to download Amazon Polarity: {e}")
    
    # Download and prepare TweetEval dataset
    print("\n=" * 60)
    print("📥 DOWNLOADING TWEETEVAL DATASET")
    print("=" * 60)
    
    try:
        datasets = preprocessor.prepare_training_data(
            dataset_name="tweet_eval",
            max_samples=5000  # Smaller sample for tweets
        )
        print("✅ TweetEval dataset ready for training!")
        
    except Exception as e:
        print(f"❌ Failed to download TweetEval: {e}")
        print("Note: TweetEval might require additional authentication")
    
    print("\n🎉 Dataset downloading completed!")
    print("📁 Check the 'data/' directory for processed CSV files.")
    print("🚀 Ready to train with: python scripts/train.py")


def test_preprocessing():
    """Test preprocessing pipeline with sample data."""
    print("🧪 Testing preprocessing pipeline...")
    
    # Initialize preprocessor
    preprocessor = SentimentPreprocessor()
    
    # Load sample data
    texts, labels = load_sample_data()
    
    # Define label mapping
    label_mapping = {"negative": 0, "neutral": 1, "positive": 2}
    
    print("Original texts:")
    for i, text in enumerate(texts[:3]):
        print(f"{i+1}. {text}")
    
    print("\nCleaned texts:")
    for i, text in enumerate(texts[:3]):
        cleaned = preprocessor.clean_text(text)
        print(f"{i+1}. {cleaned}")
    
    print("\nSlang normalization examples:")
    slang_examples = [
        "This is absolutely fire! No cap, it's lit af",
        "Tbh this is trash and sus, total mid",
        "Ngl lowkey disappointed, this ain't it"
    ]
    
    for text in slang_examples:
        normalized = preprocessor.normalize_slang(text)
        print(f"Original:   {text}")
        print(f"Normalized: {normalized}\n")
    
    print("\nTokenizing dataset...")
    processed_data = preprocessor.preprocess_dataset(texts, labels, label_mapping)
    
    print(f"Input IDs shape: {processed_data['input_ids'].shape}")
    print(f"Attention mask shape: {processed_data['attention_mask'].shape}")
    print(f"Labels shape: {processed_data['labels'].shape}")
    
    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader = preprocessor.create_data_loaders(
        texts, labels, label_mapping=label_mapping, batch_size=4
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    print("\n✅ Preprocessing pipeline test completed!")


def main():
    """Main function with command-line options."""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--download":
        download_datasets()
    elif len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_preprocessing()
    else:
        print("🎯 Slang-Aware Sentiment Analysis Preprocessor")
        print("=" * 50)
        print("Usage:")
        print("  python scripts/preprocess.py --download    # Download datasets")
        print("  python scripts/preprocess.py --test        # Test preprocessing")
        print("  python scripts/preprocess.py               # Show this help")
        print("\n📁 This will create:")
        print("   data/train.csv           # Training data")
        print("   data/validation.csv      # Validation data")
        print("   data/test.csv           # Test data")
        print("\n🚀 After downloading, train with:")
        print("   python scripts/train.py")


if __name__ == "__main__":
    main()
