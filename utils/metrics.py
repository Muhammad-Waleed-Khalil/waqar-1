"""
Custom metrics and utility functions for sentiment analysis evaluation.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd
from typing import List, Dict, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class SentimentMetrics:
    """Custom metrics class for sentiment analysis evaluation."""
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        self.num_classes = len(class_names)
    
    def calculate_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate basic classification metrics."""
        metrics = {
            # Overall metrics
            'accuracy': accuracy_score(y_true, y_pred),
            'macro_precision': precision_score(y_true, y_pred, average='macro'),
            'macro_recall': recall_score(y_true, y_pred, average='macro'),
            'macro_f1': f1_score(y_true, y_pred, average='macro'),
            'weighted_precision': precision_score(y_true, y_pred, average='weighted'),
            'weighted_recall': recall_score(y_true, y_pred, average='weighted'),
            'weighted_f1': f1_score(y_true, y_pred, average='weighted'),
        }
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None)
        recall_per_class = recall_score(y_true, y_pred, average=None)
        f1_per_class = f1_score(y_true, y_pred, average=None)
        
        for i, class_name in enumerate(self.class_names):
            metrics[f'{class_name}_precision'] = precision_per_class[i]
            metrics[f'{class_name}_recall'] = recall_per_class[i]
            metrics[f'{class_name}_f1'] = f1_per_class[i]
        
        return metrics
    
    def calculate_confidence_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                   y_prob: np.ndarray) -> Dict[str, float]:
        """Calculate confidence-based metrics."""
        # Get prediction confidence (max probability)
        confidence = np.max(y_prob, axis=1)
        
        # Calculate accuracy at different confidence thresholds
        confidence_metrics = {}
        thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
        
        for threshold in thresholds:
            high_conf_mask = confidence >= threshold
            if np.sum(high_conf_mask) > 0:
                high_conf_acc = accuracy_score(
                    y_true[high_conf_mask], 
                    y_pred[high_conf_mask]
                )
                confidence_metrics[f'acc_at_conf_{threshold}'] = high_conf_acc
                confidence_metrics[f'samples_at_conf_{threshold}'] = np.sum(high_conf_mask)
            else:
                confidence_metrics[f'acc_at_conf_{threshold}'] = 0.0
                confidence_metrics[f'samples_at_conf_{threshold}'] = 0
        
        # Overall confidence statistics
        confidence_metrics['mean_confidence'] = np.mean(confidence)
        confidence_metrics['std_confidence'] = np.std(confidence)
        confidence_metrics['median_confidence'] = np.median(confidence)
        
        # Confidence calibration (reliability)
        correct_predictions = (y_true == y_pred).astype(int)
        
        # Bin confidence scores and calculate reliability
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        reliability_scores = []
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidence > bin_lower) & (confidence <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = correct_predictions[in_bin].mean()
                avg_confidence_in_bin = confidence[in_bin].mean()
                reliability_scores.append(abs(avg_confidence_in_bin - accuracy_in_bin))
        
        confidence_metrics['expected_calibration_error'] = np.mean(reliability_scores) if reliability_scores else 0.0
        
        return confidence_metrics
    
    def calculate_class_imbalance_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate metrics that account for class imbalance."""
        # Class distribution in true labels
        true_dist = np.bincount(y_true) / len(y_true)
        pred_dist = np.bincount(y_pred) / len(y_pred)
        
        metrics = {}
        
        for i, class_name in enumerate(self.class_names):
            metrics[f'{class_name}_true_proportion'] = true_dist[i]
            metrics[f'{class_name}_pred_proportion'] = pred_dist[i]
            metrics[f'{class_name}_distribution_diff'] = abs(true_dist[i] - pred_dist[i])
        
        # Overall distribution difference
        metrics['total_distribution_diff'] = np.sum(np.abs(true_dist - pred_dist)) / 2
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            normalize: bool = False, save_path: Optional[str] = None) -> plt.Figure:
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   ax=ax)
        
        ax.set_title(title)
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_class_distribution(self, y_true: np.ndarray, y_pred: np.ndarray, 
                              save_path: Optional[str] = None) -> plt.Figure:
        """Plot class distribution comparison."""
        true_counts = np.bincount(y_true)
        pred_counts = np.bincount(y_pred)
        
        x = np.arange(len(self.class_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x - width/2, true_counts, width, label='True', alpha=0.7)
        ax.bar(x + width/2, pred_counts, width, label='Predicted', alpha=0.7)
        
        ax.set_xlabel('Classes')
        ax.set_ylabel('Count')
        ax.set_title('Class Distribution: True vs Predicted')
        ax.set_xticks(x)
        ax.set_xticklabels(self.class_names)
        ax.legend()
        
        # Add percentage labels
        total_true = len(y_true)
        total_pred = len(y_pred)
        
        for i, (true_count, pred_count) in enumerate(zip(true_counts, pred_counts)):
            true_pct = 100 * true_count / total_true
            pred_pct = 100 * pred_count / total_pred
            
            ax.text(i - width/2, true_count + 0.5, f'{true_pct:.1f}%', 
                   ha='center', va='bottom')
            ax.text(i + width/2, pred_count + 0.5, f'{pred_pct:.1f}%', 
                   ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_confidence_distribution(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                   y_prob: np.ndarray, save_path: Optional[str] = None) -> plt.Figure:
        """Plot confidence distribution for correct vs incorrect predictions."""
        confidence = np.max(y_prob, axis=1)
        correct_mask = (y_true == y_pred)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Confidence distribution
        ax1.hist(confidence[correct_mask], bins=20, alpha=0.7, 
                label='Correct', density=True)
        ax1.hist(confidence[~correct_mask], bins=20, alpha=0.7, 
                label='Incorrect', density=True)
        ax1.set_xlabel('Confidence')
        ax1.set_ylabel('Density')
        ax1.set_title('Confidence Distribution')
        ax1.legend()
        
        # Confidence vs Accuracy
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
        
        accuracies = []
        conf_means = []
        
        for i in range(n_bins):
            mask = (confidence >= bin_boundaries[i]) & (confidence < bin_boundaries[i + 1])
            if i == n_bins - 1:  # Include right boundary for last bin
                mask = (confidence >= bin_boundaries[i]) & (confidence <= bin_boundaries[i + 1])
            
            if np.sum(mask) > 0:
                acc = np.mean(correct_mask[mask])
                conf_mean = np.mean(confidence[mask])
                accuracies.append(acc)
                conf_means.append(conf_mean)
            else:
                accuracies.append(0)
                conf_means.append(bin_centers[i])
        
        ax2.plot(conf_means, accuracies, 'bo-', label='Actual')
        ax2.plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
        ax2.set_xlabel('Confidence')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Reliability Diagram')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def generate_detailed_report(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               y_prob: np.ndarray, save_path: Optional[str] = None) -> str:
        """Generate a detailed evaluation report."""
        # Calculate all metrics
        basic_metrics = self.calculate_basic_metrics(y_true, y_pred)
        confidence_metrics = self.calculate_confidence_metrics(y_true, y_pred, y_prob)
        imbalance_metrics = self.calculate_class_imbalance_metrics(y_true, y_pred)
        
        # Generate report
        report = "DETAILED SENTIMENT ANALYSIS EVALUATION REPORT\n"
        report += "=" * 60 + "\n\n"
        
        # Basic Metrics
        report += "1. BASIC CLASSIFICATION METRICS\n"
        report += "-" * 35 + "\n"
        report += f"Accuracy:                {basic_metrics['accuracy']:.4f}\n"
        report += f"Macro F1-score:          {basic_metrics['macro_f1']:.4f}\n"
        report += f"Weighted F1-score:       {basic_metrics['weighted_f1']:.4f}\n"
        report += f"Macro Precision:         {basic_metrics['macro_precision']:.4f}\n"
        report += f"Macro Recall:            {basic_metrics['macro_recall']:.4f}\n\n"
        
        # Per-class metrics
        report += "2. PER-CLASS METRICS\n"
        report += "-" * 20 + "\n"
        report += f"{'Class':<12} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}\n"
        report += "-" * 50 + "\n"
        for class_name in self.class_names:
            precision = basic_metrics[f'{class_name}_precision']
            recall = basic_metrics[f'{class_name}_recall']
            f1 = basic_metrics[f'{class_name}_f1']
            report += f"{class_name:<12} {precision:<10.4f} {recall:<10.4f} {f1:<10.4f}\n"
        report += "\n"
        
        # Confidence metrics
        report += "3. CONFIDENCE ANALYSIS\n"
        report += "-" * 22 + "\n"
        report += f"Mean Confidence:         {confidence_metrics['mean_confidence']:.4f}\n"
        report += f"Std Confidence:          {confidence_metrics['std_confidence']:.4f}\n"
        report += f"Expected Cal. Error:     {confidence_metrics['expected_calibration_error']:.4f}\n\n"
        
        # Confidence thresholds
        report += "Accuracy at Confidence Thresholds:\n"
        for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:
            acc_key = f'acc_at_conf_{threshold}'
            samples_key = f'samples_at_conf_{threshold}'
            if acc_key in confidence_metrics:
                acc = confidence_metrics[acc_key]
                samples = confidence_metrics[samples_key]
                total_samples = len(y_true)
                pct = 100 * samples / total_samples
                report += f"  >= {threshold}: {acc:.4f} ({samples}/{total_samples}, {pct:.1f}%)\n"
        report += "\n"
        
        # Class distribution
        report += "4. CLASS DISTRIBUTION ANALYSIS\n"
        report += "-" * 30 + "\n"
        report += f"{'Class':<12} {'True %':<10} {'Pred %':<10} {'Diff':<10}\n"
        report += "-" * 45 + "\n"
        for class_name in self.class_names:
            true_prop = imbalance_metrics[f'{class_name}_true_proportion'] * 100
            pred_prop = imbalance_metrics[f'{class_name}_pred_proportion'] * 100
            diff = imbalance_metrics[f'{class_name}_distribution_diff'] * 100
            report += f"{class_name:<12} {true_prop:<10.1f} {pred_prop:<10.1f} {diff:<10.1f}\n"
        
        total_diff = imbalance_metrics['total_distribution_diff'] * 100
        report += f"\nTotal Distribution Difference: {total_diff:.2f}%\n\n"
        
        # Classification report
        report += "5. SKLEARN CLASSIFICATION REPORT\n"
        report += "-" * 33 + "\n"
        report += classification_report(y_true, y_pred, target_names=self.class_names, digits=4)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
        
        return report


def calculate_slang_awareness_metrics(predictions: List[Dict], slang_terms: List[str]) -> Dict[str, float]:
    """Calculate metrics specific to slang awareness."""
    slang_metrics = {
        'total_slang_samples': 0,
        'correct_slang_predictions': 0,
        'slang_accuracy': 0.0,
        'slang_confidence_mean': 0.0
    }
    
    slang_confidences = []
    slang_correct = 0
    slang_total = 0
    
    for pred in predictions:
        text = pred['text'].lower()
        # Check if text contains any slang terms
        contains_slang = any(term in text for term in slang_terms)
        
        if contains_slang:
            slang_total += 1
            slang_confidences.append(pred['confidence'])
            
            # Assuming we have ground truth in pred['true_sentiment']
            if 'true_sentiment' in pred and pred['sentiment'] == pred['true_sentiment']:
                slang_correct += 1
    
    if slang_total > 0:
        slang_metrics['total_slang_samples'] = slang_total
        slang_metrics['correct_slang_predictions'] = slang_correct
        slang_metrics['slang_accuracy'] = slang_correct / slang_total
        slang_metrics['slang_confidence_mean'] = np.mean(slang_confidences)
    
    return slang_metrics


def compare_models(model_results: Dict[str, Dict]) -> pd.DataFrame:
    """Compare multiple model results."""
    comparison_data = []
    
    for model_name, results in model_results.items():
        row = {'Model': model_name}
        row.update(results)
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    return df


def plot_training_curves(train_losses: List[float], val_losses: List[float],
                        train_accs: List[float], val_accs: List[float],
                        save_path: Optional[str] = None) -> plt.Figure:
    """Plot training curves."""
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Loss curves
    ax1.plot(epochs, train_losses, 'bo-', label='Training Loss')
    ax1.plot(epochs, val_losses, 'ro-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax2.plot(epochs, train_accs, 'bo-', label='Training Accuracy')
    ax2.plot(epochs, val_accs, 'ro-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig
