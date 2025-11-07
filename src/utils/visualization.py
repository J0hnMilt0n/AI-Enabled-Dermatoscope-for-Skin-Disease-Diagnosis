"""
Visualization utilities for data and results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import pandas as pd

def plot_training_history(history_path, save_path=None):
    """
    Plot training history (loss and metrics)
    
    Args:
        history_path: Path to training_history.json
        save_path: Path to save plot
    """
    import json
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    train_history = history['train']
    val_history = history['val']
    
    epochs = range(1, len(train_history) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss
    axes[0, 0].plot(epochs, [h['loss'] for h in train_history], 'b-', label='Train')
    axes[0, 0].plot(epochs, [h['loss'] for h in val_history], 'r-', label='Validation')
    axes[0, 0].set_title('Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, [h['accuracy'] for h in train_history], 'b-', label='Train')
    axes[0, 1].plot(epochs, [h['accuracy'] for h in val_history], 'r-', label='Validation')
    axes[0, 1].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # F1 Score
    axes[1, 0].plot(epochs, [h['f1_weighted'] for h in train_history], 'b-', label='Train')
    axes[1, 0].plot(epochs, [h['f1_weighted'] for h in val_history], 'r-', label='Validation')
    axes[1, 0].set_title('F1 Score (Weighted)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Precision and Recall
    axes[1, 1].plot(epochs, [h['precision_weighted'] for h in val_history], 'g-', label='Precision')
    axes[1, 1].plot(epochs, [h['recall_weighted'] for h in val_history], 'orange', label='Recall')
    axes[1, 1].set_title('Precision & Recall (Validation)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    return fig

def plot_class_distribution(metadata_path, save_path=None):
    """
    Plot class distribution in dataset
    
    Args:
        metadata_path: Path to metadata CSV
        save_path: Path to save plot
    """
    df = pd.read_csv(metadata_path)
    
    # Find diagnosis column
    diagnosis_col = None
    for col in ['dx', 'diagnosis', 'label', 'class']:
        if col in df.columns:
            diagnosis_col = col
            break
    
    if not diagnosis_col:
        print("No diagnosis column found")
        return
    
    # Count classes
    class_counts = df[diagnosis_col].value_counts()
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
    bars = ax.bar(range(len(class_counts)), class_counts.values, color=colors)
    
    ax.set_xticks(range(len(class_counts)))
    ax.set_xticklabels(class_counts.index, rotation=45, ha='right')
    ax.set_ylabel('Number of Images', fontsize=12)
    ax.set_title('Class Distribution in Dataset', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to {save_path}")
    
    return fig

if __name__ == "__main__":
    # Example usage
    print("Visualization utilities loaded")
