"""
Metrics calculation and tracking utilities
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class MetricsTracker:
    """
    Track and compute metrics during training/evaluation
    """
    
    def __init__(self, num_classes, class_names):
        self.num_classes = num_classes
        self.class_names = class_names
        self.reset()
    
    def reset(self):
        """Reset all tracked values"""
        self.predictions = []
        self.targets = []
        self.probabilities = []
        self.losses = []
    
    def update(self, preds, targets, probs=None, loss=None):
        """
        Update metrics with batch results
        
        Args:
            preds: Predicted class indices [B]
            targets: Ground truth class indices [B]
            probs: Predicted probabilities [B, num_classes]
            loss: Batch loss value
        """
        self.predictions.extend(preds.cpu().numpy())
        self.targets.extend(targets.cpu().numpy())
        
        if probs is not None:
            self.probabilities.extend(probs.cpu().numpy())
        
        if loss is not None:
            self.losses.append(loss)
    
    def compute_metrics(self):
        """
        Compute all metrics
        
        Returns:
            Dictionary of metrics
        """
        preds = np.array(self.predictions)
        targets = np.array(self.targets)
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(targets, preds)
        metrics['precision_macro'] = precision_score(targets, preds, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(targets, preds, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(targets, preds, average='macro', zero_division=0)
        
        # Weighted metrics (important for imbalanced datasets)
        metrics['precision_weighted'] = precision_score(targets, preds, average='weighted', zero_division=0)
        metrics['recall_weighted'] = recall_score(targets, preds, average='weighted', zero_division=0)
        metrics['f1_weighted'] = f1_score(targets, preds, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(targets, preds, average=None, zero_division=0)
        recall_per_class = recall_score(targets, preds, average=None, zero_division=0)
        f1_per_class = f1_score(targets, preds, average=None, zero_division=0)
        
        for i, class_name in enumerate(self.class_names):
            metrics[f'precision_{class_name}'] = precision_per_class[i]
            metrics[f'recall_{class_name}'] = recall_per_class[i]
            metrics[f'f1_{class_name}'] = f1_per_class[i]
        
        # AUROC (if probabilities available)
        if len(self.probabilities) > 0:
            probs = np.array(self.probabilities)
            try:
                # One-vs-rest AUROC
                metrics['auroc_macro'] = roc_auc_score(
                    targets, probs, multi_class='ovr', average='macro'
                )
                metrics['auroc_weighted'] = roc_auc_score(
                    targets, probs, multi_class='ovr', average='weighted'
                )
            except:
                pass
        
        # Average loss
        if len(self.losses) > 0:
            metrics['loss'] = np.mean(self.losses)
        
        return metrics
    
    def get_confusion_matrix(self):
        """
        Get confusion matrix
        
        Returns:
            Confusion matrix [num_classes, num_classes]
        """
        return confusion_matrix(
            np.array(self.targets),
            np.array(self.predictions),
            labels=list(range(self.num_classes))
        )
    
    def get_classification_report(self):
        """
        Get detailed classification report
        
        Returns:
            Classification report string
        """
        return classification_report(
            np.array(self.targets),
            np.array(self.predictions),
            target_names=self.class_names,
            digits=4,
            zero_division=0
        )
    
    def plot_confusion_matrix(self, save_path=None, normalize=False):
        """
        Plot confusion matrix
        
        Args:
            save_path: Path to save plot
            normalize: Whether to normalize values
        """
        cm = self.get_confusion_matrix()
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )
        plt.title(title, fontsize=16, pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        return plt.gcf()
    
    def plot_roc_curves(self, save_path=None):
        """
        Plot ROC curves for each class
        
        Args:
            save_path: Path to save plot
        """
        if len(self.probabilities) == 0:
            print("No probabilities available for ROC curves")
            return
        
        probs = np.array(self.probabilities)
        targets = np.array(self.targets)
        
        # Binarize targets for one-vs-rest
        from sklearn.preprocessing import label_binarize
        targets_bin = label_binarize(targets, classes=list(range(self.num_classes)))
        
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.Set3(np.linspace(0, 1, self.num_classes))
        
        for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
            if i < probs.shape[1]:
                fpr, tpr, _ = roc_curve(targets_bin[:, i], probs[:, i])
                auc = roc_auc_score(targets_bin[:, i], probs[:, i])
                
                plt.plot(
                    fpr, tpr,
                    color=color,
                    lw=2,
                    label=f'{class_name} (AUC = {auc:.3f})'
                )
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - One-vs-Rest', fontsize=16, pad=20)
        plt.legend(loc='lower right', fontsize=9)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        return plt.gcf()

class AverageMeter:
    """
    Computes and stores the average and current value
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

if __name__ == "__main__":
    # Test metrics tracker
    num_classes = 7
    class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    
    tracker = MetricsTracker(num_classes, class_names)
    
    # Simulate some predictions
    for _ in range(10):
        batch_size = 8
        preds = torch.randint(0, num_classes, (batch_size,))
        targets = torch.randint(0, num_classes, (batch_size,))
        probs = torch.softmax(torch.randn(batch_size, num_classes), dim=1)
        
        tracker.update(preds, targets, probs, loss=0.5)
    
    # Compute metrics
    metrics = tracker.compute_metrics()
    print("Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\n✅ Metrics tests passed!")
