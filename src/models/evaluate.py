"""
Model Evaluation Script
Comprehensive evaluation of trained model with visualizations
"""

import torch
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.config_loader import load_config, get_class_info
from src.utils.metrics import MetricsTracker
from src.models.model import create_model, load_checkpoint
from src.data.dataset import get_data_loaders
from src.data.augmentation import get_augmentation_pipeline

class ModelEvaluator:
    """
    Evaluate trained model and generate comprehensive reports
    """
    
    def __init__(self, model_path, config=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load configuration
        if config is None:
            config = load_config()
        self.config = config
        
        # Get class information
        self.class_names, self.class_codes, self.num_classes = get_class_info(config)
        
        # Load model
        print(f"\n📥 Loading model from {model_path}...")
        self.model = create_model(config).to(self.device)
        self.model, checkpoint = load_checkpoint(self.model, model_path, self.device)
        self.model.eval()
        
        # Create data loaders
        self._create_data_loaders()
        
        # Create output directory
        self.output_dir = Path('evaluation_results')
        self.output_dir.mkdir(exist_ok=True)
    
    def _create_data_loaders(self):
        """Create data loaders"""
        print("\n📦 Creating data loaders...")
        
        val_transform = get_augmentation_pipeline(
            self.config,
            mode='val',
            backend='torchvision'
        )
        
        _, self.val_loader, self.test_loader, _ = get_data_loaders(
            self.config,
            val_transform,
            val_transform
        )
    
    def evaluate(self, data_loader, split_name='test'):
        """
        Evaluate model on given data loader
        
        Args:
            data_loader: DataLoader to evaluate on
            split_name: Name of split ('val' or 'test')
        
        Returns:
            metrics: Dictionary of metrics
            tracker: MetricsTracker with all predictions
        """
        print(f"\n🔍 Evaluating on {split_name} set...")
        
        tracker = MetricsTracker(self.num_classes, self.class_codes)
        
        with torch.no_grad():
            for images, targets in tqdm(data_loader, desc=f"Evaluating"):
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Get predictions
                _, predicted = outputs.max(1)
                probs = torch.softmax(outputs, dim=1)
                
                # Update tracker
                tracker.update(predicted, targets, probs)
        
        # Compute metrics
        metrics = tracker.compute_metrics()
        
        return metrics, tracker
    
    def print_metrics(self, metrics, split_name='test'):
        """Print formatted metrics"""
        print(f"\n{'='*60}")
        print(f"📊 {split_name.upper()} SET RESULTS")
        print(f"{'='*60}")
        
        print(f"\n🎯 Overall Metrics:")
        print(f"   Accuracy:         {metrics['accuracy']:.4f}")
        print(f"   Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"   Recall (macro):    {metrics['recall_macro']:.4f}")
        print(f"   F1-Score (macro):  {metrics['f1_macro']:.4f}")
        
        if 'auroc_macro' in metrics:
            print(f"   AUROC (macro):     {metrics['auroc_macro']:.4f}")
        
        print(f"\n📈 Per-Class Metrics:")
        print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
        print(f"{'-'*60}")
        
        for i, class_name in enumerate(self.class_codes):
            full_name = self.class_names[i]
            prec = metrics.get(f'precision_{class_name}', 0)
            rec = metrics.get(f'recall_{class_name}', 0)
            f1 = metrics.get(f'f1_{class_name}', 0)
            print(f"{full_name:<20} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f}")
    
    def generate_visualizations(self, tracker, split_name='test'):
        """
        Generate all visualization plots
        
        Args:
            tracker: MetricsTracker with predictions
            split_name: Name of split
        """
        print(f"\n📊 Generating visualizations...")
        
        # Confusion Matrix
        print("   Creating confusion matrix...")
        cm_path = self.output_dir / f'{split_name}_confusion_matrix.png'
        tracker.plot_confusion_matrix(save_path=cm_path, normalize=False)
        plt.close()
        
        # Normalized Confusion Matrix
        cm_norm_path = self.output_dir / f'{split_name}_confusion_matrix_normalized.png'
        tracker.plot_confusion_matrix(save_path=cm_norm_path, normalize=True)
        plt.close()
        
        # ROC Curves
        print("   Creating ROC curves...")
        roc_path = self.output_dir / f'{split_name}_roc_curves.png'
        tracker.plot_roc_curves(save_path=roc_path)
        plt.close()
        
        # Classification Report
        print("   Generating classification report...")
        report = tracker.get_classification_report()
        report_path = self.output_dir / f'{split_name}_classification_report.txt'
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"\n✅ Visualizations saved to {self.output_dir}/")
    
    def plot_prediction_examples(self, data_loader, num_examples=20):
        """
        Plot example predictions with images
        
        Args:
            data_loader: DataLoader to get examples from
            num_examples: Number of examples to plot
        """
        print(f"\n🖼️ Creating prediction examples...")
        
        self.model.eval()
        examples_collected = 0
        
        all_images = []
        all_true_labels = []
        all_pred_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, targets in data_loader:
                images_device = images.to(self.device)
                outputs = self.model(images_device)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                for i in range(len(images)):
                    all_images.append(images[i].cpu())
                    all_true_labels.append(targets[i].item())
                    all_pred_labels.append(predicted[i].item())
                    all_probs.append(probs[i].cpu())
                    
                    examples_collected += 1
                    if examples_collected >= num_examples:
                        break
                
                if examples_collected >= num_examples:
                    break
        
        # Plot examples
        rows = 4
        cols = 5
        fig, axes = plt.subplots(rows, cols, figsize=(20, 16))
        
        for idx, ax in enumerate(axes.flat):
            if idx >= len(all_images):
                ax.axis('off')
                continue
            
            # Denormalize image
            img = all_images[idx]
            mean = torch.tensor(self.config['preprocessing']['normalize_mean']).view(3, 1, 1)
            std = torch.tensor(self.config['preprocessing']['normalize_std']).view(3, 1, 1)
            img = img * std + mean
            img = torch.clamp(img, 0, 1)
            img = img.permute(1, 2, 0).numpy()
            
            true_label = self.class_names[all_true_labels[idx]]
            pred_label = self.class_names[all_pred_labels[idx]]
            confidence = all_probs[idx][all_pred_labels[idx]].item()
            
            # Display image
            ax.imshow(img)
            ax.axis('off')
            
            # Set title with color based on correctness
            is_correct = all_true_labels[idx] == all_pred_labels[idx]
            color = 'green' if is_correct else 'red'
            title = f"True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2%}"
            ax.set_title(title, fontsize=10, color=color, weight='bold')
        
        plt.tight_layout()
        save_path = self.output_dir / 'prediction_examples.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   Saved to {save_path}")
    
    def run_full_evaluation(self):
        """Run complete evaluation pipeline"""
        print("\n" + "="*60)
        print("🔬 COMPREHENSIVE MODEL EVALUATION")
        print("="*60)
        
        # Evaluate on test set
        test_metrics, test_tracker = self.evaluate(self.test_loader, 'test')
        
        # Print metrics
        self.print_metrics(test_metrics, 'test')
        
        # Generate visualizations
        self.generate_visualizations(test_tracker, 'test')
        
        # Plot prediction examples
        self.plot_prediction_examples(self.test_loader, num_examples=20)
        
        print("\n" + "="*60)
        print("✅ EVALUATION COMPLETE!")
        print("="*60)
        print(f"\nResults saved to: {self.output_dir.absolute()}")

def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument(
        '--model_path',
        type=str,
        default='models/checkpoints/best_model.pth',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config file'
    )
    
    args = parser.parse_args()
    
    # Check if model exists
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("\nPlease train a model first using:")
        print("   python src/models/train.py")
        sys.exit(1)
    
    # Load config if provided
    config = None
    if args.config:
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    # Create evaluator and run evaluation
    evaluator = ModelEvaluator(model_path, config)
    evaluator.run_full_evaluation()

if __name__ == "__main__":
    main()
