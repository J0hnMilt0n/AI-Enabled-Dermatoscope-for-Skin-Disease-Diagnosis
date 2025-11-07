"""
Training Script for Skin Disease Classification Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from pathlib import Path
import sys
from tqdm import tqdm
import time
from datetime import datetime
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.config_loader import load_config, get_class_info
from src.utils.metrics import MetricsTracker, AverageMeter
from src.models.model import create_model
from src.data.dataset import get_data_loaders
from src.data.augmentation import get_augmentation_pipeline, MixUp, CutMix

class Trainer:
    """
    Trainer class for model training and validation
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Get class information
        self.class_names, self.class_codes, self.num_classes = get_class_info(config)
        
        # Create data loaders
        self._create_data_loaders()
        
        # Create model
        self.model = create_model(config).to(self.device)
        
        # Setup loss function
        self.criterion = self._setup_loss()
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Setup scheduler
        self.scheduler = self._setup_scheduler()
        
        # Mixed precision training
        self.use_amp = config['training']['mixed_precision']
        self.scaler = GradScaler() if self.use_amp else None
        
        # Training state
        self.current_epoch = 0
        self.best_val_metric = 0.0
        self.train_history = []
        self.val_history = []
        
        # Setup directories
        self.save_dir = Path(config['training']['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Augmentation strategies
        self.use_mixup = False  # Can be enabled
        self.use_cutmix = False  # Can be enabled
        if self.use_mixup:
            self.mixup = MixUp(alpha=0.2)
        if self.use_cutmix:
            self.cutmix = CutMix(alpha=1.0)
    
    def _create_data_loaders(self):
        """Create train, validation, and test data loaders"""
        print("\n📦 Creating data loaders...")
        
        # Get augmentation pipelines
        train_transform = get_augmentation_pipeline(
            self.config,
            mode='train',
            backend='torchvision'
        )
        val_transform = get_augmentation_pipeline(
            self.config,
            mode='val',
            backend='torchvision'
        )
        
        # Create loaders
        self.train_loader, self.val_loader, self.test_loader, _ = get_data_loaders(
            self.config,
            train_transform,
            val_transform
        )
        
        print(f"✅ Data loaders ready")
        print(f"   Train batches: {len(self.train_loader)}")
        print(f"   Val batches: {len(self.val_loader)}")
        print(f"   Test batches: {len(self.test_loader)}")
    
    def _setup_loss(self):
        """Setup loss function"""
        loss_config = self.config['training']['loss']
        loss_type = loss_config['type']
        
        # Get class weights if needed
        if loss_config.get('class_weights', False):
            print("\n⚖️ Computing class weights...")
            class_weights = self.train_loader.dataset.get_class_weights()
            class_weights = class_weights.to(self.device)
            print(f"Class weights: {class_weights}")
        else:
            class_weights = None
        
        if loss_type == 'CrossEntropyLoss':
            label_smoothing = loss_config.get('label_smoothing', 0.0)
            criterion = nn.CrossEntropyLoss(
                weight=class_weights,
                label_smoothing=label_smoothing
            )
        else:
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        print(f"✅ Loss function: {loss_type}")
        return criterion
    
    def _setup_optimizer(self):
        """Setup optimizer"""
        opt_name = self.config['training']['optimizer']
        lr = self.config['training']['learning_rate']
        weight_decay = self.config['training']['weight_decay']
        
        if opt_name == 'Adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif opt_name == 'AdamW':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif opt_name == 'SGD':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        print(f"✅ Optimizer: {opt_name} (lr={lr})")
        return optimizer
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler"""
        scheduler_config = self.config['training']['scheduler']
        scheduler_type = scheduler_config['type']
        
        if scheduler_type == 'CosineAnnealingLR':
            T_max = scheduler_config['T_max']
            eta_min = scheduler_config['eta_min']
            scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=T_max,
                eta_min=eta_min
            )
        elif scheduler_type == 'StepLR':
            step_size = scheduler_config.get('step_size', 10)
            gamma = scheduler_config.get('gamma', 0.1)
            scheduler = StepLR(
                self.optimizer,
                step_size=step_size,
                gamma=gamma
            )
        elif scheduler_type == 'ReduceLROnPlateau':
            scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                verbose=True
            )
        else:
            scheduler = None
        
        print(f"✅ Scheduler: {scheduler_type}")
        return scheduler
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        
        losses = AverageMeter()
        tracker = MetricsTracker(self.num_classes, self.class_codes)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass with mixed precision
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
            
            # Compute predictions
            _, predicted = outputs.max(1)
            probs = torch.softmax(outputs, dim=1)
            
            # Update metrics
            losses.update(loss.item(), images.size(0))
            tracker.update(predicted, targets, probs, loss.item())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        # Compute epoch metrics
        metrics = tracker.compute_metrics()
        metrics['loss'] = losses.avg
        
        return metrics
    
    def validate(self):
        """Validate model"""
        self.model.eval()
        
        losses = AverageMeter()
        tracker = MetricsTracker(self.num_classes, self.class_codes)
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1} [Val]")
            
            for images, targets in pbar:
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                if self.use_amp:
                    with autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, targets)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)
                
                # Compute predictions
                _, predicted = outputs.max(1)
                probs = torch.softmax(outputs, dim=1)
                
                # Update metrics
                losses.update(loss.item(), images.size(0))
                tracker.update(predicted, targets, probs, loss.item())
                
                pbar.set_postfix({'loss': f'{losses.avg:.4f}'})
        
        # Compute epoch metrics
        metrics = tracker.compute_metrics()
        metrics['loss'] = losses.avg
        
        return metrics, tracker
    
    def save_checkpoint(self, metrics, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = self.save_dir / 'last_checkpoint.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.save_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"💾 Best model saved (val_f1={metrics['f1_weighted']:.4f})")
    
    def train(self):
        """Main training loop"""
        num_epochs = self.config['training']['num_epochs']
        early_stopping_patience = self.config['training']['early_stopping']['patience']
        
        print("\n" + "="*60)
        print("🚀 Starting Training")
        print("="*60)
        
        best_metric = 0.0
        patience_counter = 0
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics, val_tracker = self.validate()
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Track history
            self.train_history.append(train_metrics)
            self.val_history.append(val_metrics)
            
            epoch_time = time.time() - epoch_start
            
            # Print epoch summary
            print(f"\n📊 Epoch {epoch+1}/{num_epochs} Summary ({epoch_time:.1f}s):")
            print(f"   Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1_weighted']:.4f}")
            print(f"   Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1_weighted']:.4f}")
            
            # Check if best model
            current_metric = val_metrics['f1_weighted']
            is_best = current_metric > best_metric
            
            if is_best:
                best_metric = current_metric
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(val_metrics, is_best=is_best)
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\n⏹️ Early stopping triggered after {epoch+1} epochs")
                break
        
        print("\n" + "="*60)
        print("✅ Training Complete!")
        print("="*60)
        print(f"Best validation F1: {best_metric:.4f}")
        
        # Save training history
        history_path = self.save_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump({
                'train': self.train_history,
                'val': self.val_history
            }, f, indent=2)
        print(f"📊 Training history saved to {history_path}")

def main():
    """Main training function"""
    print("="*60)
    print("   Skin Disease Classification - Training")
    print("="*60)
    
    # Load configuration
    config = load_config()
    
    # Create trainer
    trainer = Trainer(config)
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
