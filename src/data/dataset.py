"""
Dataset loader for HAM10000
"""

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from pathlib import Path
import numpy as np

class HAM10000Dataset(Dataset):
    """
    Custom Dataset for HAM10000
    """
    
    def __init__(self, data_dir, transform=None, mode='train'):
        """
        Args:
            data_dir: Path to processed data directory (train/val/test)
            transform: Augmentation pipeline
            mode: 'train', 'val', or 'test'
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.mode = mode
        
        # Get all image paths and labels
        self.image_paths = []
        self.labels = []
        self.class_names = []
        
        # Get class directories
        class_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {d.name: idx for idx, d in enumerate(class_dirs)}
        self.idx_to_class = {idx: d.name for idx, d in enumerate(class_dirs)}
        self.class_names = [d.name for d in class_dirs]
        
        # Collect all images
        for class_dir in class_dirs:
            class_idx = self.class_to_idx[class_dir.name]
            for img_path in class_dir.glob('*.jpg'):
                self.image_paths.append(img_path)
                self.labels.append(class_idx)
        
        print(f"Loaded {len(self.image_paths)} images from {self.data_dir}")
        print(f"Classes: {self.class_names}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_weights(self):
        """
        Calculate class weights for imbalanced dataset
        """
        class_counts = np.bincount(self.labels)
        total = len(self.labels)
        weights = total / (len(class_counts) * class_counts)
        return torch.FloatTensor(weights)

def get_data_loaders(config, train_transform, val_transform):
    """
    Create data loaders for train, val, and test sets
    
    Args:
        config: Configuration dictionary
        train_transform: Training augmentation pipeline
        val_transform: Validation/test augmentation pipeline
    
    Returns:
        train_loader, val_loader, test_loader, class_names
    """
    base_dir = Path(config['dataset']['processed_dir'])
    
    # Create datasets
    train_dataset = HAM10000Dataset(
        base_dir / 'train',
        transform=train_transform,
        mode='train'
    )
    
    val_dataset = HAM10000Dataset(
        base_dir / 'val',
        transform=val_transform,
        mode='val'
    )
    
    test_dataset = HAM10000Dataset(
        base_dir / 'test',
        transform=val_transform,
        mode='test'
    )
    
    # Create data loaders
    batch_size = config['training']['batch_size']
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.class_names
