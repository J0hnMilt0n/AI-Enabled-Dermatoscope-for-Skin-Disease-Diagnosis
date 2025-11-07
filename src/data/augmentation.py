"""
Data Augmentation Module
Defines augmentation pipelines for training and validation
"""

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image

class HAM10000Augmentation:
    """
    Augmentation pipeline for HAM10000 dataset
    Supports both torchvision and albumentations
    """
    
    def __init__(self, config, mode='train', backend='torchvision'):
        """
        Args:
            config: Configuration dictionary
            mode: 'train', 'val', or 'test'
            backend: 'torchvision' or 'albumentations'
        """
        self.config = config
        self.mode = mode
        self.backend = backend
        
        self.image_size = config['preprocessing']['image_size']
        self.mean = config['preprocessing']['normalize_mean']
        self.std = config['preprocessing']['normalize_std']
        
        if backend == 'torchvision':
            self.transform = self._get_torchvision_transforms()
        else:
            self.transform = self._get_albumentations_transforms()
    
    def _get_torchvision_transforms(self):
        """
        Get torchvision transformation pipeline
        """
        if self.mode == 'train':
            return transforms.Compose([
                transforms.Resize(self.image_size[0] + 32),
                transforms.RandomResizedCrop(
                    self.image_size[0],
                    scale=(0.8, 1.0),
                    ratio=(0.9, 1.1)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),
                    scale=(0.9, 1.1),
                    shear=5
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
                transforms.RandomErasing(p=0.3, scale=(0.02, 0.1))
            ])
        else:
            # Validation and test
            return transforms.Compose([
                transforms.Resize(self.image_size[0]),
                transforms.CenterCrop(self.image_size[0]),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std)
            ])
    
    def _get_albumentations_transforms(self):
        """
        Get albumentations transformation pipeline
        More advanced augmentations for dermatoscopic images
        """
        if self.mode == 'train':
            return A.Compose([
                # Resize and crop
                A.Resize(self.image_size[0], self.image_size[1]),
                A.RandomResizedCrop(
                    height=self.image_size[0],
                    width=self.image_size[1],
                    scale=(0.8, 1.0),
                    ratio=(0.9, 1.1),
                    p=1.0
                ),
                
                # Geometric transformations
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=20, p=0.7),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                
                # Color augmentations
                A.OneOf([
                    A.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.1,
                        p=1.0
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=20,
                        sat_shift_limit=30,
                        val_shift_limit=20,
                        p=1.0
                    ),
                ], p=0.7),
                
                # Contrast enhancement (important for dermoscopy)
                A.OneOf([
                    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
                    A.Equalize(p=1.0),
                ], p=0.3),
                
                # Noise and blur
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MedianBlur(blur_limit=3, p=1.0),
                ], p=0.2),
                
                # Cutout/CoarseDropout
                A.CoarseDropout(
                    max_holes=8,
                    max_height=self.image_size[0] // 8,
                    max_width=self.image_size[1] // 8,
                    min_holes=1,
                    fill_value=0,
                    p=0.3
                ),
                
                # Normalize and convert to tensor
                A.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Validation and test - minimal augmentation
            return A.Compose([
                A.Resize(self.image_size[0], self.image_size[1]),
                A.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def __call__(self, image):
        """
        Apply transformation to image
        
        Args:
            image: PIL Image or numpy array
        
        Returns:
            Transformed tensor
        """
        if self.backend == 'torchvision':
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            return self.transform(image)
        else:
            if isinstance(image, Image.Image):
                image = np.array(image)
            transformed = self.transform(image=image)
            return transformed['image']

class MixUp:
    """
    MixUp augmentation for improving generalization
    Zhang et al. "mixup: Beyond Empirical Risk Minimization" (2017)
    """
    
    def __init__(self, alpha=0.2):
        self.alpha = alpha
    
    def __call__(self, batch_x, batch_y):
        """
        Apply MixUp to a batch
        
        Args:
            batch_x: Tensor of images [B, C, H, W]
            batch_y: Tensor of labels [B]
        
        Returns:
            Mixed images and labels
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = batch_x.size(0)
        index = torch.randperm(batch_size).to(batch_x.device)
        
        mixed_x = lam * batch_x + (1 - lam) * batch_x[index]
        y_a, y_b = batch_y, batch_y[index]
        
        return mixed_x, y_a, y_b, lam

class CutMix:
    """
    CutMix augmentation for improved localization
    Yun et al. "CutMix: Regularization Strategy to Train Strong Classifiers" (2019)
    """
    
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    
    def __call__(self, batch_x, batch_y):
        """
        Apply CutMix to a batch
        
        Args:
            batch_x: Tensor of images [B, C, H, W]
            batch_y: Tensor of labels [B]
        
        Returns:
            CutMix images and labels
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = batch_x.size(0)
        index = torch.randperm(batch_size).to(batch_x.device)
        
        # Get random box
        _, _, H, W = batch_x.shape
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        # Random center
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        # Bounding box
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # Apply CutMix
        mixed_x = batch_x.clone()
        mixed_x[:, :, bby1:bby2, bbx1:bbx2] = batch_x[index, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda to exactly match pixel ratio
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        y_a, y_b = batch_y, batch_y[index]
        
        return mixed_x, y_a, y_b, lam

def get_augmentation_pipeline(config, mode='train', backend='torchvision'):
    """
    Factory function to get augmentation pipeline
    
    Args:
        config: Configuration dictionary
        mode: 'train', 'val', or 'test'
        backend: 'torchvision' or 'albumentations'
    
    Returns:
        Augmentation transform
    """
    return HAM10000Augmentation(config, mode, backend)

if __name__ == "__main__":
    # Test augmentation pipeline
    import yaml
    from pathlib import Path
    
    # Load config
    config_path = Path(__file__).parent.parent.parent / 'config' / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create dummy image
    dummy_image = Image.new('RGB', (600, 450), color='red')
    
    # Test torchvision
    print("Testing torchvision augmentation...")
    aug_torch = get_augmentation_pipeline(config, mode='train', backend='torchvision')
    result = aug_torch(dummy_image)
    print(f"Output shape: {result.shape}")
    
    # Test albumentations
    print("\nTesting albumentations augmentation...")
    aug_alb = get_augmentation_pipeline(config, mode='train', backend='albumentations')
    result = aug_alb(dummy_image)
    print(f"Output shape: {result.shape}")
    
    print("\n✅ Augmentation tests passed!")
