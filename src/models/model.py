"""
CNN Model Architecture for Skin Disease Classification
Supports multiple backbone architectures with transfer learning
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    efficientnet_b0, efficientnet_b2,
    resnet50, resnet101,
    densenet121, densenet169,
    EfficientNet_B0_Weights, EfficientNet_B2_Weights,
    ResNet50_Weights, ResNet101_Weights,
    DenseNet121_Weights, DenseNet169_Weights
)

class SkinDiseaseClassifier(nn.Module):
    """
    Transfer learning based classifier for skin disease detection
    """
    
    def __init__(self, config):
        super(SkinDiseaseClassifier, self).__init__()
        
        self.config = config
        self.num_classes = config['model']['num_classes']
        self.architecture = config['model']['architecture']
        self.pretrained = config['model']['pretrained']
        self.dropout_rate = config['model']['dropout_rate']
        self.hidden_dim = config['model']['classifier_hidden_dim']
        
        # Load backbone
        self.backbone, self.feature_dim = self._load_backbone()
        
        # Build classifier head
        self.classifier = self._build_classifier()
        
        # Initialize weights
        self._initialize_weights()
    
    def _load_backbone(self):
        """
        Load pretrained backbone architecture
        """
        print(f"Loading {self.architecture} backbone (pretrained={self.pretrained})...")
        
        if 'efficientnet_b0' in self.architecture:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if self.pretrained else None
            model = efficientnet_b0(weights=weights)
            feature_dim = model.classifier[1].in_features
            model.classifier = nn.Identity()
            
        elif 'efficientnet_b2' in self.architecture:
            weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if self.pretrained else None
            model = efficientnet_b2(weights=weights)
            feature_dim = model.classifier[1].in_features
            model.classifier = nn.Identity()
            
        elif 'resnet50' in self.architecture:
            weights = ResNet50_Weights.IMAGENET1K_V2 if self.pretrained else None
            model = resnet50(weights=weights)
            feature_dim = model.fc.in_features
            model.fc = nn.Identity()
            
        elif 'resnet101' in self.architecture:
            weights = ResNet101_Weights.IMAGENET1K_V2 if self.pretrained else None
            model = resnet101(weights=weights)
            feature_dim = model.fc.in_features
            model.fc = nn.Identity()
            
        elif 'densenet121' in self.architecture:
            weights = DenseNet121_Weights.IMAGENET1K_V1 if self.pretrained else None
            model = densenet121(weights=weights)
            feature_dim = model.classifier.in_features
            model.classifier = nn.Identity()
            
        elif 'densenet169' in self.architecture:
            weights = DenseNet169_Weights.IMAGENET1K_V1 if self.pretrained else None
            model = densenet169(weights=weights)
            feature_dim = model.classifier.in_features
            model.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
        
        print(f"✅ Backbone loaded with feature dimension: {feature_dim}")
        return model, feature_dim
    
    def _build_classifier(self):
        """
        Build custom classifier head
        """
        return nn.Sequential(
            nn.Dropout(self.dropout_rate / 2),
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.num_classes)
        )
    
    def _initialize_weights(self):
        """
        Initialize classifier weights
        """
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            logits: Output logits [B, num_classes]
        """
        # Extract features
        features = self.backbone(x)
        
        # Classify
        logits = self.classifier(features)
        
        return logits
    
    def extract_features(self, x):
        """
        Extract features without classification
        
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            features: Feature tensor [B, feature_dim]
        """
        return self.backbone(x)
    
    def freeze_backbone(self):
        """
        Freeze backbone for transfer learning
        """
        print("Freezing backbone layers...")
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self, num_layers=None):
        """
        Unfreeze backbone layers for fine-tuning
        
        Args:
            num_layers: Number of layers to unfreeze from the end (None = all)
        """
        print(f"Unfreezing backbone layers (num_layers={num_layers})...")
        
        if num_layers is None:
            # Unfreeze all
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # Unfreeze last N layers
            all_params = list(self.backbone.parameters())
            for param in all_params[-num_layers:]:
                param.requires_grad = True
    
    def get_trainable_params(self):
        """
        Get count of trainable parameters
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params
        }

class EnsembleClassifier(nn.Module):
    """
    Ensemble of multiple models for improved performance
    """
    
    def __init__(self, models_list):
        super(EnsembleClassifier, self).__init__()
        self.models = nn.ModuleList(models_list)
    
    def forward(self, x):
        """
        Forward pass through all models and average predictions
        """
        outputs = []
        for model in self.models:
            outputs.append(model(x))
        
        # Average predictions
        avg_output = torch.stack(outputs).mean(dim=0)
        return avg_output

def create_model(config):
    """
    Factory function to create model
    
    Args:
        config: Configuration dictionary
    
    Returns:
        model: SkinDiseaseClassifier instance
    """
    model = SkinDiseaseClassifier(config)
    
    # Print model info
    params = model.get_trainable_params()
    print(f"\n📊 Model Statistics:")
    print(f"   Total parameters: {params['total']:,}")
    print(f"   Trainable parameters: {params['trainable']:,}")
    print(f"   Frozen parameters: {params['frozen']:,}")
    
    return model

def load_checkpoint(model, checkpoint_path, device='cuda'):
    """
    Load model from checkpoint
    
    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        model: Loaded model
        checkpoint: Checkpoint dictionary
    """
    print(f"Loading checkpoint from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"✅ Checkpoint loaded (epoch {checkpoint.get('epoch', 'unknown')})")
    
    return model, checkpoint

if __name__ == "__main__":
    # Test model creation
    import yaml
    from pathlib import Path
    
    # Load config
    config_path = Path(__file__).parent.parent.parent / 'config' / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create model
    print("Creating model...")
    model = create_model(config)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test feature extraction
    features = model.extract_features(dummy_input)
    print(f"Feature shape: {features.shape}")
    
    print("\n✅ Model tests passed!")
