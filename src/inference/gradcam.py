"""
Grad-CAM Visualization for Model Interpretability
Shows which regions of the skin lesion the model focuses on
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.model import create_model, load_checkpoint
from src.utils.config_loader import load_config, get_class_info
from src.data.augmentation import get_augmentation_pipeline

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping
    """
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: Trained model
            target_layer: Layer to compute gradients from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Class Activation Map
        
        Args:
            input_image: Input tensor [1, C, H, W]
            target_class: Target class index (None = predicted class)
        
        Returns:
            cam: Class activation map
            prediction: Predicted class
            confidence: Prediction confidence
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        # Get predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Get prediction confidence
        probs = F.softmax(output, dim=1)
        confidence = probs[0, target_class].item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Compute CAM
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # [C]
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU and normalize
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, target_class, confidence
    
    def visualize(self, image, cam, save_path=None):
        """
        Visualize CAM overlayed on image
        
        Args:
            image: Original image (PIL or numpy array)
            cam: Class activation map
            save_path: Path to save visualization
        
        Returns:
            Visualization figure
        """
        # Convert image to numpy if needed
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image
        
        # Resize CAM to image size
        h, w = image_np.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay heatmap on image
        overlay = heatmap * 0.4 + image_np * 0.6
        overlay = np.uint8(overlay)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image_np)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(cam_resized, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        return fig

class GradCAMVisualizer:
    """
    High-level interface for Grad-CAM visualization
    """
    
    def __init__(self, model_path, config=None):
        """
        Args:
            model_path: Path to trained model checkpoint
            config: Configuration dictionary
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load configuration
        if config is None:
            config = load_config()
        self.config = config
        
        # Get class information
        self.class_names, self.class_codes, self.num_classes = get_class_info(config)
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = create_model(config).to(self.device)
        self.model, _ = load_checkpoint(self.model, model_path, self.device)
        self.model.eval()
        
        # Get target layer for Grad-CAM
        self.target_layer = self._get_target_layer()
        
        # Create Grad-CAM
        self.grad_cam = GradCAM(self.model, self.target_layer)
        
        # Get preprocessing transform
        self.transform = get_augmentation_pipeline(
            self.config,
            mode='val',
            backend='torchvision'
        )
    
    def _get_target_layer(self):
        """Get the target layer for Grad-CAM"""
        # For most CNNs, we want the last convolutional layer
        architecture = self.config['model']['architecture']
        
        if 'efficientnet' in architecture:
            # Last convolutional block
            return self.model.backbone.features[-1]
        elif 'resnet' in architecture:
            # Last layer before average pooling
            return self.model.backbone.layer4[-1].conv3
        elif 'densenet' in architecture:
            # Last dense block
            return self.model.backbone.features[-1]
        else:
            raise ValueError(f"Unsupported architecture for Grad-CAM: {architecture}")
    
    def visualize_image(self, image_path, save_path=None, target_class=None):
        """
        Generate Grad-CAM visualization for an image
        
        Args:
            image_path: Path to image file
            save_path: Path to save visualization
            target_class: Target class index (None = predicted class)
        
        Returns:
            prediction: Predicted class name
            confidence: Prediction confidence
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Generate CAM
        cam, pred_class, confidence = self.grad_cam.generate_cam(
            image_tensor,
            target_class=target_class
        )
        
        # Get class name
        pred_name = self.class_names[pred_class]
        
        # Create visualization
        if save_path is None:
            save_path = Path('gradcam_output') / f'{Path(image_path).stem}_gradcam.png'
            save_path.parent.mkdir(exist_ok=True)
        
        fig = self.grad_cam.visualize(image, cam, save_path)
        
        # Add prediction info to figure
        fig.suptitle(
            f'Prediction: {pred_name} (Confidence: {confidence:.2%})',
            fontsize=14,
            weight='bold'
        )
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n🔍 Grad-CAM Analysis:")
        print(f"   Image: {image_path}")
        print(f"   Prediction: {pred_name}")
        print(f"   Confidence: {confidence:.2%}")
        print(f"   Visualization: {save_path}")
        
        return pred_name, confidence

def main():
    """Main function for Grad-CAM visualization"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate Grad-CAM visualizations')
    parser.add_argument(
        '--image_path',
        type=str,
        required=True,
        help='Path to input image'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default='models/checkpoints/best_model.pth',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default=None,
        help='Path to save visualization'
    )
    
    args = parser.parse_args()
    
    # Check if files exist
    if not Path(args.image_path).exists():
        print(f"❌ Image not found: {args.image_path}")
        sys.exit(1)
    
    if not Path(args.model_path).exists():
        print(f"❌ Model not found: {args.model_path}")
        sys.exit(1)
    
    # Create visualizer
    visualizer = GradCAMVisualizer(args.model_path)
    
    # Generate visualization
    visualizer.visualize_image(
        args.image_path,
        save_path=args.output_path
    )

if __name__ == "__main__":
    main()
