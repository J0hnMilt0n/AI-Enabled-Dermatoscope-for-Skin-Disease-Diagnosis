"""
Prediction Script for Single Image Inference
"""

import torch
import torch.nn.functional as F
from PIL import Image
import sys
from pathlib import Path
import argparse
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.model import create_model, load_checkpoint
from src.utils.config_loader import load_config, get_class_info
from src.data.augmentation import get_augmentation_pipeline

class SkinDiseasePredictor:
    """
    Predictor class for skin disease classification
    """
    
    def __init__(self, model_path, config=None):
        """
        Args:
            model_path: Path to trained model checkpoint
            config: Configuration dictionary
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load configuration
        if config is None:
            config = load_config()
        self.config = config
        
        # Get class information
        self.class_names, self.class_codes, self.num_classes = get_class_info(config)
        
        # Create class descriptions
        self.class_descriptions = {
            'akiec': 'Actinic Keratoses - Pre-cancerous lesions caused by sun exposure',
            'bcc': 'Basal Cell Carcinoma - Most common type of skin cancer',
            'bkl': 'Benign Keratosis - Non-cancerous skin growths',
            'df': 'Dermatofibroma - Benign skin nodule',
            'mel': 'Melanoma - Dangerous skin cancer requiring immediate attention',
            'nv': 'Melanocytic Nevi - Common moles, usually benign',
            'vasc': 'Vascular Lesions - Blood vessel abnormalities'
        }
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = create_model(config).to(self.device)
        self.model, checkpoint = load_checkpoint(self.model, model_path, self.device)
        self.model.eval()
        
        # Get preprocessing transform
        self.transform = get_augmentation_pipeline(
            self.config,
            mode='val',
            backend='torchvision'
        )
        
        print("✅ Predictor ready!")
    
    def predict(self, image_path, top_k=3):
        """
        Predict disease for a single image
        
        Args:
            image_path: Path to image file
            top_k: Number of top predictions to return
        
        Returns:
            predictions: List of (class_name, probability, description) tuples
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
        
        # Get top-k predictions
        top_probs, top_indices = probabilities[0].topk(top_k)
        
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            class_code = self.class_codes[idx]
            class_name = self.class_names[idx]
            description = self.class_descriptions[class_code]
            
            predictions.append({
                'class_code': class_code,
                'class_name': class_name,
                'probability': prob.item(),
                'confidence': prob.item() * 100,
                'description': description
            })
        
        return predictions
    
    def predict_and_display(self, image_path, top_k=3):
        """
        Predict and display results in a formatted way
        
        Args:
            image_path: Path to image file
            top_k: Number of top predictions to display
        """
        print(f"\n{'='*70}")
        print(f"🔬 SKIN DISEASE PREDICTION")
        print(f"{'='*70}")
        print(f"\n📸 Image: {image_path}\n")
        
        predictions = self.predict(image_path, top_k)
        
        print(f"🎯 Top {top_k} Predictions:\n")
        
        for i, pred in enumerate(predictions, 1):
            print(f"{i}. {pred['class_name']}")
            print(f"   Code: {pred['class_code']}")
            print(f"   Confidence: {pred['confidence']:.2f}%")
            print(f"   Description: {pred['description']}")
            
            # Add risk level for certain conditions
            if pred['class_code'] in ['mel', 'bcc']:
                print(f"   ⚠️ RISK: HIGH - Medical consultation recommended")
            elif pred['class_code'] == 'akiec':
                print(f"   ⚠️ RISK: MEDIUM - Monitor and consult dermatologist")
            else:
                print(f"   ℹ️ RISK: LOW - Regular monitoring advised")
            
            print()
        
        # Primary diagnosis
        primary = predictions[0]
        print(f"{'='*70}")
        print(f"📋 Primary Diagnosis: {primary['class_name']}")
        print(f"🎯 Confidence: {primary['confidence']:.2f}%")
        print(f"{'='*70}")
        
        # Medical disclaimer
        print(f"\n⚕️ MEDICAL DISCLAIMER:")
        print(f"This AI prediction is for research and educational purposes only.")
        print(f"It should NOT replace professional medical diagnosis.")
        print(f"Please consult a qualified dermatologist for accurate diagnosis.")
        
        return predictions
    
    def predict_batch(self, image_paths):
        """
        Predict for multiple images
        
        Args:
            image_paths: List of image paths
        
        Returns:
            List of predictions for each image
        """
        results = []
        
        for image_path in image_paths:
            print(f"\nProcessing: {image_path}")
            predictions = self.predict(image_path)
            results.append({
                'image_path': str(image_path),
                'predictions': predictions
            })
        
        return results
    
    def save_predictions(self, predictions, output_path):
        """
        Save predictions to JSON file
        
        Args:
            predictions: Predictions dictionary
            output_path: Path to save JSON
        """
        with open(output_path, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        print(f"\n💾 Predictions saved to {output_path}")

def main():
    """Main prediction function"""
    parser = argparse.ArgumentParser(description='Predict skin disease from image')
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
        '--top_k',
        type=int,
        default=3,
        help='Number of top predictions to show'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save predictions JSON'
    )
    
    args = parser.parse_args()
    
    # Check if files exist
    if not Path(args.image_path).exists():
        print(f"❌ Image not found: {args.image_path}")
        sys.exit(1)
    
    if not Path(args.model_path).exists():
        print(f"❌ Model not found: {args.model_path}")
        print("\nPlease train a model first using:")
        print("   python src/models/train.py")
        sys.exit(1)
    
    # Create predictor
    predictor = SkinDiseasePredictor(args.model_path)
    
    # Make prediction
    predictions = predictor.predict_and_display(args.image_path, args.top_k)
    
    # Save predictions if output specified
    if args.output:
        predictor.save_predictions(
            {
                'image_path': args.image_path,
                'predictions': predictions
            },
            args.output
        )

if __name__ == "__main__":
    main()
