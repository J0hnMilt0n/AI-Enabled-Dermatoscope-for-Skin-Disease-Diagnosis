"""
Flask Web Application for Skin Disease Prediction
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os
import sys
from pathlib import Path
import torch
from PIL import Image
import base64
from io import BytesIO
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference.predict import SkinDiseasePredictor
from src.inference.gradcam import GradCAMVisualizer

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp'}

# Create upload folder
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)

# Initialize predictor and Grad-CAM visualizer
MODEL_PATH = 'models/checkpoints/best_model.pth'
predictor = None
gradcam_visualizer = None

def init_models():
    """Initialize models on first request"""
    global predictor, gradcam_visualizer
    
    if predictor is None:
        model_path = Path(MODEL_PATH)
        if model_path.exists():
            print("Loading models...")
            predictor = SkinDiseasePredictor(MODEL_PATH)
            gradcam_visualizer = GradCAMVisualizer(MODEL_PATH)
            print("✅ Models loaded successfully!")
        else:
            print(f"⚠️ Model not found at {MODEL_PATH}")
            print("Please train a model first using: python src/models/train.py")

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def image_to_base64(image_path):
    """Convert image to base64 string"""
    with open(image_path, 'rb') as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Initialize models if not done
        if predictor is None:
            init_models()
        
        if predictor is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train a model first.'
            }), 500
        
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image file provided'
            }), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': 'Invalid file type. Allowed types: PNG, JPG, JPEG, BMP'
            }), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        predictions = predictor.predict(filepath, top_k=3)
        
        # Generate Grad-CAM if requested
        gradcam_image = None
        if request.form.get('generate_gradcam', 'false') == 'true' and gradcam_visualizer:
            gradcam_path = Path(app.config['UPLOAD_FOLDER']) / f'{Path(filename).stem}_gradcam.png'
            try:
                gradcam_visualizer.visualize_image(filepath, save_path=str(gradcam_path))
                gradcam_image = image_to_base64(gradcam_path)
            except Exception as e:
                print(f"Error generating Grad-CAM: {str(e)}")
        
        # Convert uploaded image to base64
        uploaded_image = image_to_base64(filepath)
        
        # Prepare response
        response = {
            'success': True,
            'predictions': predictions,
            'uploaded_image': uploaded_image,
            'gradcam_image': gradcam_image,
            'primary_diagnosis': predictions[0]['class_name'],
            'confidence': predictions[0]['confidence']
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    model_status = 'loaded' if predictor is not None else 'not loaded'
    return jsonify({
        'status': 'healthy',
        'model_status': model_status
    })

@app.route('/api/classes')
def get_classes():
    """Get information about disease classes"""
    if predictor is None:
        init_models()
    
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    classes_info = []
    for code, name in zip(predictor.class_codes, predictor.class_names):
        classes_info.append({
            'code': code,
            'name': name,
            'description': predictor.class_descriptions[code]
        })
    
    return jsonify({'classes': classes_info})

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({
        'success': False,
        'error': 'File too large. Maximum size is 10MB.'
    }), 413

if __name__ == '__main__':
    print("="*60)
    print("   🔬 AI Dermatoscope Web Application")
    print("="*60)
    print("\nStarting Flask server...")
    print("Access the application at: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server\n")
    
    # Initialize models
    init_models()
    
    # Run app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
