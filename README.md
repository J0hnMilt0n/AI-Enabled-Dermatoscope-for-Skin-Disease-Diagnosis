# 🔬 AI-Enabled Dermatoscope for Skin Disease Diagnosis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 📋 Overview

An intelligent dermatoscope system powered by Deep Learning (CNN) for early detection and classification of skin diseases. The system analyzes dermatoscopic images and classifies them into 7 different skin condition categories using the HAM10000 dataset.

### 🎯 Key Features

- **Multi-class Classification**: Detects 7 skin disease categories
- **Transfer Learning**: Uses pre-trained models (EfficientNet/ResNet)
- **High Accuracy**: Advanced data augmentation and training strategies
- **Interpretable AI**: Grad-CAM visualization for model decisions
- **Web Interface**: User-friendly UI for image upload and predictions
- **Real-time Prediction**: Fast inference with confidence scores

### 🏥 Supported Skin Conditions

1. **Actinic Keratoses (akiec)** - Pre-cancerous lesions
2. **Basal Cell Carcinoma (bcc)** - Common skin cancer
3. **Benign Keratosis (bkl)** - Non-cancerous lesions
4. **Dermatofibroma (df)** - Benign skin growths
5. **Melanoma (mel)** - Dangerous skin cancer
6. **Melanocytic Nevi (nv)** - Common moles
7. **Vascular Lesions (vasc)** - Blood vessel abnormalities

## 📊 Dataset

**HAM10000 (Human Against Machine with 10000 training images)**

- **Training Images**: 10,015
- **Test Images**: 1,511
- **Total Classes**: 7
- **Image Type**: Dermatoscopic images (RGB)
- **Resolution**: Variable (standardized to 224×224)

### Dataset Structure

```
data/
├── raw/
│   ├── HAM10000_images_part_1/
│   ├── HAM10000_images_part_2/
│   └── HAM10000_metadata.csv
├── processed/
│   ├── train/
│   ├── val/
│   └── test/
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- 10GB+ free disk space

### Installation

1. **Clone the repository**

```bash
git clone <repository-url>
cd "AI Enabled Dermatoscope for Skin Disease Diagnosis"
```

2. **Create virtual environment**

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Download HAM10000 Dataset**

First, set up Kaggle API credentials:

- Go to https://www.kaggle.com/account
- Create API token (downloads kaggle.json)
- Place in `~/.kaggle/` (Linux/Mac) or `C:\Users\<username>\.kaggle\` (Windows)

Then run:

```bash
python src/data/download_dataset.py
```

## 📂 Project Structure

```
AI Enabled Dermatoscope for Skin Disease Diagnosis/
├── config/
│   └── config.yaml                 # Configuration settings
├── data/
│   ├── raw/                        # Raw HAM10000 dataset
│   └── processed/                  # Preprocessed & split data
├── models/
│   ├── checkpoints/                # Saved model checkpoints
│   └── best_model.pth             # Best trained model
├── notebooks/
│   ├── 01_data_exploration.ipynb  # Dataset analysis
│   ├── 02_model_training.ipynb    # Training experiments
│   └── 03_evaluation.ipynb        # Model evaluation
├── src/
│   ├── data/
│   │   ├── download_dataset.py    # Dataset downloader
│   │   ├── preprocess.py          # Data preprocessing
│   │   └── augmentation.py        # Data augmentation
│   ├── models/
│   │   ├── model.py               # CNN architecture
│   │   ├── train.py               # Training script
│   │   └── evaluate.py            # Evaluation script
│   ├── utils/
│   │   ├── config_loader.py       # Config utilities
│   │   ├── metrics.py             # Metric calculations
│   │   └── visualization.py       # Visualization tools
│   └── inference/
│       ├── predict.py             # Prediction script
│       └── gradcam.py             # Grad-CAM visualization
├── ui/
│   ├── app.py                     # Flask/FastAPI backend
│   ├── static/                    # CSS, JS, images
│   └── templates/                 # HTML templates
├── logs/                          # Training logs
├── requirements.txt               # Dependencies
└── README.md                      # Documentation
```

## 🔧 Usage

### 1. Data Preprocessing

```bash
python src/data/preprocess.py
```

### 2. Train the Model

```bash
python src/models/train.py
```

Or use the Jupyter notebook for interactive training:

```bash
jupyter notebook notebooks/02_model_training.ipynb
```

### 3. Evaluate Model

```bash
python src/models/evaluate.py --model_path models/best_model.pth
```

### 4. Run Predictions

```bash
python src/inference/predict.py --image_path path/to/image.jpg
```

### 5. Launch Web UI

```bash
python ui/app.py
```

Then open browser at `http://localhost:5000`

## 🧠 Model Architecture

### Transfer Learning Approach

```
Input Image (224×224×3)
         ↓
EfficientNet-B2/ResNet50 (Pretrained on ImageNet)
         ↓
Global Average Pooling
         ↓
Dense Layer (512 units) + ReLU + Dropout(0.3)
         ↓
Output Layer (7 units) + Softmax
         ↓
Predictions (7 disease classes)
```

### Training Strategy

- **Optimizer**: Adam with weight decay
- **Learning Rate**: 0.001 with Cosine Annealing
- **Loss Function**: Cross-Entropy with Label Smoothing (0.1)
- **Batch Size**: 32
- **Epochs**: 50 (with early stopping)
- **Mixed Precision**: Enabled for faster training
- **Class Weights**: Applied to handle imbalanced dataset

### Data Augmentation Pipeline

**Training Augmentation:**

- Random Rotation (±20°)
- Random Horizontal/Vertical Flip
- Color Jitter (brightness, contrast, saturation)
- Random Resized Crop
- CLAHE (Contrast Limited Adaptive Histogram Equalization)

**Validation/Test:**

- Resize to 224×224
- Center Crop
- Normalization only

## 📈 Performance Metrics

The model is evaluated using:

- **Accuracy**: Overall classification accuracy
- **Precision, Recall, F1-Score**: Per-class metrics
- **AUROC**: Area Under ROC Curve
- **Confusion Matrix**: Class-wise performance
- **Balanced Accuracy**: Accounts for class imbalance

## 🔍 Model Interpretability

### Grad-CAM Visualization

The system provides Grad-CAM heatmaps showing which regions of the skin lesion the model focuses on when making predictions.

```bash
python src/inference/gradcam.py --image_path path/to/image.jpg
```

## 🌐 Web Interface Features

- **Image Upload**: Drag-and-drop or file selection
- **Live Preview**: View uploaded image before prediction
- **Instant Results**:
  - Predicted disease name
  - Confidence percentage
  - Grad-CAM heatmap overlay
- **History**: View past predictions
- **Responsive Design**: Works on desktop and mobile

## 🛠️ Configuration

Edit `config/config.yaml` to customize:

- Dataset paths
- Model architecture (EfficientNet-B0/B2, ResNet50, DenseNet121)
- Hyperparameters (learning rate, batch size, etc.)
- Augmentation strategies
- Evaluation metrics
- UI settings

## 📊 Expected Results

### Model Performance Goals

- **Overall Accuracy**: 85-90%
- **Melanoma Detection**: High recall (>90%)
- **Training Time**: 2-4 hours on GPU
- **Inference Time**: <100ms per image

### Output Example

```
Predicted Disease: Melanoma
Confidence: 92.5%
Risk Level: High
Recommendation: Immediate medical consultation advised
```

## 🔬 Research & References

- **HAM10000 Dataset**: [ISIC Archive](https://www.isic-archive.com/)
- **Paper**: Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci. Data 5, 180161 (2018).

## 📝 Best Practices

1. **Data Quality**: Ensure high-quality dermatoscopic images
2. **Class Imbalance**: Use weighted loss and stratified sampling
3. **Cross-Validation**: Use 5-fold CV for robust evaluation
4. **Regularization**: Apply dropout and data augmentation
5. **Monitoring**: Track training with TensorBoard/Weights & Biases
6. **Medical Validation**: Always consult healthcare professionals

## ⚠️ Disclaimer

This system is designed for research and educational purposes. It should NOT be used as a substitute for professional medical diagnosis. Always consult qualified dermatologists for accurate diagnosis and treatment.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
