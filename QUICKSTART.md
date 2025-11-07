# AI-Enabled Dermatoscope - Quick Start Guide

## 🚀 Quick Setup

### 1. Install Dependencies

```powershell
# Create virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Download HAM10000 Dataset

First, set up Kaggle API:

- Go to https://www.kaggle.com/account
- Create API token (downloads `kaggle.json`)
- Place in `C:\Users\<username>\.kaggle\`

Then download:

```powershell
python src/data/download_dataset.py
```

### 3. Preprocess Data

```powershell
python src/data/preprocess.py
```

### 4. Train Model

```powershell
python src/models/train.py
```

### 5. Evaluate Model

```powershell
python src/models/evaluate.py --model_path models/checkpoints/best_model.pth
```

### 6. Run Web Interface

```powershell
python ui/app.py
```

Then open browser at: http://localhost:5000

## 📊 Make Predictions

### Command Line

```powershell
python src/inference/predict.py --image_path path/to/image.jpg
```

### Generate Grad-CAM

```powershell
python src/inference/gradcam.py --image_path path/to/image.jpg
```

## 🔧 Configuration

Edit `config/config.yaml` to customize:

- Model architecture
- Training hyperparameters
- Data augmentation
- Evaluation metrics

## 📁 Project Structure

```
AI Enabled Dermatoscope/
├── config/           # Configuration files
├── data/            # Dataset (raw and processed)
├── models/          # Saved models
├── notebooks/       # Jupyter notebooks
├── src/             # Source code
│   ├── data/        # Data processing
│   ├── models/      # Model architecture and training
│   ├── utils/       # Utility functions
│   └── inference/   # Prediction scripts
├── ui/              # Web interface
└── logs/            # Training logs
```

## 🎯 Expected Performance

- Overall Accuracy: 85-90%
- Training Time: 2-4 hours (GPU)
- Inference Time: <100ms per image

## ⚠️ Important Notes

1. **GPU Recommended**: Training is much faster with CUDA-capable GPU
2. **Dataset Size**: ~3GB download, ensure sufficient disk space
3. **Medical Use**: This is for research/education only - not medical diagnosis

## 🐛 Troubleshooting

### CUDA Out of Memory

- Reduce batch size in `config/config.yaml`
- Use smaller model (efficientnet_b0 instead of b2)

### Dataset Download Issues

- Check Kaggle API credentials
- Verify internet connection
- Try manual download from Kaggle

### Model Not Found Error

- Ensure training completed successfully
- Check model path in configuration

## 📚 Additional Resources

- HAM10000 Dataset: https://www.isic-archive.com/
- Documentation: See README.md
- Issues: Check error logs in `logs/`

## 🤝 Support

For questions or issues:

1. Check this guide
2. Review error logs
3. Consult documentation
4. Open an issue on GitHub

---

**Ready to start? Run the commands above in order!** 🎉
