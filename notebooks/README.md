# Jupyter Notebooks Guide

## Available Notebooks

### 01_data_exploration.ipynb

**Purpose**: Explore and analyze the HAM10000 dataset

**Contents**:

- Dataset loading and overview
- Class distribution visualization
- Sample image viewing from each category
- Dataset statistics and insights
- Image preprocessing examples

**How to run**:

```powershell
# Activate virtual environment
.\venv\Scripts\activate

# Install Jupyter if not already installed
pip install jupyter notebook

# Launch Jupyter
jupyter notebook

# Navigate to notebooks/ folder and open the notebook
```

### 02_model_training.ipynb (To be created)

**Purpose**: Interactive model training with visualization

**Will include**:

- Model architecture definition
- Training loop with progress tracking
- Real-time metrics visualization
- Checkpointing and saving

### 03_evaluation.ipynb (To be created)

**Purpose**: Comprehensive model evaluation

**Will include**:

- Test set evaluation
- Confusion matrix visualization
- ROC curves
- Per-class performance analysis
- Grad-CAM visualizations

## Quick Start

1. **Download Dataset**:

   ```powershell
   python src/data/download_dataset.py
   ```

2. **Preprocess Data**:

   ```powershell
   python src/data/preprocess.py
   ```

3. **Open Notebook**:
   ```powershell
   jupyter notebook notebooks/01_data_exploration.ipynb
   ```

## Tips

- **GPU Acceleration**: Ensure CUDA is available for faster processing
- **Memory**: Close other applications if working with large datasets
- **Kernel Restart**: Restart kernel if you encounter import errors
- **Save Often**: Remember to save your work regularly

## Notebook Structure

Each notebook follows this structure:

1. Setup and imports
2. Configuration loading
3. Main analysis/training code
4. Visualization and results
5. Conclusions and next steps

## Troubleshooting

**Import Errors**:

- Ensure virtual environment is activated
- Install all requirements: `pip install -r requirements.txt`

**CUDA Errors**:

- Check GPU compatibility
- Update CUDA drivers if needed
- Fall back to CPU if necessary: set device='cpu' in code

**Memory Issues**:

- Reduce batch size
- Clear GPU cache: `torch.cuda.empty_cache()`
- Restart kernel

## Additional Resources

- PyTorch Documentation: https://pytorch.org/docs/
- HAM10000 Paper: https://arxiv.org/abs/1803.10417
- Project README: ../README.md
