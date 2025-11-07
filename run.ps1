# AI-Enabled Dermatoscope - Complete Setup and Run Script
# This script guides you through the entire process

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host "="*60 -ForegroundColor Cyan
Write-Host "  AI-Enabled Dermatoscope for Skin Disease Diagnosis" -ForegroundColor Green
Write-Host "="*60 -ForegroundColor Cyan
Write-Host ""

# Function to check if command exists
function Test-Command {
    param($Command)
    try {
        if (Get-Command $Command -ErrorAction Stop) {
            return $true
        }
    }
    catch {
        return $false
    }
}

# Check Python installation
Write-Host "1. Checking Python installation..." -ForegroundColor Yellow
if (Test-Command python) {
    $pythonVersion = python --version
    Write-Host "   $pythonVersion found" -ForegroundColor Green
} else {
    Write-Host "   Python not found! Please install Python 3.8+" -ForegroundColor Red
    exit 1
}

# Check/Create virtual environment
Write-Host "`n2. Setting up virtual environment..." -ForegroundColor Yellow
if (!(Test-Path "venv")) {
    Write-Host "   Creating virtual environment..." -ForegroundColor Cyan
    python -m venv venv
    Write-Host "   Virtual environment created" -ForegroundColor Green
} else {
    Write-Host "   Virtual environment exists" -ForegroundColor Green
}

# Activate virtual environment
Write-Host "`n3. Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1
Write-Host "   Virtual environment activated" -ForegroundColor Green

# Install requirements
Write-Host "`n4. Installing requirements..." -ForegroundColor Yellow
Write-Host "   This may take several minutes..." -ForegroundColor Cyan
pip install -r requirements.txt --quiet
Write-Host "   Requirements installed" -ForegroundColor Green

# Menu
Write-Host "`n" -NoNewline
Write-Host "="*60 -ForegroundColor Cyan
Write-Host "What would you like to do?" -ForegroundColor Yellow
Write-Host "="*60 -ForegroundColor Cyan
Write-Host ""
Write-Host "1. Download HAM10000 Dataset" -ForegroundColor White
Write-Host "2. Preprocess Data" -ForegroundColor White
Write-Host "3. Train Model" -ForegroundColor White
Write-Host "4. Evaluate Model" -ForegroundColor White
Write-Host "5. Run Web Application" -ForegroundColor White
Write-Host "6. Make Prediction on Single Image" -ForegroundColor White
Write-Host "7. Open Jupyter Notebook" -ForegroundColor White
Write-Host "8. Run All Steps (1-3)" -ForegroundColor White
Write-Host "9. Exit" -ForegroundColor White
Write-Host ""

$choice = Read-Host "Enter your choice (1-9)"

switch ($choice) {
    "1" {
        Write-Host "`nDownloading HAM10000 dataset..." -ForegroundColor Yellow
        Write-Host "Make sure you have set up Kaggle API credentials!" -ForegroundColor Cyan
        python src/data/download_dataset.py
    }
    "2" {
        Write-Host "`nPreprocessing data..." -ForegroundColor Yellow
        python src/data/preprocess.py
    }
    "3" {
        Write-Host "`nStarting model training..." -ForegroundColor Yellow
        Write-Host "This may take 2-4 hours depending on your hardware" -ForegroundColor Cyan
        python src/models/train.py
    }
    "4" {
        Write-Host "`nEvaluating model..." -ForegroundColor Yellow
        $modelPath = Read-Host "Enter model path (default: models/checkpoints/best_model.pth)"
        if ([string]::IsNullOrWhiteSpace($modelPath)) {
            $modelPath = "models/checkpoints/best_model.pth"
        }
        python src/models/evaluate.py --model_path $modelPath
    }
    "5" {
        Write-Host "`nStarting web application..." -ForegroundColor Yellow
        Write-Host "Access at: http://localhost:5000" -ForegroundColor Cyan
        Write-Host "Press Ctrl+C to stop" -ForegroundColor Cyan
        python ui/app.py
    }
    "6" {
        Write-Host "`nMaking prediction..." -ForegroundColor Yellow
        $imagePath = Read-Host "Enter image path"
        if (Test-Path $imagePath) {
            python src/inference/predict.py --image_path $imagePath
        } else {
            Write-Host "Image not found: $imagePath" -ForegroundColor Red
        }
    }
    "7" {
        Write-Host "`nLaunching Jupyter Notebook..." -ForegroundColor Yellow
        jupyter notebook notebooks/
    }
    "8" {
        Write-Host "`nRunning complete pipeline..." -ForegroundColor Yellow
        Write-Host "`nStep 1/3: Downloading dataset..." -ForegroundColor Cyan
        python src/data/download_dataset.py
        
        Write-Host "`nStep 2/3: Preprocessing data..." -ForegroundColor Cyan
        python src/data/preprocess.py
        
        Write-Host "`nStep 3/3: Training model..." -ForegroundColor Cyan
        python src/models/train.py
        
        Write-Host "`n✅ Pipeline complete!" -ForegroundColor Green
    }
    "9" {
        Write-Host "`nExiting..." -ForegroundColor Yellow
        exit 0
    }
    default {
        Write-Host "`nInvalid choice!" -ForegroundColor Red
    }
}

Write-Host "`n" -NoNewline
Write-Host "="*60 -ForegroundColor Cyan
Write-Host "Done!" -ForegroundColor Green
Write-Host "="*60 -ForegroundColor Cyan
Write-Host ""
Write-Host "For more information, see:" -ForegroundColor Cyan
Write-Host "  - README.md: Project overview and documentation" -ForegroundColor White
Write-Host "  - QUICKSTART.md: Quick setup guide" -ForegroundColor White
Write-Host "  - notebooks/README.md: Jupyter notebook guide" -ForegroundColor White
Write-Host ""
