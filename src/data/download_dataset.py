"""
HAM10000 Dataset Downloader
Downloads the HAM10000 dataset from Kaggle using Kaggle API
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path
import subprocess

def setup_kaggle_credentials():
    """
    Check if Kaggle API credentials are set up
    """
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("❌ Kaggle API credentials not found!")
        print("\n📝 To set up Kaggle API:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Scroll to 'API' section")
        print("3. Click 'Create New API Token'")
        print(f"4. Place the downloaded 'kaggle.json' in: {kaggle_dir}")
        print("\n5. On Linux/Mac, run: chmod 600 ~/.kaggle/kaggle.json")
        return False
    
    print("✅ Kaggle API credentials found!")
    return True

def download_ham10000(data_dir='data/raw'):
    """
    Download HAM10000 dataset from Kaggle
    """
    # Create data directory
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    print("\n🔽 Downloading HAM10000 dataset from Kaggle...")
    print("This may take several minutes depending on your internet connection.\n")
    
    try:
        # Download dataset using kaggle CLI
        dataset_name = "kmader/skin-cancer-mnist-ham10000"
        
        # Change to data directory
        original_dir = os.getcwd()
        os.chdir(data_path)
        
        # Download dataset
        result = subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', dataset_name],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"❌ Error downloading dataset: {result.stderr}")
            os.chdir(original_dir)
            return False
        
        print("✅ Download complete!")
        
        # Find and extract zip files
        print("\n📦 Extracting dataset...")
        for zip_file in data_path.glob('*.zip'):
            print(f"Extracting {zip_file.name}...")
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(data_path)
            
            # Remove zip file after extraction
            zip_file.unlink()
            print(f"✅ Extracted and removed {zip_file.name}")
        
        os.chdir(original_dir)
        
        # Verify downloaded files
        verify_dataset(data_path)
        
        return True
        
    except Exception as e:
        print(f"❌ Error during download: {str(e)}")
        os.chdir(original_dir)
        return False

def verify_dataset(data_path):
    """
    Verify that all required dataset files are present
    """
    print("\n🔍 Verifying dataset integrity...")
    
    # Check for metadata CSV
    metadata_files = list(data_path.glob('*metadata*.csv')) + list(data_path.glob('HAM10000*.csv'))
    
    if not metadata_files:
        print("⚠️ Warning: Metadata CSV file not found!")
    else:
        print(f"✅ Found metadata file: {metadata_files[0].name}")
    
    # Check for image directories or image files
    image_extensions = ['.jpg', '.jpeg', '.png']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(data_path.rglob(f'*{ext}')))
    
    if not image_files:
        print("⚠️ Warning: No image files found!")
    else:
        print(f"✅ Found {len(image_files)} image files")
        
        # Count images in subdirectories
        subdirs = {}
        for img in image_files:
            parent = img.parent.name
            subdirs[parent] = subdirs.get(parent, 0) + 1
        
        print("\n📊 Image distribution:")
        for subdir, count in subdirs.items():
            print(f"   {subdir}: {count} images")
    
    print("\n✅ Dataset verification complete!")

def organize_dataset(data_dir='data/raw'):
    """
    Organize dataset files into a standard structure
    """
    data_path = Path(data_dir)
    
    print("\n🗂️ Organizing dataset structure...")
    
    # Find all image files
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png']:
        image_files.extend(list(data_path.rglob(f'*{ext}')))
    
    if not image_files:
        print("⚠️ No images found to organize")
        return
    
    # Create images directory if needed
    images_dir = data_path / 'images'
    images_dir.mkdir(exist_ok=True)
    
    # Move all images to images directory (if not already there)
    moved_count = 0
    for img_file in image_files:
        if 'images' not in img_file.parts:
            dest = images_dir / img_file.name
            if not dest.exists():
                shutil.move(str(img_file), str(dest))
                moved_count += 1
    
    if moved_count > 0:
        print(f"✅ Moved {moved_count} images to {images_dir}")
    else:
        print(f"✅ All images already in {images_dir}")
    
    # Clean up empty directories
    for item in data_path.iterdir():
        if item.is_dir() and item.name != 'images':
            try:
                if not any(item.iterdir()):
                    item.rmdir()
                    print(f"Removed empty directory: {item.name}")
            except:
                pass

def main():
    """
    Main function to download and setup HAM10000 dataset
    """
    print("=" * 60)
    print("   HAM10000 Dataset Downloader")
    print("=" * 60)
    
    # Check Kaggle credentials
    if not setup_kaggle_credentials():
        print("\n⚠️ Please set up Kaggle API credentials and try again.")
        sys.exit(1)
    
    # Set data directory
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / 'data' / 'raw'
    
    # Check if dataset already exists
    if data_dir.exists():
        image_count = len(list(data_dir.rglob('*.jpg'))) + len(list(data_dir.rglob('*.png')))
        if image_count > 1000:
            print(f"\n✅ Dataset already exists with {image_count} images")
            response = input("Do you want to re-download? (y/N): ").strip().lower()
            if response != 'y':
                print("Skipping download.")
                return
            else:
                print("Removing existing dataset...")
                shutil.rmtree(data_dir)
    
    # Download dataset
    success = download_ham10000(str(data_dir))
    
    if success:
        # Organize dataset structure
        organize_dataset(str(data_dir))
        
        print("\n" + "=" * 60)
        print("✅ Dataset setup complete!")
        print("=" * 60)
        print(f"\nDataset location: {data_dir}")
        print("\nNext steps:")
        print("1. Run preprocessing: python src/data/preprocess.py")
        print("2. Start training: python src/models/train.py")
    else:
        print("\n❌ Dataset download failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
