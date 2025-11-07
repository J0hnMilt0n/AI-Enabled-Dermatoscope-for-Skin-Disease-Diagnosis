"""
Data Preprocessing and Train/Val/Test Split
Prepares HAM10000 dataset for training
"""

import os
import sys
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from PIL import Image
from tqdm import tqdm
import yaml

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

def load_config():
    """Load configuration from YAML file"""
    config_path = Path(__file__).parent.parent.parent / 'config' / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_metadata(data_dir):
    """
    Load HAM10000 metadata CSV file
    """
    data_path = Path(data_dir)
    
    # Find metadata CSV
    metadata_files = list(data_path.glob('*metadata*.csv')) + \
                    list(data_path.glob('HAM10000*.csv')) + \
                    list(data_path.glob('*_metadata.csv'))
    
    if not metadata_files:
        raise FileNotFoundError(f"Metadata CSV not found in {data_dir}")
    
    metadata_file = metadata_files[0]
    print(f"📄 Loading metadata from: {metadata_file.name}")
    
    df = pd.read_csv(metadata_file)
    print(f"✅ Loaded {len(df)} records")
    
    return df

def analyze_dataset(df):
    """
    Analyze dataset distribution and statistics
    """
    print("\n" + "=" * 60)
    print("📊 Dataset Analysis")
    print("=" * 60)
    
    print(f"\nTotal samples: {len(df)}")
    
    # Check for diagnosis column
    diagnosis_col = None
    for col in ['dx', 'diagnosis', 'label', 'class']:
        if col in df.columns:
            diagnosis_col = col
            break
    
    if diagnosis_col:
        print(f"\n🔍 Class Distribution ({diagnosis_col}):")
        class_counts = df[diagnosis_col].value_counts()
        print(class_counts)
        print(f"\nClass balance:")
        for cls, count in class_counts.items():
            percentage = (count / len(df)) * 100
            print(f"  {cls}: {percentage:.2f}%")
    else:
        print("⚠️ Warning: No diagnosis column found in metadata")
    
    # Check for image_id column
    image_id_col = None
    for col in ['image_id', 'image', 'filename', 'id']:
        if col in df.columns:
            image_id_col = col
            break
    
    if image_id_col:
        print(f"\n🖼️ Image ID column: {image_id_col}")
    else:
        print("⚠️ Warning: No image ID column found")
    
    # Check for lesion_id (for patient-level splitting)
    if 'lesion_id' in df.columns:
        unique_lesions = df['lesion_id'].nunique()
        print(f"\n👤 Unique lesions/patients: {unique_lesions}")
        print(f"Average images per lesion: {len(df) / unique_lesions:.2f}")
    
    print("\n" + "=" * 60)
    
    return diagnosis_col, image_id_col

def verify_images(df, image_id_col, data_dir):
    """
    Verify that all images in metadata exist
    """
    print("\n🔍 Verifying image files...")
    data_path = Path(data_dir)
    
    # Find all image files
    all_images = {}
    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
        for img_path in data_path.rglob(f'*{ext}'):
            # Store without extension for matching
            img_name = img_path.stem
            all_images[img_name] = img_path
    
    print(f"Found {len(all_images)} image files in directory")
    
    # Check each metadata entry
    missing_images = []
    valid_indices = []
    
    for idx, row in df.iterrows():
        img_id = str(row[image_id_col])
        # Remove extension if present
        img_id = img_id.split('.')[0]
        
        if img_id in all_images:
            valid_indices.append(idx)
        else:
            missing_images.append(img_id)
    
    if missing_images:
        print(f"⚠️ Warning: {len(missing_images)} images from metadata not found")
        if len(missing_images) <= 10:
            print(f"Missing: {missing_images}")
    
    # Filter dataframe to only valid images
    df_valid = df.loc[valid_indices].copy()
    print(f"✅ {len(df_valid)} images verified and ready")
    
    return df_valid, all_images

def create_stratified_split(df, diagnosis_col, config):
    """
    Create stratified train/val/test split ensuring patient-level separation
    """
    print("\n📊 Creating stratified train/val/test split...")
    
    train_ratio = config['dataset']['train_ratio']
    val_ratio = config['dataset']['val_ratio']
    test_ratio = config['dataset']['test_ratio']
    
    # If lesion_id exists, use it for patient-level split
    if 'lesion_id' in df.columns:
        print("Using patient-level (lesion_id) splitting to prevent data leakage")
        
        # Get unique lesions with their diagnosis
        lesion_df = df.groupby('lesion_id')[diagnosis_col].first().reset_index()
        
        # First split: train vs (val + test)
        train_lesions, temp_lesions = train_test_split(
            lesion_df['lesion_id'],
            test_size=(val_ratio + test_ratio),
            stratify=lesion_df[diagnosis_col],
            random_state=42
        )
        
        # Second split: val vs test
        val_size = val_ratio / (val_ratio + test_ratio)
        temp_df = lesion_df[lesion_df['lesion_id'].isin(temp_lesions)]
        val_lesions, test_lesions = train_test_split(
            temp_df['lesion_id'],
            test_size=(1 - val_size),
            stratify=temp_df[diagnosis_col],
            random_state=42
        )
        
        # Get all images for each set
        train_df = df[df['lesion_id'].isin(train_lesions)]
        val_df = df[df['lesion_id'].isin(val_lesions)]
        test_df = df[df['lesion_id'].isin(test_lesions)]
        
    else:
        print("Using simple stratified split (no patient separation)")
        
        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df,
            test_size=(val_ratio + test_ratio),
            stratify=df[diagnosis_col],
            random_state=42
        )
        
        # Second split: val vs test
        val_size = val_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_size),
            stratify=temp_df[diagnosis_col],
            random_state=42
        )
    
    print(f"\n✅ Split complete:")
    print(f"   Training:   {len(train_df)} images ({len(train_df)/len(df)*100:.1f}%)")
    print(f"   Validation: {len(val_df)} images ({len(val_df)/len(df)*100:.1f}%)")
    print(f"   Test:       {len(test_df)} images ({len(test_df)/len(df)*100:.1f}%)")
    
    # Show class distribution in each split
    print(f"\n📊 Class distribution per split:")
    for split_name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        print(f"\n{split_name}:")
        counts = split_df[diagnosis_col].value_counts()
        for cls, count in counts.items():
            print(f"  {cls}: {count}")
    
    return train_df, val_df, test_df

def copy_images_to_split(df, image_id_col, all_images, output_dir, split_name, diagnosis_col):
    """
    Copy images to train/val/test directories organized by class
    """
    output_path = Path(output_dir) / split_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Copying {split_name} images...")
    
    copied_count = 0
    error_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Copying {split_name}"):
        img_id = str(row[image_id_col]).split('.')[0]
        diagnosis = row[diagnosis_col]
        
        # Create class directory
        class_dir = output_path / diagnosis
        class_dir.mkdir(exist_ok=True)
        
        # Find source image
        if img_id in all_images:
            src_path = all_images[img_id]
            dst_path = class_dir / f"{img_id}{src_path.suffix}"
            
            try:
                # Verify image can be opened and save as JPEG
                img = Image.open(src_path)
                img = img.convert('RGB')
                img.save(dst_path, 'JPEG', quality=95)
                copied_count += 1
            except Exception as e:
                print(f"⚠️ Error processing {img_id}: {str(e)}")
                error_count += 1
        else:
            error_count += 1
    
    print(f"✅ Copied {copied_count} images to {output_path}")
    if error_count > 0:
        print(f"⚠️ {error_count} images had errors")
    
    return copied_count

def save_metadata(train_df, val_df, test_df, output_dir):
    """
    Save metadata CSVs for each split
    """
    output_path = Path(output_dir)
    
    print("\n💾 Saving metadata files...")
    
    train_df.to_csv(output_path / 'train_metadata.csv', index=False)
    val_df.to_csv(output_path / 'val_metadata.csv', index=False)
    test_df.to_csv(output_path / 'test_metadata.csv', index=False)
    
    print(f"✅ Metadata saved to {output_path}")

def main():
    """
    Main preprocessing function
    """
    print("=" * 60)
    print("   HAM10000 Data Preprocessing")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    
    # Set paths
    base_dir = Path(__file__).parent.parent.parent
    raw_dir = base_dir / config['dataset']['raw_dir']
    processed_dir = base_dir / config['dataset']['processed_dir']
    
    # Load metadata
    try:
        df = load_metadata(raw_dir)
    except FileNotFoundError as e:
        print(f"❌ {str(e)}")
        sys.exit(1)
    
    # Analyze dataset
    diagnosis_col, image_id_col = analyze_dataset(df)
    
    if not diagnosis_col or not image_id_col:
        print("❌ Required columns not found in metadata")
        sys.exit(1)
    
    # Verify images exist
    df, all_images = verify_images(df, image_id_col, raw_dir)
    
    if len(df) == 0:
        print("❌ No valid images found")
        sys.exit(1)
    
    # Create train/val/test split
    train_df, val_df, test_df = create_stratified_split(df, diagnosis_col, config)
    
    # Create output directories and copy images
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy images for each split
    copy_images_to_split(train_df, image_id_col, all_images, processed_dir, 'train', diagnosis_col)
    copy_images_to_split(val_df, image_id_col, all_images, processed_dir, 'val', diagnosis_col)
    copy_images_to_split(test_df, image_id_col, all_images, processed_dir, 'test', diagnosis_col)
    
    # Save metadata
    save_metadata(train_df, val_df, test_df, processed_dir)
    
    print("\n" + "=" * 60)
    print("✅ Preprocessing complete!")
    print("=" * 60)
    print(f"\nProcessed data saved to: {processed_dir}")
    print("\nNext steps:")
    print("1. Review class distribution")
    print("2. Start training: python src/models/train.py")

if __name__ == "__main__":
    main()
