"""
Prepare Fashion-MNIST dataset for the hybrid quantum-classical autoencoder.

Converts Fashion-MNIST Excel/CSV data to 32x32 RGB PNG images compatible
with the existing project structure.
"""

import os
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from collections import Counter


def load_fashion_mnist(filepath):
    """Load Fashion-MNIST data from Excel, CSV, or torchvision format.
    
    Args:
        filepath: Path to the data file (without extension).
        
    Returns:
        pandas.DataFrame: Loaded data.
    """
    # Try xlsx first, fall back to csv, then try torchvision
    xlsx_path = filepath if filepath.endswith('.xlsx') else f"{filepath}.xlsx"
    csv_path = filepath if filepath.endswith('.csv') else f"{filepath}.csv"
    
    if os.path.exists(xlsx_path):
        print(f"Loading {xlsx_path}...")
        return pd.read_excel(xlsx_path)
    elif os.path.exists(csv_path):
        print(f"Loading {csv_path}...")
        return pd.read_csv(csv_path)
    elif os.path.exists(filepath):
        print(f"Loading {filepath}...")
        if filepath.endswith('.xlsx'):
            return pd.read_excel(filepath)
        else:
            return pd.read_csv(filepath)
    
    # Try loading from torchvision-downloaded dataset
    tv_path = "FashionMNIST/raw/train-images-idx3-ubyte"
    tv_label_path = "FashionMNIST/raw/train-labels-idx1-ubyte"
    
    if os.path.exists(tv_path):
        print(f"Loading from torchvision dataset...")
        import gzip
        import struct
        
        # Read images
        with open(tv_path, 'rb') as f:
            magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
            images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
        
        # Read labels
        with open(tv_label_path, 'rb') as f:
            magic, num = struct.unpack(">II", f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)
        
        
        # Create DataFrame
        df = pd.DataFrame(images, columns=[f'pixel{i}' for i in range(1, rows * cols + 1)])
        df.insert(0, 'label', labels)
        print(f"Loaded {len(df)} images from torchvision format")
        return df
    
    raise FileNotFoundError(
        f"Could not find Fashion-MNIST data. Please either:\n"
        f"  1. Place fashion-mnist_train.xlsx or fashion-mnist_train.csv in project root\n"
        f"  2. Or run: python -c \"from torchvision import datasets; datasets.FashionMNIST('.', download=True)\""
    )


def convert_to_png(df, output_dir, limit=None):
    """Convert Fashion-MNIST rows to PNG images.
    
    Args:
        df: DataFrame with label and pixel columns.
        output_dir: Directory to save PNG files.
        limit: Maximum number of images to convert (None for all).
        
    Returns:
        Counter: Label distribution.
    """
    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)
    
    # Limit rows if specified
    if limit is not None:
        df = df.head(limit)
    
    label_counts = Counter()
    converted = 0
    skipped = 0
    
    for idx, row in df.iterrows():
        # Check if file already exists (idempotent)
        output_path = os.path.join(output_dir, f"kodim{idx + 1:05d}.png")
        if os.path.exists(output_path):
            skipped += 1
            label_counts[row['label']] += 1
            continue
        
        # Extract label
        label = row['label']
        label_counts[label] += 1
        
        # Extract pixels (drop label column, get values)
        pixels = row.drop('label').values.astype(np.uint8)
        
        # Reshape to 28x28 grayscale
        img_array = pixels.reshape(28, 28)
        
        # Convert to PIL Image
        img = Image.fromarray(img_array, mode='L')
        
        # Resize to 32x32 using BILINEAR resampling
        img = img.resize((32, 32), Image.BILINEAR)
        
        # Convert to RGB (3 channels)
        img = img.convert('RGB')
        
        # Save as PNG
        img.save(output_path)
        converted += 1
        
        # Print progress every 500 images
        if (idx + 1) % 500 == 0:
            print(f"  Processed {idx + 1} images...")
    
    return label_counts, converted, skipped


def main():
    parser = argparse.ArgumentParser(
        description='Convert Fashion-MNIST Excel to PNG images'
    )
    parser.add_argument(
        '--limit', 
        type=int, 
        default=5000,
        help='Maximum number of images to convert (default: 5000)'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='fashion-mnist_train',
        help='Input file path without extension (default: fashion-mnist_train)'
    )
    args = parser.parse_args()
    
    print(f"Fashion-MNIST Dataset Preparation")
    print(f"=" * 40)
    
    # Load data
    df = load_fashion_mnist(args.input)
    print(f"Loaded {len(df)} rows")
    print(f"Columns: label + {len(df.columns) - 1} pixels")
    
    # Convert to PNG
    output_dir = "data/kodak"
    print(f"\nConverting to PNG (limit: {args.limit})...")
    
    label_counts, converted, skipped = convert_to_png(df, output_dir, args.limit)
    
    # Print summary
    total = converted + skipped
    print(f"\nDone! {total} images saved to {output_dir}/")
    print(f"  Converted: {converted}")
    print(f"  Skipped (already exist): {skipped}")
    print(f"\nLabel distribution: {dict(sorted(label_counts.items()))}")


if __name__ == "__main__":
    main()
