"""
Kodak image dataset loader for the hybrid quantum-classical autoencoder.

The Kodak dataset consists of 24 PNG images (kodim01.png through kodim24.png).
Images must be placed manually in data/kodak/ directory.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

import config


class KodakDataset(Dataset):
    """Kodak image dataset.
    
    Loads PNG images from the Kodak dataset directory.
    Images are converted to RGB format and optionally transformed.
    """
    
    def __init__(self, root_dir=None, transform=None):
        """Initialize the Kodak dataset.
        
        Args:
            root_dir: Path to the directory containing Kodak images.
                      Defaults to config.KODAK_PATH.
            transform: Optional torchvision transforms to apply to images.
        """
        self.root_dir = root_dir or config.KODAK_PATH
        self.transform = transform
        
        # Collect all PNG file paths
        self.image_paths = sorted([
            os.path.join(self.root_dir, fname)
            for fname in os.listdir(self.root_dir)
            if fname.lower().endswith('.png')
        ])
        
        if len(self.image_paths) == 0:
            raise FileNotFoundError(
                f"No PNG images found in {self.root_dir}. "
                "Please place Kodak images (kodim01.png through kodim24.png) in this directory."
            )
    
    def __len__(self):
        """Return the number of images in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """Load and return the image at the given index.
        
        Args:
            idx: Index of the image to load.
            
        Returns:
            Tensor: Transformed image tensor.
        """
        img_path = self.image_paths[idx]
        
        # Load image and convert to RGB
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        
        return image


def get_kodak_loaders(batch_size=None):
    """Create train and validation DataLoaders for the Kodak dataset.
    
    Args:
        batch_size: Batch size for the DataLoaders. Defaults to config.BATCH_SIZE.
        
    Returns:
        tuple: (train_loader, val_loader) DataLoader objects.
    """
    batch_size = batch_size or config.BATCH_SIZE
    
    # Default transform pipeline: resize to 32x32, normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Load full dataset
    full_dataset = KodakDataset(transform=transform)
    
    # 80/20 train/val split
    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # Reproducible split
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader


def denormalize(tensor):
    """Reverse the normalization applied to image tensors.
    
    The normalization maps pixel values to [-1, 1].
    This function maps them back to [0, 1].
    
    Args:
        tensor: Normalized image tensor with values in [-1, 1].
        
    Returns:
        Tensor: Denormalized tensor with values in [0, 1].
    """
    return torch.clamp(tensor * 0.5 + 0.5, 0.0, 1.0)
