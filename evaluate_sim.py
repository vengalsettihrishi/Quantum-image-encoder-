"""
Evaluation utilities for the hybrid quantum-classical autoencoder.

Provides metrics computation (PSNR, SSIM) and visualization of sample
reconstructions for simulator-trained models.
"""

import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib.pyplot as plt
import os
import config
from data.kodak_loader import denormalize


def compute_metrics(model, data_loader, device="cpu"):
    """Compute PSNR and SSIM metrics for model reconstructions.
    
    Evaluates the model on all batches in the data loader, computing
    peak signal-to-noise ratio (PSNR) and structural similarity index
    (SSIM) for each image.
    
    Args:
        model: The autoencoder model to evaluate.
        data_loader: DataLoader providing images to evaluate.
        device: Device to run computation on ("cpu" or "cuda").
        
    Returns:
        dict: {"psnr": mean_psnr, "ssim": mean_ssim}
    """
    model.eval()
    psnr_values = []
    ssim_values = []
    
    with torch.no_grad():
        for batch in data_loader:
            # Move batch to device
            batch = batch.to(device)
            
            # Run model forward pass
            reconstruction = model(batch)
            
            # Denormalize both original and reconstruction to [0, 1]
            original = denormalize(batch)
            recon = denormalize(reconstruction)
            
            # Convert to numpy arrays with shape (B, H, W, C) for skimage
            original_np = original.cpu().numpy().transpose(0, 2, 3, 1)
            recon_np = recon.cpu().numpy().transpose(0, 2, 3, 1)
            
            # Compute metrics per image
            for i in range(original_np.shape[0]):
                psnr = peak_signal_noise_ratio(
                    original_np[i], recon_np[i], data_range=1.0
                )
                ssim = structural_similarity(
                    original_np[i], recon_np[i], 
                    channel_axis=2, data_range=1.0
                )
                psnr_values.append(psnr)
                ssim_values.append(ssim)
    
    return {
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values))
    }


def save_sample_reconstructions(model, data_loader, save_path, 
                                 n_samples=8, device="cpu"):
    """Save a figure comparing original and reconstructed images.
    
    Creates a 2-row grid showing original images (top) and their
    reconstructions (bottom) for visual inspection of model quality.
    
    Args:
        model: The autoencoder model to evaluate.
        data_loader: DataLoader providing images to reconstruct.
        save_path: Path to save the output PNG file.
        n_samples: Number of image pairs to display.
        device: Device to run computation on ("cpu" or "cuda").
    """
    model.eval()
    
    # Get first batch and take n_samples (or fewer if batch is smaller)
    batch = next(iter(data_loader))
    actual_samples = min(n_samples, batch.shape[0])
    batch = batch[:actual_samples].to(device)
    
    with torch.no_grad():
        reconstruction = model(batch)
    
    # Denormalize to [0, 1]
    original = denormalize(batch).cpu().numpy()
    recon = denormalize(reconstruction).cpu().numpy()
    
    # Create figure with 2 rows, actual_samples columns
    fig, axes = plt.subplots(2, actual_samples, figsize=(2 * actual_samples, 4))
    
    # Handle case where actual_samples is 1 (axes is not a 2D array)
    if actual_samples == 1:
        axes = axes.reshape(2, 1)
    
    for i in range(actual_samples):
        # Original image (top row)
        img_orig = original[i].transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
        axes[0, i].imshow(np.clip(img_orig, 0, 1))
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)
        
        # Reconstructed image (bottom row)
        img_recon = recon[i].transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
        axes[1, i].imshow(np.clip(img_recon, 0, 1))
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)
    
    plt.tight_layout()
    
    # Create parent directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
