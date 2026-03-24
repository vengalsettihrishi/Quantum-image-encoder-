"""
Sprint 3 verification script.
Runs a 2-epoch smoke test to verify training and evaluation work correctly.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import config
from models.hybrid_autoencoder import HybridAutoencoder
from evaluate_sim import compute_metrics, save_sample_reconstructions
import os

# Create synthetic dataset for testing
class SyntheticDataset(Dataset):
    """Synthetic dataset for smoke testing."""
    def __init__(self, n_samples=20):
        self.data = torch.randn(n_samples, 3, 32, 32)
        # Normalize to [-1, 1] like real data
        self.data = torch.tanh(self.data)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

def get_synthetic_loaders(batch_size):
    """Create synthetic data loaders for testing."""
    train_dataset = SyntheticDataset(n_samples=16)
    val_dataset = SyntheticDataset(n_samples=4)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

# Smoke test: train for 2 epochs on 2-qubit angle+HEA model
original_epochs = config.EPOCHS
config.EPOCHS = 2

print("Running 2-epoch smoke test (2q angle HEA)...")
print("Using synthetic data (no Kodak images required for smoke test)")

# Setup model
device = "cpu"
model = HybridAutoencoder(2, "angle", 1, "hea", backend=config.SIM_BACKEND, shots=None)
model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
criterion = nn.MSELoss()

# Get synthetic data loaders
train_loader, val_loader = get_synthetic_loaders(config.BATCH_SIZE)

# Training loop
train_losses = []
for epoch in range(config.EPOCHS):
    model.train()
    epoch_loss = 0.0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        recon = model(batch)
        loss = criterion(recon, batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    train_losses.append(epoch_loss / len(train_loader))
    print(f"  Epoch {epoch+1}/{config.EPOCHS} - train loss: {train_losses[-1]:.4f}")

# Compute metrics
metrics = compute_metrics(model, val_loader, device)
print(f"  PSNR: {metrics['psnr']:.2f} dB")
print(f"  SSIM: {metrics['ssim']:.4f}")

# Save sample reconstructions
os.makedirs(config.FIGURES_PATH, exist_ok=True)
save_sample_reconstructions(model, val_loader, f"{config.FIGURES_PATH}smoke_test_samples.png", device=device)
print(f"  Saved sample reconstructions to {config.FIGURES_PATH}smoke_test_samples.png")

config.EPOCHS = original_epochs

assert metrics["psnr"] > 0, "PSNR should be positive"
assert 0 < metrics["ssim"] <= 1, "SSIM should be in (0, 1]"

print("\nSPRINT 3 SMOKE TEST COMPLETE")
print("To run the full experiment:")
print("  1. Place Kodak images (kodim01.png - kodim24.png) in data/kodak/")
print("  2. Run: python sweep.py")
