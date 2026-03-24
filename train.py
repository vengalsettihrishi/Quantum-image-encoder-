"""
Training script for a single model configuration on the simulator.

This module trains one hybrid autoencoder configuration and saves the
checkpoint. It is designed to be called by sweep.py in a loop over all
configurations. Never touches real hardware — always uses config.SIM_BACKEND.
"""

import torch
import torch.nn as nn
import os
import config
from data.kodak_loader import get_kodak_loaders
from models.hybrid_autoencoder import HybridAutoencoder
from evaluate_sim import compute_metrics, save_sample_reconstructions


def train_model(n_qubits, encoding, n_layers, ansatz, device=None):
    """Train a hybrid autoencoder model with the specified configuration.
    
    Trains the model on the Kodak dataset using the simulator backend.
    If a checkpoint already exists, skips training and loads results.
    
    Args:
        n_qubits: Number of qubits in the quantum circuit.
        encoding: Encoding method ('angle' or 'amplitude').
        n_layers: Number of ansatz layers.
        ansatz: Ansatz type ('hea' or 'strongly_entangling').
        device: Device to train on. If None, uses CUDA if available.
        
    Returns:
        dict: Training results including metrics and loss history.
    """
    # Step 1: Skip if checkpoint exists
    checkpoint_path = config.get_checkpoint_path(n_qubits, encoding, n_layers, ansatz)
    if os.path.exists(checkpoint_path):
        print(f"Checkpoint exists, skipping: {checkpoint_path}")
        return load_results_from_checkpoint(checkpoint_path, n_qubits, encoding,
                                            n_layers, ansatz)
    
    # Step 2: Setup
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Training on device: {device}")
    
    model = HybridAutoencoder(n_qubits, encoding, n_layers, ansatz,
                               backend=config.SIM_BACKEND, shots=None)
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.MSELoss()
    
    train_loader, val_loader = get_kodak_loaders(config.BATCH_SIZE)
    
    # Step 3: Training loop
    train_losses = []
    val_losses = []
    
    for epoch in range(config.EPOCHS):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        
        # Validation phase
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                reconstruction = model(batch)
                loss = criterion(reconstruction, batch)
                epoch_val_loss += loss.item()
        
        train_losses.append(epoch_train_loss / len(train_loader))
        val_losses.append(epoch_val_loss / len(val_loader))
        
        print(f"  Epoch {epoch+1}/{config.EPOCHS} — "
              f"train: {train_losses[-1]:.4f}  val: {val_losses[-1]:.4f}")
    
    # Step 4: Save checkpoint
    torch.save({
        "model_state_dict": model.state_dict(),
        "n_qubits": n_qubits,
        "encoding": encoding,
        "n_layers": n_layers,
        "ansatz": ansatz,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }, checkpoint_path)
    print(f"  Saved checkpoint: {checkpoint_path}")
    
    # Step 5: Compute final metrics
    metrics = compute_metrics(model, val_loader, device)
    print(f"  Final metrics — PSNR: {metrics['psnr']:.2f} dB, SSIM: {metrics['ssim']:.4f}")
    
    # Step 6: Save sample reconstructions
    sample_path = f"{config.FIGURES_PATH}samples_{n_qubits}q_{encoding}_{n_layers}l_{ansatz}.png"
    os.makedirs(config.FIGURES_PATH, exist_ok=True)
    save_sample_reconstructions(model, val_loader, sample_path, device=device)
    print(f"  Saved sample reconstructions: {sample_path}")
    
    # Step 7: Return results dict
    return {
        "n_qubits": n_qubits,
        "encoding": encoding,
        "n_layers": n_layers,
        "ansatz": ansatz,
        "psnr": metrics["psnr"],
        "ssim": metrics["ssim"],
        "train_loss_final": train_losses[-1],
        "val_loss_final": val_losses[-1],
        "train_losses": train_losses,
        "val_losses": val_losses,
    }


def load_results_from_checkpoint(checkpoint_path, n_qubits, encoding,
                                  n_layers, ansatz):
    """Load results from an existing checkpoint without retraining.
    
    Reconstructs the model, loads the saved weights, and computes
    metrics on the validation set. This allows sweep.py to resume
    interrupted sweeps without retraining completed configurations.
    
    Args:
        checkpoint_path: Path to the saved checkpoint file.
        n_qubits: Number of qubits in the quantum circuit.
        encoding: Encoding method ('angle' or 'amplitude').
        n_layers: Number of ansatz layers.
        ansatz: Ansatz type ('hea' or 'strongly_entangling').
        
    Returns:
        dict: Results dict matching train_model output format.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Reconstruct model and load state dict
    model = HybridAutoencoder(n_qubits, encoding, n_layers, ansatz,
                               backend=config.SIM_BACKEND, shots=None)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    
    # Get validation loader
    _, val_loader = get_kodak_loaders(config.BATCH_SIZE)
    
    # Compute metrics
    metrics = compute_metrics(model, val_loader, device)
    
    return {
        "n_qubits": n_qubits,
        "encoding": encoding,
        "n_layers": n_layers,
        "ansatz": ansatz,
        "psnr": metrics["psnr"],
        "ssim": metrics["ssim"],
        "train_loss_final": checkpoint["train_losses"][-1],
        "val_loss_final": checkpoint["val_losses"][-1],
        "train_losses": checkpoint["train_losses"],
        "val_losses": checkpoint["val_losses"],
    }
