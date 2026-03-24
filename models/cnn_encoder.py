"""
Classical CNN encoder for the hybrid quantum-classical autoencoder.

Compresses a 32x32x3 image into a latent vector of specified size.
The output is constrained to [-1, 1] via Tanh activation, which is
critical for compatibility with angle encoding (mapped to [-π, π]).
"""

import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    """CNN encoder that compresses images into latent vectors.
    
    Architecture:
        - 3 convolutional blocks with MaxPool (32→16→8→4)
        - 2 fully connected layers with Tanh output activation
    
    The Tanh activation constrains outputs to [-1, 1], which is the
    valid range for angle encoding (mapped to [-π, π] rotations).
    """
    
    def __init__(self, latent_size: int):
        """Initialize the CNN encoder.
        
        Args:
            latent_size: Size of the output latent vector.
                         For angle encoding: should equal n_qubits.
                         For amplitude encoding: should equal 2^n_qubits.
        """
        super(CNNEncoder, self).__init__()
        
        self.latent_size = latent_size
        
        # Convolutional layers: 32 → 16 → 8 → 4
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 → 16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16 → 8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8 → 4
        )
        
        # Fully connected layers: 64 * 4 * 4 = 1024 → latent_size
        self.fc_layers = nn.Sequential(
            nn.Flatten(),  # 64 * 4 * 4 = 1024
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, latent_size),
            nn.Tanh()  # Outputs in [-1, 1] for quantum encoding
        )
    
    def forward(self, x):
        """Encode input images to latent vectors.
        
        Args:
            x: Input tensor of shape (B, 3, 32, 32).
            
        Returns:
            Latent tensor of shape (B, latent_size) with values in [-1, 1].
        """
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x
