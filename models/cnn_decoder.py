"""
Classical CNN decoder for the hybrid quantum-classical autoencoder.

Reconstructs a 32x32x3 image from the quantum circuit output.
The quantum circuit always outputs n_qubits numbers regardless of
encoding method, so input_size here is always n_qubits.
"""

import torch
import torch.nn as nn


class CNNDecoder(nn.Module):
    """CNN decoder that reconstructs images from quantum circuit outputs.
    
    Architecture:
        - 2 fully connected layers (input_size → 128 → 1024)
        - 3 transposed convolutional layers (4 → 8 → 16 → 32)
    
    The input_size is always n_qubits (the number of qubit measurements).
    """
    
    def __init__(self, input_size: int):
        """Initialize the CNN decoder.
        
        Args:
            input_size: Size of the input vector (always n_qubits).
        """
        super(CNNDecoder, self).__init__()
        
        self.input_size = input_size
        
        # Fully connected layers: input_size → 128 → 1024
        self.fc_layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1024),
            nn.ReLU(),
        )
        
        # Transposed convolutional layers: 4 → 8 → 16 → 32
        self.conv_layers = nn.Sequential(
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 4 → 8
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 8 → 16
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),   # 16 → 32
            nn.Tanh()  # Output in [-1, 1] to match input normalization
        )
    
    def forward(self, x):
        """Decode quantum outputs to reconstructed images.
        
        Args:
            x: Input tensor of shape (B, input_size) where input_size = n_qubits.
            
        Returns:
            Reconstructed image tensor of shape (B, 3, 32, 32).
        """
        x = self.fc_layers(x)
        x = self.conv_layers(x)
        return x
