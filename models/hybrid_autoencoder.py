"""
Hybrid quantum-classical autoencoder model.

Assembles the classical CNN encoder, quantum layer, and classical CNN decoder
into a single nn.Module. This is the main model that training scripts will use.
"""

import torch.nn as nn

import config
from models.cnn_encoder import CNNEncoder
from models.cnn_decoder import CNNDecoder
from models.quantum_layer import make_quantum_layer


class HybridAutoencoder(nn.Module):
    """Hybrid quantum-classical autoencoder for image compression.
    
    Architecture:
        1. Classical CNN encoder: 32x32x3 image → latent vector
        2. Quantum layer: latent vector → quantum processing → measurements
        3. Classical CNN decoder: measurements → reconstructed 32x32x3 image
    
    The latent size depends on the encoding method:
        - Angle encoding: latent_size = n_qubits
        - Amplitude encoding: latent_size = 2^n_qubits
    
    The quantum layer always outputs n_qubits values (one per qubit measurement).
    """
    
    def __init__(self, n_qubits, encoding, n_layers, ansatz,
                 backend=config.SIM_BACKEND, shots=None):
        """Initialize the hybrid autoencoder.
        
        Args:
            n_qubits: Number of qubits in the quantum circuit.
            encoding: Encoding method ('angle' or 'amplitude').
            n_layers: Number of ansatz layers.
            ansatz: Ansatz type ('hea' or 'strongly_entangling').
            backend: PennyLane backend device name. Defaults to config.SIM_BACKEND.
            shots: Number of measurement shots. None for exact simulation.
        """
        super(HybridAutoencoder, self).__init__()
        
        # Compute encoder output size based on encoding method
        if encoding == "angle":
            encoder_output_size = n_qubits
        elif encoding == "amplitude":
            encoder_output_size = 2 ** n_qubits
        else:
            raise ValueError(f"Unknown encoding method: {encoding}")
        
        # Instantiate components
        self.encoder = CNNEncoder(latent_size=encoder_output_size)
        self.q_layer = make_quantum_layer(
            n_qubits, encoding, n_layers, ansatz, backend, shots
        )
        self.decoder = CNNDecoder(input_size=n_qubits)
        
        # Store configuration for reference
        self.n_qubits = n_qubits
        self.encoding = encoding
        self.n_layers = n_layers
        self.ansatz = ansatz
    
    def forward(self, x):
        """Forward pass through the hybrid autoencoder.
        
        Args:
            x: Input tensor of shape (B, 3, 32, 32).
            
        Returns:
            Reconstructed image tensor of shape (B, 3, 32, 32).
        """
        # Encode image to latent vector
        latent = self.encoder(x)  # (B, encoder_output_size)
        
        # Process through quantum layer
        q_out = self.q_layer(latent)  # (B, n_qubits)
        
        # Decode to reconstructed image
        reconstruction = self.decoder(q_out)  # (B, 3, 32, 32)
        
        return reconstruction
