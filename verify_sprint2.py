"""
Sprint 2 verification script.
Tests all model components created in Sprint 2.
"""

import torch
import config
from models.cnn_encoder import CNNEncoder
from models.cnn_decoder import CNNDecoder
from models.quantum_layer import make_quantum_layer
from models.hybrid_autoencoder import HybridAutoencoder

# Test encoder
for latent_size in [1, 2, 4, 6, 64]:
    enc = CNNEncoder(latent_size=latent_size)
    x = torch.randn(2, 3, 32, 32)
    out = enc(x)
    assert out.shape == (2, latent_size), f"Encoder failed for latent_size={latent_size}"
    assert out.min() >= -1.0 and out.max() <= 1.0, "Encoder output not in [-1,1]"
print("CNNEncoder OK")

# Test decoder
for n_qubits in [1, 2, 4, 6]:
    dec = CNNDecoder(input_size=n_qubits)
    x = torch.randn(2, n_qubits)
    out = dec(x)
    assert out.shape == (2, 3, 32, 32), f"Decoder failed for n_qubits={n_qubits}"
print("CNNDecoder OK")

# Test quantum layer (angle encoding, HEA, simulator)
for n_qubits in [1, 2, 3, 4]:
    ql = make_quantum_layer(n_qubits, "angle", 1, "hea", "default.qubit")
    x = torch.randn(1, n_qubits)
    out = ql(x)
    assert out.shape == (1, n_qubits), f"QL failed for n_qubits={n_qubits}"
print("Quantum layer (angle+HEA) OK")

# Test quantum layer (amplitude encoding)
for n_qubits in [1, 2, 3]:
    ql = make_quantum_layer(n_qubits, "amplitude", 1, "hea", "default.qubit")
    x = torch.randn(1, 2**n_qubits)
    out = ql(x)
    assert out.shape == (1, n_qubits)
print("Quantum layer (amplitude+HEA) OK")

# Test full hybrid autoencoder end-to-end
configs_to_test = [
    (1, "angle", 1, "hea"),
    (2, "angle", 2, "hea"),
    (3, "amplitude", 1, "hea"),
    (4, "angle", 1, "strongly_entangling"),
]
for n_qubits, encoding, n_layers, ansatz in configs_to_test:
    model = HybridAutoencoder(n_qubits, encoding, n_layers, ansatz)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    assert out.shape == (2, 3, 32, 32), f"Full model failed: {n_qubits}q {encoding}"
print("HybridAutoencoder end-to-end OK")

print("\nSPRINT 2 COMPLETE")
