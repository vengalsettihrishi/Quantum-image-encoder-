"""
Sprint 1 verification script.
Tests all components created in Sprint 1.
"""

import config
import pennylane as qml
import torch
from data.kodak_loader import get_kodak_loaders, denormalize
from circuits.encoding import angle_encode, amplitude_encode
from circuits.ansatz_hea import hea_ansatz, hea_weight_shape
from circuits.ansatz_strongly_ent import strongly_entangling_ansatz, strongly_entangling_weight_shape

# Test config
assert config.QUBIT_COUNTS == [1,2,3,4,5,6]
assert config.IMAGE_SIZE == 32
print("config OK")

# Test data loader (will skip gracefully if images not present)
try:
    train_loader, val_loader = get_kodak_loaders(config.BATCH_SIZE)
    batch = next(iter(train_loader))
    assert batch.shape == (config.BATCH_SIZE, 3, 32, 32)
    assert batch.min() >= -1.0 and batch.max() <= 1.0
    denoised = denormalize(batch)
    assert denoised.min() >= 0.0 and denoised.max() <= 1.0
    print("data loader OK")
except FileNotFoundError:
    print("data loader SKIPPED (no images found — place kodak images in data/kodak/)")

# Test angle encoding
n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)
@qml.qnode(dev)
def test_angle():
    angle_encode(torch.tensor([0.1, 0.2, 0.3, 0.4]), n_qubits)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
result = test_angle()
assert len(result) == n_qubits
print("angle encoding OK")

# Test amplitude encoding
@qml.qnode(dev)
def test_amplitude():
    amplitude_encode(torch.rand(2**n_qubits), n_qubits)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
result = test_amplitude()
assert len(result) == n_qubits
print("amplitude encoding OK")

# Test HEA
n_layers = 2
shape = hea_weight_shape(n_qubits, n_layers)["weights"]
weights = torch.rand(shape)
@qml.qnode(dev)
def test_hea():
    angle_encode(torch.tensor([0.1, 0.2, 0.3, 0.4]), n_qubits)
    hea_ansatz(weights, n_qubits, n_layers)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
result = test_hea()
assert len(result) == n_qubits
print("HEA ansatz OK")

# Test strongly entangling
shape_se = strongly_entangling_weight_shape(n_qubits, n_layers)["weights"]
weights_se = torch.rand(shape_se)
@qml.qnode(dev)
def test_se():
    angle_encode(torch.tensor([0.1, 0.2, 0.3, 0.4]), n_qubits)
    strongly_entangling_ansatz(weights_se, n_qubits, n_layers)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
result = test_se()
assert len(result) == n_qubits
print("Strongly entangling ansatz OK")

print("\nSPRINT 1 COMPLETE")
