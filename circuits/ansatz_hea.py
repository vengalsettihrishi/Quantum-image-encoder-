"""
Hardware-Efficient Ansatz (HEA) for the hybrid autoencoder.

This ansatz is designed to be efficient on quantum hardware by using gates
that are native to IBM hardware: RY, RZ, and CNOT. This minimizes gate
compilation overhead when running on real quantum devices.
"""

import pennylane as qml


def hea_ansatz(weights, n_qubits, n_layers):
    """Apply a Hardware-Efficient Ansatz to the circuit.
    
    The ansatz consists of repeated layers of:
    1. Single-qubit rotations: RY followed by RZ on each qubit
    2. Entangling layer: CNOT gates between adjacent qubits (linear entanglement)
    
    Weight tensor shape: (n_layers, n_qubits, 2)
        - weights[l, i, 0] = RY angle for qubit i in layer l
        - weights[l, i, 1] = RZ angle for qubit i in layer l
    
    Args:
        weights: Tensor of shape (n_layers, n_qubits, 2) containing rotation angles.
        n_qubits: Number of qubits in the circuit.
        n_layers: Number of ansatz layers to apply.
        
    Note:
        This function applies gates as side effects within a QNode context.
        It does not return anything.
    """
    for l in range(n_layers):
        # Single-qubit rotations
        for i in range(n_qubits):
            qml.RY(weights[l, i, 0], wires=i)
            qml.RZ(weights[l, i, 1], wires=i)
        
        # Linear entanglement: CNOT between adjacent qubits
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])


def hea_weight_shape(n_qubits, n_layers):
    """Return the required shape for HEA weights.
    
    Args:
        n_qubits: Number of qubits in the circuit.
        n_layers: Number of ansatz layers.
        
    Returns:
        dict: Dictionary with key "weights" mapping to shape tuple
              (n_layers, n_qubits, 2).
    """
    return {"weights": (n_layers, n_qubits, 2)}
