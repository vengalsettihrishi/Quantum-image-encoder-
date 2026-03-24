"""
Strongly Entangling Layers ansatz for the hybrid autoencoder.

This ansatz uses PennyLane's built-in StronglyEntanglingLayers which provides
greater expressibility than HEA but results in deeper circuits. This can lead
to worse performance on noisy hardware due to increased decoherence.

Used as a comparison point to evaluate the trade-off between circuit
expressibility and hardware noise resilience.
"""

import pennylane as qml


def strongly_entangling_ansatz(weights, n_qubits, n_layers):
    """Apply a Strongly Entangling Layers ansatz to the circuit.
    
    Uses PennyLane's built-in StronglyEntanglingLayers which implements
    a more expressive ansatz with full entanglement between all qubits.
    
    Weight tensor shape must match qml.StronglyEntanglingLayers.shape(n_layers, n_qubits),
    which is (n_layers, n_qubits, 3) - three rotation angles per qubit per layer.
    
    Args:
        weights: Tensor of shape matching StronglyEntanglingLayers.shape(n_layers, n_qubits).
        n_qubits: Number of qubits in the circuit.
        n_layers: Number of ansatz layers to apply.
        
    Note:
        This function applies gates as side effects within a QNode context.
        It does not return anything.
    """
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))


def strongly_entangling_weight_shape(n_qubits, n_layers):
    """Return the required shape for strongly entangling ansatz weights.
    
    Args:
        n_qubits: Number of qubits in the circuit.
        n_layers: Number of ansatz layers.
        
    Returns:
        dict: Dictionary with key "weights" mapping to the shape tuple
              required by StronglyEntanglingLayers.
    """
    return {"weights": qml.StronglyEntanglingLayers.shape(n_layers, n_qubits)}
