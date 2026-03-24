"""
Quantum layer wrapper for the hybrid autoencoder.

Wraps a PennyLane QNode as a PyTorch layer using qml.qnn.TorchLayer.
This is the core quantum component that sits between the classical
encoder and decoder.
"""

import pennylane as qml
import torch

import config
from circuits.encoding import angle_encode, amplitude_encode
from circuits.ansatz_hea import hea_ansatz, hea_weight_shape
from circuits.ansatz_strongly_ent import strongly_entangling_ansatz, strongly_entangling_weight_shape


def make_quantum_layer(n_qubits, encoding, n_layers, ansatz, backend, shots=None):
    """Create a quantum layer that wraps a PennyLane QNode as a PyTorch layer.
    
    The quantum layer:
    1. Encodes classical inputs into a quantum state
    2. Applies a variational ansatz with trainable weights
    3. Measures all qubits and returns expectation values
    
    Args:
        n_qubits: Number of qubits in the circuit.
        encoding: Encoding method ('angle' or 'amplitude').
        n_layers: Number of ansatz layers.
        ansatz: Ansatz type ('hea' or 'strongly_entangling').
        backend: PennyLane backend device name (e.g., 'default.qubit').
        shots: Number of measurement shots. None for exact simulation.
        
    Returns:
        qml.qnn.TorchLayer: A PyTorch-compatible quantum layer.
        
    Notes:
        - For simulator (shots=None): uses backprop for efficient batched gradients.
        - For hardware/shot-based: uses parameter-shift for hardware compatibility.
        - The circuit always outputs exactly n_qubits numbers (one expval per qubit).
        - This is invariant regardless of encoding method or ansatz.
    """
    # Step 1: Create quantum device
    dev = qml.device(backend, wires=n_qubits, shots=shots)
    
    # Choose differentiation method based on whether we're using shots
    # - shots=None (exact simulation): use backprop for efficient batched gradients
    # - shots specified (hardware/finite sampling): use parameter-shift
    if shots is None and backend == "default.qubit":
        diff_method = "backprop"
    else:
        diff_method = "parameter-shift"
    
    # Step 2: Define the QNode with proper closure capture
    def make_circuit(n_q, enc, n_lay, ans):
        """Factory function to create a circuit with captured parameters."""
        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, weights):
            """Quantum circuit for the hybrid autoencoder.
            
            Args:
                inputs: Classical inputs to encode (size depends on encoding method).
                weights: Trainable ansatz weights (shape depends on ansatz type).
                
            Returns:
                List of expectation values, one per qubit (all in [-1, 1]).
            """
            # Encode classical inputs into quantum state
            if enc == "angle":
                angle_encode(inputs, n_q)
            elif enc == "amplitude":
                amplitude_encode(inputs, n_q)
            
            # Apply variational ansatz
            if ans == "hea":
                hea_ansatz(weights, n_q, n_lay)
            elif ans == "strongly_entangling":
                strongly_entangling_ansatz(weights, n_q, n_lay)
            
            # Measure all qubits — returns n_q expectation values in [-1, 1]
            return [qml.expval(qml.PauliZ(i)) for i in range(n_q)]
        
        # Apply broadcast_expand transform for amplitude encoding with parameter-shift
        # AmplitudeEmbedding uses MottonenStatePreparation which doesn't support broadcasting
        # This is only needed when using parameter-shift (not backprop)
        if enc == "amplitude" and diff_method == "parameter-shift":
            circuit = qml.transforms.broadcast_expand(circuit)
        
        return circuit
    
    circuit = make_circuit(n_qubits, encoding, n_layers, ansatz)
    
    # Step 3: Get weight shapes for the ansatz
    if ansatz == "hea":
        weight_shapes = hea_weight_shape(n_qubits, n_layers)
    elif ansatz == "strongly_entangling":
        weight_shapes = strongly_entangling_weight_shape(n_qubits, n_layers)
    
    # Step 4: Return TorchLayer
    return qml.qnn.TorchLayer(circuit, weight_shapes)
