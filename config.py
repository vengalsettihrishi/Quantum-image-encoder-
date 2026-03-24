"""
Configuration file for hybrid quantum-classical autoencoder project.
Single source of truth - all other files import from here.
"""

# Quantum circuit configurations
QUBIT_COUNTS = [1, 2, 3, 4, 5, 6]
ENCODING_METHODS = ["angle", "amplitude"]
ANSATZ_LAYERS = [1, 2, 3]
ANSATZ_TYPES = ["hea", "strongly_entangling"]

# Image processing
IMAGE_SIZE = 32

# Training hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 30

# Dataset paths
KODAK_PATH = "data/kodak/"
CLIC_PATH = "data/clic/"

# Output paths
RESULTS_PATH = "results/"
FIGURES_PATH = "results/figures/"
CHECKPOINTS_PATH = "results/checkpoints/"

# Quantum backend configurations
SIM_BACKEND = "default.qubit"
IBM_BACKEND = "qiskit.ibmq"
IONQ_BACKEND = "braket.aws.qubit"

# Hardware device names
IBM_DEVICE_NAME = "ibm_nairobi"
IONQ_DEVICE_ARN = "arn:aws:braket:::device/qpu/ionq/ionQdevice"

# Measurement shots for quantum circuits
SHOTS = 1000


def get_checkpoint_path(n_qubits, encoding, n_layers, ansatz):
    """Returns the path for a model checkpoint given a config.
    
    Args:
        n_qubits: Number of qubits in the quantum circuit
        encoding: Encoding method ('angle' or 'amplitude')
        n_layers: Number of ansatz layers
        ansatz: Ansatz type ('hea' or 'strongly_entangling')
    
    Returns:
        str: Path to the checkpoint file
    """
    import os
    os.makedirs(CHECKPOINTS_PATH, exist_ok=True)
    return f"{CHECKPOINTS_PATH}{n_qubits}q_{encoding}_{n_layers}l_{ansatz}.pt"
