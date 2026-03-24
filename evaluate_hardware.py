"""
Hardware evaluation for the hybrid quantum-classical autoencoder.

Loads trained model checkpoints, swaps the quantum backend to real hardware
(IBM Quantum or IonQ via AWS Braket), and runs forward-pass-only evaluation.
Never trains. Never backprops.
"""

import torch
import os
import config
from models.hybrid_autoencoder import HybridAutoencoder
from evaluate_sim import compute_metrics
from data.kodak_loader import get_kodak_loaders


def load_ibmq_device():
    """Load and configure IBM Quantum device.
    
    Imports qiskit_ibm_provider inside this function (not at module level)
    to avoid import errors for users without IBM Quantum credentials.
    
    Returns:
        IBMProvider: The configured IBM Quantum provider.
        
    Raises:
        EnvironmentError: If IBMQ_TOKEN is not set in environment.
    """
    if "IBMQ_TOKEN" not in os.environ:
        raise EnvironmentError(
            "IBMQ_TOKEN environment variable not set. "
            "Please set your IBM Quantum API token:\n"
            "  export IBMQ_TOKEN=your_api_token"
        )
    
    from qiskit_ibm_provider import IBMProvider
    
    # Save account credentials
    IBMProvider.save_account(token=os.environ["IBMQ_TOKEN"], overwrite=True)
    
    # Return provider (PennyLane will use it via the qiskit.ibmq backend string)
    return IBMProvider()


def load_ionq_device():
    """Load and configure IonQ device via AWS Braket.
    
    Verifies AWS credentials are available in the environment.
    Actual device access is handled by PennyLane's braket.aws.qubit backend.
    
    Returns:
        None: boto3 credentials are loaded from environment automatically.
        
    Raises:
        EnvironmentError: If AWS credentials are not set in environment.
    """
    if "AWS_ACCESS_KEY_ID" not in os.environ or "AWS_SECRET_ACCESS_KEY" not in os.environ:
        raise EnvironmentError(
            "AWS credentials not set. Please set:\n"
            "  export AWS_ACCESS_KEY_ID=your_access_key\n"
            "  export AWS_SECRET_ACCESS_KEY=your_secret_key\n"
            "  export AWS_DEFAULT_REGION=us-east-1"
        )
    
    # Import boto3 to verify AWS credentials are available
    import boto3
    
    # boto3 credentials are loaded from environment automatically
    return None


def evaluate_on_hardware(checkpoint_path, backend, n_qubits, encoding,
                         n_layers, ansatz, shots=None):
    """Evaluate a trained model on quantum hardware.
    
    Loads a checkpoint, configures the model for hardware execution,
    and runs forward-pass-only evaluation. Never trains or backprops.
    
    Args:
        checkpoint_path: Path to the saved model checkpoint.
        backend: PennyLane backend string (config.IBM_BACKEND or config.IONQ_BACKEND).
        n_qubits: Number of qubits in the quantum circuit.
        encoding: Encoding method ('angle' or 'amplitude').
        n_layers: Number of ansatz layers.
        ansatz: Ansatz type ('hea' or 'strongly_entangling').
        shots: Number of measurement shots. Defaults to config.SHOTS.
        
    Returns:
        dict: Evaluation results including metrics and configuration.
    """
    if shots is None:
        shots = config.SHOTS
    
    # Step 1: Load credentials for the requested backend
    device_kwargs = {}
    
    if backend == config.IBM_BACKEND:
        load_ibmq_device()
        device_kwargs = {"backend": config.IBM_DEVICE_NAME}
    elif backend == config.IONQ_BACKEND:
        load_ionq_device()
        device_kwargs = {
            "device_arn": config.IONQ_DEVICE_ARN,
            "s3_destination_folder": None
        }
    
    # Step 2: Instantiate model with hardware backend
    model = HybridAutoencoder(
        n_qubits, encoding, n_layers, ansatz,
        backend=backend, shots=shots
    )
    
    # Step 3: Load trained weights from checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # Step 4: Load data and evaluate
    _, val_loader = get_kodak_loaders(config.BATCH_SIZE)
    
    with torch.no_grad():
        metrics = compute_metrics(model, val_loader)
    
    # Step 5: Return results
    return {
        "backend": backend,
        "n_qubits": n_qubits,
        "encoding": encoding,
        "n_layers": n_layers,
        "ansatz": ansatz,
        "psnr": metrics["psnr"],
        "ssim": metrics["ssim"],
        "shots": shots,
    }


def run_hardware_evaluation(best_configs):
    """Run hardware evaluation for multiple configurations.
    
    Evaluates each configuration on both IBM Quantum and IonQ backends.
    Saves results to CSV.
    
    Args:
        best_configs: List of config dicts from sweep.get_best_configs().
                      Each dict has keys: n_qubits, encoding, n_layers, ansatz.
                      
    Returns:
        list: List of result dicts for each backend evaluation.
    """
    results = []
    
    backends = [config.IBM_BACKEND, config.IONQ_BACKEND]
    
    for cfg in best_configs:
        n_qubits = cfg["n_qubits"]
        encoding = cfg["encoding"]
        n_layers = cfg["n_layers"]
        ansatz = cfg["ansatz"]
        
        checkpoint_path = config.get_checkpoint_path(
            n_qubits, encoding, n_layers, ansatz
        )
        
        for backend in backends:
            print(f"\nEvaluating on {backend}: {n_qubits}q {encoding} {n_layers}L {ansatz}")
            
            try:
                result = evaluate_on_hardware(
                    checkpoint_path, backend,
                    n_qubits, encoding, n_layers, ansatz
                )
                results.append(result)
                print(f"  PSNR: {result['psnr']:.2f} dB, SSIM: {result['ssim']:.4f}")
                
            except Exception as e:
                print(f"  ERROR: {e}")
                results.append({
                    "backend": backend,
                    "n_qubits": n_qubits,
                    "encoding": encoding,
                    "n_layers": n_layers,
                    "ansatz": ansatz,
                    "psnr": None,
                    "ssim": None,
                    "shots": config.SHOTS,
                    "error": str(e)
                })
    
    # Save results to CSV
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(f"{config.RESULTS_PATH}hardware_results.csv", index=False)
    print(f"\nHardware results saved to {config.RESULTS_PATH}hardware_results.csv")
    
    return results
