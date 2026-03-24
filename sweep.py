"""
Sweep orchestration for the hybrid quantum-classical autoencoder.

Runs training across all configurations defined in config.py, saves results
to CSV, and identifies the best configurations for hardware evaluation.
"""

import pandas as pd
import os
import pennylane as qml
import torch

import config
from train import train_model
from circuits.encoding import angle_encode, amplitude_encode
from circuits.ansatz_hea import hea_ansatz, hea_weight_shape
from circuits.ansatz_strongly_ent import strongly_entangling_ansatz, strongly_entangling_weight_shape


def get_circuit_depth(n_qubits, encoding, n_layers, ansatz):
    """Get the circuit depth for a given configuration using qml.specs.
    
    Creates a dummy circuit matching the configuration and uses PennyLane's
    specs feature to extract the circuit depth without running on hardware.
    
    Args:
        n_qubits: Number of qubits in the circuit.
        encoding: Encoding method ('angle' or 'amplitude').
        n_layers: Number of ansatz layers.
        ansatz: Ansatz type ('hea' or 'strongly_entangling').
        
    Returns:
        int: Circuit depth (number of sequential gate layers).
    """
    dev = qml.device("default.qubit", wires=n_qubits)
    
    # Get weight shapes
    if ansatz == "hea":
        weight_shapes = hea_weight_shape(n_qubits, n_layers)
    else:
        weight_shapes = strongly_entangling_weight_shape(n_qubits, n_layers)
    
    # Create dummy weights
    weights = torch.randn(weight_shapes["weights"])
    
    # Determine input size based on encoding
    if encoding == "angle":
        input_size = n_qubits
    else:
        input_size = 2 ** n_qubits
    
    dummy_inputs = torch.randn(input_size)
    
    @qml.qnode(dev)
    def circuit(inputs, weights):
        if encoding == "angle":
            angle_encode(inputs, n_qubits)
        elif encoding == "amplitude":
            amplitude_encode(inputs, n_qubits)
        
        if ansatz == "hea":
            hea_ansatz(weights, n_qubits, n_layers)
        elif ansatz == "strongly_entangling":
            strongly_entangling_ansatz(weights, n_qubits, n_layers)
        
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    
    # Use specs to get circuit depth
    spec = qml.specs(circuit)(dummy_inputs, weights)
    return spec['resources'].depth


def run_sweep():
    """Run the full simulator sweep across all configurations.
    
    Iterates over all combinations of qubit counts, encoding methods,
    ansatz layers, and ansatz types defined in config.py. Trains each
    model and collects results in a DataFrame.
    
    Returns:
        pd.DataFrame: Results for all configurations.
    """
    all_results = []
    
    # Calculate total number of configurations
    total = (len(config.QUBIT_COUNTS) * len(config.ENCODING_METHODS) *
             len(config.ANSATZ_LAYERS) * len(config.ANSATZ_TYPES))
    completed = 0
    
    print(f"Starting sweep over {total} configurations...")
    
    for n_qubits in config.QUBIT_COUNTS:
        for encoding in config.ENCODING_METHODS:
            for n_layers in config.ANSATZ_LAYERS:
                for ansatz in config.ANSATZ_TYPES:
                    completed += 1
                    print(f"\n[{completed}/{total}] Training: {n_qubits}q "
                          f"{encoding} {n_layers}L {ansatz}")
                    
                    try:
                        result = train_model(n_qubits, encoding, n_layers, ansatz)
                        
                        # Add circuit depth
                        depth = get_circuit_depth(n_qubits, encoding, n_layers, ansatz)
                        result["circuit_depth"] = depth
                        
                        all_results.append(result)
                        
                    except Exception as e:
                        print(f"  ERROR: {e}")
                        all_results.append({
                            "n_qubits": n_qubits,
                            "encoding": encoding,
                            "n_layers": n_layers,
                            "ansatz": ansatz,
                            "psnr": None,
                            "ssim": None,
                            "error": str(e)
                        })
    
    # Create DataFrame and save
    df = pd.DataFrame(all_results)
    os.makedirs(config.RESULTS_PATH, exist_ok=True)
    df.to_csv(f"{config.RESULTS_PATH}sweep_results.csv", index=False)
    print(f"\nSweep complete. Results saved to {config.RESULTS_PATH}sweep_results.csv")
    
    # Print summary table
    summary_cols = ["n_qubits", "encoding", "n_layers", "ansatz", "psnr", "ssim", "circuit_depth"]
    # Only include columns that exist
    available_cols = [c for c in summary_cols if c in df.columns]
    summary = df[available_cols].sort_values("psnr", ascending=False)
    print("\nTop 10 configurations by PSNR:")
    print(summary.head(10).to_string(index=False))
    
    return df


def get_best_configs(df, n=2):
    """Get the top n configurations by PSNR.
    
    Filters out configurations with errors and returns the best
    performing configurations for hardware evaluation.
    
    Args:
        df: DataFrame with sweep results.
        n: Number of top configurations to return.
        
    Returns:
        list: List of dicts with keys n_qubits, encoding, n_layers, ansatz.
    """
    # Filter rows where psnr is not None
    valid_df = df[df["psnr"].notna()]
    
    # Sort by PSNR descending
    sorted_df = valid_df.sort_values("psnr", ascending=False)
    
    # Return top n as list of dicts
    top_rows = sorted_df.head(n)
    return [
        {
            "n_qubits": row["n_qubits"],
            "encoding": row["encoding"],
            "n_layers": row["n_layers"],
            "ansatz": row["ansatz"]
        }
        for _, row in top_rows.iterrows()
    ]


if __name__ == "__main__":
    df = run_sweep()
    best = get_best_configs(df, n=2)
    print("\nBest configs for hardware evaluation:")
    for cfg in best:
        print(f"  {cfg}")
