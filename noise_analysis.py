"""
Noise analysis and visualization for the hybrid quantum-classical autoencoder.

Produces all paper figures from sweep_results.csv and hardware_results.csv.
Must be runnable independently after sweep.py and evaluate_hardware.py complete.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
import config

# Use non-interactive backend for server/Colab compatibility
matplotlib.use("Agg")


def plot_psnr_vs_qubits(df):
    """Plot PSNR vs qubit count for different encoding methods.
    
    Creates a line plot showing reconstruction quality (PSNR) as a function
    of qubit count, comparing angle and amplitude encoding methods.
    
    Args:
        df: DataFrame from sweep_results.csv.
    """
    # Filter to HEA ansatz only for cleaner comparison
    df_hea = df[df["ansatz"] == "hea"]
    
    plt.figure(figsize=(8, 6))
    
    for encoding in ["angle", "amplitude"]:
        df_enc = df_hea[df_hea["encoding"] == encoding]
        # Group by n_qubits and take mean PSNR across all n_layers
        grouped = df_enc.groupby("n_qubits")["psnr"].mean()
        
        plt.plot(grouped.index, grouped.values, 'o-', linewidth=2, markersize=8,
                 label=f"{encoding.capitalize()} encoding")
    
    plt.xlabel("Number of qubits", fontsize=12)
    plt.ylabel("PSNR (dB)", fontsize=12)
    plt.title("Reconstruction quality vs qubit count (simulator)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = f"{config.FIGURES_PATH}psnr_vs_qubits.png"
    os.makedirs(config.FIGURES_PATH, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_ssim_vs_qubits(df):
    """Plot SSIM vs qubit count for different encoding methods.
    
    Creates a line plot showing structural similarity (SSIM) as a function
    of qubit count, comparing angle and amplitude encoding methods.
    
    Args:
        df: DataFrame from sweep_results.csv.
    """
    # Filter to HEA ansatz only for cleaner comparison
    df_hea = df[df["ansatz"] == "hea"]
    
    plt.figure(figsize=(8, 6))
    
    for encoding in ["angle", "amplitude"]:
        df_enc = df_hea[df_hea["encoding"] == encoding]
        # Group by n_qubits and take mean SSIM across all n_layers
        grouped = df_enc.groupby("n_qubits")["ssim"].mean()
        
        plt.plot(grouped.index, grouped.values, 'o-', linewidth=2, markersize=8,
                 label=f"{encoding.capitalize()} encoding")
    
    plt.xlabel("Number of qubits", fontsize=12)
    plt.ylabel("SSIM", fontsize=12)
    plt.title("Structural similarity vs qubit count (simulator)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = f"{config.FIGURES_PATH}ssim_vs_qubits.png"
    os.makedirs(config.FIGURES_PATH, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_hardware_degradation(sim_df, hw_df, best_config):
    """Plot PSNR degradation on real hardware compared to simulator.
    
    Creates a grouped bar chart comparing simulator PSNR to IBM and IonQ
    hardware PSNR for the best configuration.
    
    Args:
        sim_df: DataFrame from sweep_results.csv.
        hw_df: DataFrame from hardware_results.csv.
        best_config: Dict with n_qubits, encoding, n_layers, ansatz.
    """
    # Extract simulator PSNR for this config
    sim_row = sim_df[
        (sim_df["n_qubits"] == best_config["n_qubits"]) &
        (sim_df["encoding"] == best_config["encoding"]) &
        (sim_df["n_layers"] == best_config["n_layers"]) &
        (sim_df["ansatz"] == best_config["ansatz"])
    ]
    
    if len(sim_row) == 0:
        print(f"Warning: Simulator data not found for best config {best_config}")
        return
    
    sim_psnr = sim_row["psnr"].values[0]
    
    # Extract hardware PSNR values
    hw_row_ibm = hw_df[
        (hw_df["n_qubits"] == best_config["n_qubits"]) &
        (hw_df["encoding"] == best_config["encoding"]) &
        (hw_df["n_layers"] == best_config["n_layers"]) &
        (hw_df["ansatz"] == best_config["ansatz"]) &
        (hw_df["backend"].str.contains("ibmq", case=False, na=False))
    ]
    
    hw_row_ionq = hw_df[
        (hw_df["n_qubits"] == best_config["n_qubits"]) &
        (hw_df["encoding"] == best_config["encoding"]) &
        (hw_df["n_layers"] == best_config["n_layers"]) &
        (hw_df["ansatz"] == best_config["ansatz"]) &
        (hw_df["backend"].str.contains("ionq", case=False, na=False))
    ]
    
    ibm_psnr = hw_row_ibm["psnr"].values[0] if len(hw_row_ibm) > 0 else None
    ionq_psnr = hw_row_ionq["psnr"].values[0] if len(hw_row_ionq) > 0 else None
    
    # Create bar chart
    plt.figure(figsize=(8, 6))
    
    labels = ["Simulator", "IBM Quantum", "IonQ"]
    values = [sim_psnr, ibm_psnr if ibm_psnr else 0, ionq_psnr if ionq_psnr else 0]
    colors = ["#2ecc71", "#3498db", "#e74c3c"]
    
    bars = plt.bar(labels, values, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on top of each bar
    for bar, val in zip(bars, values):
        if val > 0:
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f"{val:.2f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.ylabel("PSNR (dB)", fontsize=12)
    plt.title("PSNR degradation on real hardware (best config)", fontsize=14)
    plt.ylim(0, max(values) * 1.15)
    plt.tight_layout()
    
    save_path = f"{config.FIGURES_PATH}hardware_degradation.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_circuit_depth_vs_qubits(df):
    """Plot circuit depth scaling with qubit count for different ansatzes.
    
    Creates a line plot showing how circuit depth scales with the number
    of qubits, comparing HEA and strongly entangling ansatzes.
    
    Args:
        df: DataFrame from sweep_results.csv.
    """
    # Filter to n_layers=1 for clean comparison
    df_l1 = df[df["n_layers"] == 1]
    
    plt.figure(figsize=(8, 6))
    
    for ansatz in ["hea", "strongly_entangling"]:
        df_ans = df_l1[df_l1["ansatz"] == ansatz]
        # Group by n_qubits and take circuit_depth values
        grouped = df_ans.groupby("n_qubits")["circuit_depth"].mean()
        
        label = "HEA" if ansatz == "hea" else "Strongly entangling"
        plt.plot(grouped.index, grouped.values, 'o-', linewidth=2, markersize=8,
                 label=label)
    
    plt.xlabel("Number of qubits", fontsize=12)
    plt.ylabel("Circuit depth (gate count)", fontsize=12)
    plt.title("Circuit depth scaling with qubit count", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = f"{config.FIGURES_PATH}circuit_depth_vs_qubits.png"
    os.makedirs(config.FIGURES_PATH, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_training_curves(result_dict, save_path):
    """Plot training and validation loss curves.
    
    Creates a line plot showing training and validation loss over epochs.
    
    Args:
        result_dict: Dict containing "train_losses" and "val_losses" lists.
        save_path: Path to save the output PNG file.
    """
    train_losses = result_dict["train_losses"]
    val_losses = result_dict["val_losses"]
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_losses, 'o-', linewidth=2, markersize=6,
             label="Training loss")
    plt.plot(epochs, val_losses, 's-', linewidth=2, markersize=6,
             label="Validation loss")
    
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("MSE Loss", fontsize=12)
    plt.title("Training and validation loss", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def run_all_plots():
    """Generate all plots from sweep and hardware results.
    
    Loads data from CSV files and generates all publication-ready figures.
    Gracefully skips hardware plots if hardware_results.csv doesn't exist.
    """
    # Load simulator results
    sim_csv_path = f"{config.RESULTS_PATH}sweep_results.csv"
    
    if not os.path.exists(sim_csv_path):
        print(f"ERROR: {sim_csv_path} not found. Run sweep.py first.")
        return
    
    sim_df = pd.read_csv(sim_csv_path)
    print(f"Loaded {len(sim_df)} rows from sweep_results.csv")
    
    # Generate simulator plots
    print("\nGenerating simulator plots...")
    plot_psnr_vs_qubits(sim_df)
    plot_ssim_vs_qubits(sim_df)
    
    if "circuit_depth" in sim_df.columns:
        plot_circuit_depth_vs_qubits(sim_df)
    else:
        print("Warning: circuit_depth column not found, skipping circuit depth plot")
    
    # Load hardware results if available
    hw_csv_path = f"{config.RESULTS_PATH}hardware_results.csv"
    
    if os.path.exists(hw_csv_path):
        hw_df = pd.read_csv(hw_csv_path)
        print(f"\nLoaded {len(hw_df)} rows from hardware_results.csv")
        
        # Get best config from simulator results
        best_row = sim_df.loc[sim_df["psnr"].idxmax()]
        best_config = {
            "n_qubits": int(best_row["n_qubits"]),
            "encoding": best_row["encoding"],
            "n_layers": int(best_row["n_layers"]),
            "ansatz": best_row["ansatz"]
        }
        
        print(f"\nBest config: {best_config}")
        plot_hardware_degradation(sim_df, hw_df, best_config)
    else:
        print(f"\nWarning: {hw_csv_path} not found. Skipping hardware degradation plot.")
        print("Run evaluate_hardware.py after setting up cloud credentials.")
    
    print("\nAll plots generated successfully!")


if __name__ == "__main__":
    run_all_plots()
