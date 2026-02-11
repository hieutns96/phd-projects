"""
Patient-Specific Personalization Evaluation for Neural ODE Glucose Prediction

This script implements per-patient fine-tuning and evaluation:
1. Loads a pre-trained base model
2. For each test patient:
   - Splits data into tuning (calibration) and test sets
   - Fine-tunes model on patient's tuning data
   - Evaluates personalized model on patient's test data
3. Aggregates metrics across all patients

Key features:
- Custom lightweight training loop (enables future layer-specific fine-tuning)
- Early stopping to prevent overfitting on small tuning sets
- Per-patient model checkpointing
- Comprehensive metrics reporting
"""

import os
import json
import argparse
from typing import Dict, List, Tuple
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from scipy import stats

from data import create_dataloaders, ShanghaiT1DMDataset
from model import NeuralODEGlucoseControl
from evaluate import mae, rmse, mape


# =============================================================================
# Step 1: Data Preparation Functions
# =============================================================================

def group_samples_by_subject(test_dataset: ShanghaiT1DMDataset) -> Dict[str, List[int]]:
    """
    Build mapping: subject_id -> list of sample indices
    Similar to SubjectBatchSampler logic in data.py
    
    Args:
        test_dataset: Test dataset with subject_ids attribute
    
    Returns:
        Dictionary mapping subject_id to list of sample indices
    """
    by_subject = defaultdict(list)
    for idx, sid in enumerate(test_dataset.subject_ids):
        by_subject[sid].append(idx)
    return dict(by_subject)


def split_patient_data(
    patient_indices: List[int], 
    tuning_day: float = 1.0, 
    sampling_interval: int = 15,
    window_length: int = 4
) -> Tuple[List[int], List[int]]:
    """
    Split patient's samples into tuning and test sets based on time duration.
    
    tuning_day = 1.0 → 1 day = 96 time steps (at 15-min sampling)
    Each sample is a sliding window, so we estimate:
    - Steps per day = (24 * 60) / sampling_interval = 96 steps
    - Tuning steps = tuning_day * steps_per_day
    - Tuning samples ≈ tuning_steps (since windows overlap heavily)
    
    Args:
        patient_indices: List of sample indices for this patient
        tuning_day: Number of days for tuning (default: 1.0)
        sampling_interval: Sampling interval in minutes (15)
        window_length: Length of each window in time steps (default: 4 for 1h)
    
    Returns:
        Tuple of (tuning_indices, test_indices)
    """
    n_samples = len(patient_indices)
    
    # Calculate tuning samples based on time duration
    steps_per_day = (24 * 60) // sampling_interval  # 96 steps for 15-min sampling
    tuning_steps = int(tuning_day * steps_per_day)
    
    # Since windows overlap (stride=1), use tuning_steps directly as sample count
    # Add window_length to account for the window size
    tuning_count = min(tuning_steps + window_length, n_samples)
    tuning_count = max(1, tuning_count)  # Ensure at least 1 sample
    
    tuning_indices = patient_indices[:tuning_count]
    test_indices = patient_indices[tuning_count:]
    
    return tuning_indices, test_indices


def create_loader_from_indices(
    dataset: ShanghaiT1DMDataset, 
    indices: List[int], 
    batch_size: int = 16,
    shuffle: bool = False
) -> DataLoader:
    """
    Create a DataLoader for specific indices of a dataset.
    """
    subset = Subset(dataset, indices)
    return DataLoader(
        subset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        pin_memory=torch.cuda.is_available()
    )


# =============================================================================
# Step 2: Custom Fine-Tuning Loop
# =============================================================================

def finetune_patient_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int = 20,
    lr: float = 1e-4,
    smoothing_weight: float = 0.2,
) -> Tuple[nn.Module, Dict]:
    """
    Fine-tune model on patient-specific tuning data.
    
    Args:
        model: Pre-trained base model
        train_loader: Patient-specific training data loader
        val_loader: Patient-specific validation data loader
        device: Device to train on
        max_epochs: Maximum number of fine-tuning epochs
        lr: Base learning rate
        smoothing_weight: Temporal smoothing loss weight
    """

    if hasattr(model, "encoder"):
        for param in model.encoder.parameters():
            param.requires_grad = False
    
    if hasattr(model, "state_decoder"):
        for param in model.state_decoder.parameters():
            param.requires_grad = True  
            
    model.p1.requires_grad = True
    model.p2.requires_grad = True  
    model.p3.requires_grad = True
    model.Gb.requires_grad = True
    model.Vg.requires_grad = True
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-5)
    
    print(f"    Fine-tuning {len(trainable_params)} parameter groups (ODE + Decoder + Bergman)")
    
    best_val_loss = float('inf')
    best_state = None
    # patience_counter = 0  # Early stopping disabled
    
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(1, max_epochs + 1):
        # Training
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            time_grid, input_seq, targets = batch
            time_grid = time_grid.to(device)
            input_seq = input_seq.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(time_grid, input_seq)
            
            # Extract outputs (same as Trainer._compute_loss)
            if isinstance(outputs, dict):
                pred_mean = outputs["y_pred_mean"]
                physics_outputs = outputs
            else:
                pred_mean = outputs
                physics_outputs = None
                         
                        
            # 1) Standard MAE Loss
            mae_loss = F.smooth_l1_loss(pred_mean, targets)
                        
            # 2) Global Slope Loss (15min to 90min)
            pred_slope = pred_mean[:, 5] - pred_mean[:, 0]
            target_slope = targets[:, 5] - targets[:, 0]
            slope_loss = torch.mean(torch.abs(pred_slope - target_slope))
            
            # 3) Physics Loss (Bergman residual)
            phys_loss = torch.tensor(0.0, device=device)
            if physics_outputs is not None and all(
                k in physics_outputs for k in ("G_seq", "X_seq", "D_seq", "I_ext_seq")
            ):
                G_seq = physics_outputs["G_seq"]  # (B, steps)
                X_seq = physics_outputs["X_seq"]  # (B, steps)
                D_seq = physics_outputs["D_seq"]  # (B, steps)
                I_ext_seq = physics_outputs["I_ext_seq"]  # (B, steps)
            
                # Finite-difference time derivatives
                dt = 15.0  # sampling interval in minutes
                G_dot = (G_seq[:, 1:] - G_seq[:, :-1]) / dt
                X_dot = (X_seq[:, 1:] - X_seq[:, :-1]) / dt
            
                # Use values at step k for RHS
                G_mid = G_seq[:, :-1]
                X_mid = X_seq[:, :-1]
                D_mid = D_seq[:, :-1]
                I_mid = I_ext_seq[:, :-1]
            
                # Bergman parameters (use model's learned values)
                p1 = torch.clamp(torch.relu(model.p1), min=1e-6, max=1.0)
                p2 = torch.clamp(torch.relu(model.p2), min=1e-6, max=1.0)
                p3 = torch.clamp(torch.relu(model.p3), min=1e-6, max=1e-3)
                Gb = model.Gb
                Vg = torch.clamp(torch.relu(model.Vg), min=1.0, max=50.0)
            
                # Residuals of simplified Bergman model
                r_G = G_dot - (-p1 * (G_mid - Gb) - X_mid * G_mid + D_mid / Vg)
                r_X = X_dot - (-p2 * X_mid + p3 * I_mid)
            
                phys_loss = r_G.pow(2).mean() + r_X.pow(2).mean()
                        
            # 4) Temporal smoothing loss
            temporal_smooth_loss = 0.0
            if pred_mean.shape[1] > 1:
                diffs = torch.abs(pred_mean[:, 1:] - pred_mean[:, :-1])
                temporal_smooth_loss = torch.mean(diffs ** 2)
                        
            # Combine: MAE + Global Slope + Physics + Smoothing
            smoothing_weight = 0.1
            phys_weight = 10  # Match training default
            total_loss = (
                mae_loss + 
                0.5 * slope_loss +              
                phys_weight * phys_loss + 
                smoothing_weight * temporal_smooth_loss
            )
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += total_loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_sup_loss = 0.0
        # val_phys_loss = 0.0  # Physics loss disabled
        with torch.no_grad():
            for batch in val_loader:
                time_grid, input_seq, targets = batch
                time_grid = time_grid.to(device)
                input_seq = input_seq.to(device)
                targets = targets.to(device)
                
                outputs = model(time_grid, input_seq)
                
                if isinstance(outputs, dict):
                    pred_mean = outputs["y_pred_mean"]
                    physics_outputs = outputs
                else:
                    pred_mean = outputs
                    physics_outputs = None
                
                # Supervised loss (MAE only) - validation uses pure MAE without smoothing
                val_loss += F.smooth_l1_loss(pred_mean, targets).item()
                val_sup_loss = val_loss # Keep for logging if needed
        
        val_loss /= len(val_loader)
        val_sup_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        # Print progress
        print(f"    Epoch {epoch:2d}/{max_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        # Keep track of best model (without early stopping)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    # Load best weights (keep best model logic)
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, history


# =============================================================================
# Step 3: Paper-Ready Visualization Functions
# =============================================================================

def plot_patient_mae_by_horizon(
    preds: np.ndarray,
    targs: np.ndarray,
    horizons: List[int],
    patient_id: str,
    save_path: str,
    dpi: int = 300
):
    """
    Plot MAE across prediction horizons for a single patient.
    Paper-ready format with error bars.
    
    Args:
        preds: Predictions array (N, H)
        targs: Targets array (N, H)
        horizons: List of horizon times in minutes
        patient_id: Patient identifier string
        save_path: Path to save the figure
        dpi: Resolution for export (default 300 for paper quality)
    """
    # Compute MAE and std for each horizon
    mae_values = []
    mae_stds = []
    
    for i in range(len(horizons)):
        p = preds[:, i]
        t = targs[:, i]
        abs_errors = np.abs(p - t)
        mae_values.append(np.mean(abs_errors))
        mae_stds.append(np.std(abs_errors))
    
    mae_values = np.array(mae_values)
    mae_stds = np.array(mae_stds)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot MAE with error bars
    ax.errorbar(horizons, mae_values, yerr=mae_stds, 
                marker='o', markersize=8, linewidth=2, 
                capsize=5, capthick=2, color='#2E86AB',
                ecolor='#A23B72', elinewidth=2)
    
    ax.set_xlabel('Prediction Horizon (min)', fontsize=12, fontweight='bold')
    ax.set_ylabel('MAE (mg/dL)', fontsize=12, fontweight='bold')
    ax.set_title(f'Patient {patient_id} - MAE Across Prediction Horizons', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks(horizons)
    
    # Add value labels on points
    for h, m in zip(horizons, mae_values):
        ax.annotate(f'{m:.1f}', xy=(h, m), xytext=(0, 10),
                    textcoords='offset points', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved MAE plot: {save_path}")
    plt.close()


def plot_patient_scatter_with_fit(
    preds: np.ndarray,
    targs: np.ndarray,
    horizons: List[int],
    patient_id: str,
    save_path: str,
    dpi: int = 300
):
    """
    Plot scatter plots with best-fit regression line and R² for each horizon.
    Paper-ready format with regression statistics.
    
    Args:
        preds: Predictions array (N, H)
        targs: Targets array (N, H)
        horizons: List of horizon times in minutes
        patient_id: Patient identifier string
        save_path: Path to save the figure
        dpi: Resolution for export (default 300 for paper quality)
    """
    n_horizons = len(horizons)
    n_cols = min(3, n_horizons)
    n_rows = int(np.ceil(n_horizons / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
    if n_horizons == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, h in enumerate(horizons):
        ax = axes[i]
        p = preds[:, i]
        t = targs[:, i]
        
        # Scatter plot
        ax.scatter(t, p, alpha=0.5, s=20, color='#2E86AB', edgecolors='none')
        
        # Best-fit regression line
        slope, intercept, r_value, p_value, std_err = stats.linregress(t, p)
        line_x = np.array([t.min(), t.max()])
        line_y = slope * line_x + intercept
        ax.plot(line_x, line_y, 'r-', linewidth=2, 
                label=f'y={slope:.2f}x+{intercept:.1f}')
        
        # Identity line (y=x)
        mn, mx = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([mn, mx], [mn, mx], 'k--', linewidth=1.5, alpha=0.7, label='y=x')
        
        # Metrics
        mae_val = mae(p, t)
        rmse_val = rmse(p, t)
        r2 = r_value ** 2
        
        ax.set_title(f'{h} min\nMAE={mae_val:.1f}, RMSE={rmse_val:.1f}, R²={r2:.3f}',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Ground Truth (mg/dL)', fontsize=10)
        ax.set_ylabel('Prediction (mg/dL)', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper left', fontsize=8)
        
        # Equal aspect ratio
        ax.set_aspect('equal', adjustable='box')
    
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle(f'Patient {patient_id} - Prediction vs Ground Truth', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved scatter plot: {save_path}")
    plt.close()


def plot_patient_bland_altman(
    preds: np.ndarray,
    targs: np.ndarray,
    horizons: List[int],
    patient_id: str,
    save_path: str,
    dpi: int = 300
):
    """
    Plot Bland-Altman plots for each horizon.
    Paper-ready format showing bias and limits of agreement.
    
    Args:
        preds: Predictions array (N, H)
        targs: Targets array (N, H)
        horizons: List of horizon times in minutes
        patient_id: Patient identifier string
        save_path: Path to save the figure
        dpi: Resolution for export (default 300 for paper quality)
    """
    n_horizons = len(horizons)
    n_cols = min(3, n_horizons)
    n_rows = int(np.ceil(n_horizons / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
    if n_horizons == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, h in enumerate(horizons):
        ax = axes[i]
        p = preds[:, i]
        t = targs[:, i]
        
        # Bland-Altman: difference vs mean
        mean = (p + t) / 2
        diff = p - t
        
        mean_diff = np.mean(diff)
        std_diff = np.std(diff)
        loa_upper = mean_diff + 1.96 * std_diff
        loa_lower = mean_diff - 1.96 * std_diff
        
        # Scatter plot
        ax.scatter(mean, diff, alpha=0.5, s=20, color='#2E86AB', edgecolors='none')
        
        # Horizontal lines
        ax.axhline(mean_diff, color='r', linestyle='-', linewidth=2, label=f'Bias={mean_diff:.1f}')
        ax.axhline(loa_upper, color='g', linestyle='--', linewidth=1.5, label=f'+1.96SD={loa_upper:.1f}')
        ax.axhline(loa_lower, color='g', linestyle='--', linewidth=1.5, label=f'-1.96SD={loa_lower:.1f}')
        
        ax.set_title(f'{h} min', fontsize=11, fontweight='bold')
        ax.set_xlabel('Mean of Prediction and Ground Truth (mg/dL)', fontsize=10)
        ax.set_ylabel('Difference (Prediction - Ground Truth) (mg/dL)', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper right', fontsize=8)
    
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle(f'Patient {patient_id} - Bland-Altman Analysis', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved Bland-Altman plot: {save_path}")
    plt.close()


def plot_patient_time_series_examples(
    preds: np.ndarray,
    targs: np.ndarray,
    horizons: List[int],
    patient_id: str,
    save_path: str,
    n_examples: int = 5,
    dpi: int = 300
):
    """
    Plot example time series predictions vs ground truth.
    Shows individual prediction trajectories.
    
    Args:
        preds: Predictions array (N, H)
        targs: Targets array (N, H)
        horizons: List of horizon times in minutes
        patient_id: Patient identifier string
        save_path: Path to save the figure
        n_examples: Number of example trajectories to plot
        dpi: Resolution for export (default 300 for paper quality)
    """
    n_examples = min(n_examples, preds.shape[0])
    idx = np.random.choice(preds.shape[0], n_examples, replace=False)
    
    fig, axes = plt.subplots(n_examples, 1, figsize=(10, 3*n_examples))
    if n_examples == 1:
        axes = [axes]
    
    for i, sample_idx in enumerate(idx):
        ax = axes[i]
        
        ax.plot(horizons, targs[sample_idx], 'o-', linewidth=2, 
                markersize=8, label='Ground Truth', color='#2E86AB')
        ax.plot(horizons, preds[sample_idx], 's--', linewidth=2, 
                markersize=8, label='Prediction', color='#A23B72')
        
        sample_mae = mae(preds[sample_idx], targs[sample_idx])
        ax.set_title(f'Sample {sample_idx} (MAE={sample_mae:.1f} mg/dL)', 
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Prediction Horizon (min)', fontsize=10)
        ax.set_ylabel('Glucose (mg/dL)', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=9)
        ax.set_xticks(horizons)
    
    fig.suptitle(f'Patient {patient_id} - Example Prediction Trajectories', 
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved time series examples: {save_path}")
    plt.close()


def generate_patient_paper_figures(
    preds: np.ndarray,
    targs: np.ndarray,
    horizons: List[int],
    patient_id: str,
    output_dir: str,
    dpi: int = 300
):
    """
    Generate all paper-ready figures for a single patient.
    
    Args:
        preds: Predictions array (N, H)
        targs: Targets array (N, H)
        horizons: List of horizon times in minutes
        patient_id: Patient identifier string
        output_dir: Directory to save figures
        dpi: Resolution for export (default 300 for paper quality)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. MAE by horizon
    plot_patient_mae_by_horizon(
        preds, targs, horizons, patient_id,
        os.path.join(output_dir, 'mae_by_horizon.png'),
        dpi=dpi
    )
    
    # 2. Scatter plots with regression
    plot_patient_scatter_with_fit(
        preds, targs, horizons, patient_id,
        os.path.join(output_dir, 'scatter_regression.png'),
        dpi=dpi
    )
    
    # 3. Bland-Altman plots
    plot_patient_bland_altman(
        preds, targs, horizons, patient_id,
        os.path.join(output_dir, 'bland_altman.png'),
        dpi=dpi
    )
    
    # 4. Example time series
    plot_patient_time_series_examples(
        preds, targs, horizons, patient_id,
        os.path.join(output_dir, 'time_series_examples.png'),
        n_examples=5,
        dpi=dpi
    )


# =============================================================================
# Step 4: Per-Patient Evaluation
# =============================================================================

def evaluate_patient_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    horizons: List[int] = [15, 30, 45, 60, 75, 90],
    sampling_interval: int = 15,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Evaluate personalized model on patient's test data.
    
    Args:
        model: Fine-tuned model
        test_loader: Patient-specific test loader
        device: Device to evaluate on
        horizons: Prediction horizons in minutes
        sampling_interval: Sampling interval in minutes
    
    Returns:
        Tuple of (preds_at_horizons, targets_at_horizons, metrics)
    """
    horizon_indices = [h // sampling_interval - 1 for h in horizons]
    
    model.eval()
    preds_all = []
    targs_all = []
    
    with torch.no_grad():
        for batch in test_loader:
            time_grid, input_seq, targets = batch
            time_grid = time_grid.to(device)
            input_seq = input_seq.to(device)
            targets = targets.to(device)
            
            outputs = model(time_grid, input_seq)
            if isinstance(outputs, dict):
                pred_mean = outputs["y_pred_mean"]
            else:
                pred_mean = outputs
            
            preds_all.append(pred_mean.cpu().numpy())
            targs_all.append(targets.cpu().numpy())
    
    preds = np.concatenate(preds_all, axis=0)  # (N, max_steps)
    targs = np.concatenate(targs_all, axis=0)
    
    # Extract at horizons
    preds_h = preds[:, horizon_indices]
    targs_h = targs[:, horizon_indices]
    
    # Compute metrics (convert to float for JSON serialization)
    metrics = {
        'overall_mae': float(mae(preds, targs)),
        'overall_rmse': float(rmse(preds, targs)),
    }
    
    for i, h in enumerate(horizons):
        p = preds_h[:, i]
        t = targs_h[:, i]
        metrics[f'mae_{h}min'] = float(mae(p, t))
        metrics[f'rmse_{h}min'] = float(rmse(p, t))
        metrics[f'mape_{h}min'] = float(mape(p, t))
    
    return preds_h, targs_h, metrics


# =============================================================================
# Step 4: Main Pipeline
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Patient-Specific Personalization Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Base model checkpoint (.pt file)")
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset directory")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for fine-tuning")
    parser.add_argument("--window", type=str, default="1h", choices=["30m", "1h", "2h", "4h"], help="Window size")
    parser.add_argument("--tuning_day", type=float, default=1.0, help="Days for tuning (default: 1.0)")
    parser.add_argument("--max_epochs", type=int, default=20, help="Max fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Fine-tuning learning rate")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument("--smoothing_weight", type=float, default=0.2, help="Temporal smoothing loss weight (default: 0.2)")
    parser.add_argument("--results_dir", type=str, default="results_personalized", help="Output directory")
    
    args = parser.parse_args()
    
    # Map window to parameters
    window_map = {
        "30m": {"window_length": 2, "prediction_horizons": [15, 30, 45, 60, 75, 90]},
        "1h": {"window_length": 4, "prediction_horizons": [15, 30, 45, 60, 75, 90]},
        "2h": {"window_length": 8, "prediction_horizons": [15, 30, 45, 60, 75, 90]},
        "4h": {"window_length": 16, "prediction_horizons": [15, 30, 45, 60, 75, 90]},
    }
    
    window_params = window_map[args.window]
    
    print("="*70)
    print("PATIENT-SPECIFIC PERSONALIZATION EVALUATION")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Data directory: {args.data_dir}")
    print(f"Window: {args.window}")
    print(f"Tuning days: {args.tuning_day}")
    print(f"Fixed split: 70% train / 30% val")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Temporal smoothing weight: {args.smoothing_weight}")
    print(f"Device: {args.device}")
    
    print("Early stopping DISABLED - training full max_epochs")
    
    print("="*70)
    
    # Load data
    print("\nLoading test dataset...")
    _, _, test_loader, _ = create_dataloaders(
        data_dir=args.data_dir,
        window_length=window_params["window_length"],
        prediction_horizons=window_params["prediction_horizons"],
        batch_size=args.batch_size,
    )
    
    # Extract the actual dataset from the DataLoader
    test_dataset = test_loader.dataset
    
    print(f"✓ Test set loaded ({len(test_dataset)} samples)")
    
    # Load base model
    print("\nLoading base model...")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    
    # Infer model configuration from checkpoint (same as evaluate.py)
    state_dict = checkpoint['model_state_dict']
    lstm_hidden = state_dict['encoder.lstm.weight_ih_l0'].shape[0] // 4
    encoder_hidden = lstm_hidden
    ode_latent = state_dict['ode_func.fc2.weight'].shape[0]
    
    model_config = {
        'input_dim': 5,
        'latent_dim': ode_latent,
        'augment_dim': 0,
        'encoder_hidden': encoder_hidden,
        'prediction_horizons': window_params["prediction_horizons"],
        'sampling_interval': 15,
        'max_prediction_steps': 6,
        'encoder_type': "lstm",
    }
    
    print(f"Model config: {model_config}")
    
    base_model = NeuralODEGlucoseControl(**model_config)
    base_model.load_state_dict(checkpoint['model_state_dict'])
    base_model = base_model.to(args.device)
    
    print(f"✓ Base model loaded (epoch {checkpoint.get('epoch', 'unknown')})")
    
    # Group test data by patient
    patient_groups = group_samples_by_subject(test_dataset)
    
    print(f"\nFound {len(patient_groups)} test patients: {list(patient_groups.keys())}")
    
    # Per-patient personalization
    all_metrics = []
    
    for patient_id, sample_indices in patient_groups.items():
        print(f"\n{'='*70}")
        print(f"Patient {patient_id}")
        print(f"{'='*70}")
        
        # Split patient data into Tuning and Test sets
        tuning_idx, test_idx = split_patient_data(
            sample_indices, 
            tuning_day=args.tuning_day,
            sampling_interval=15,
            window_length=window_params["window_length"]
        )
        
        # Convert to numpy for slicing
        tuning_idx = np.array(tuning_idx)
        n_tuning = len(tuning_idx)
        
        # -------------------------------------------------------
        # FIXED TEMPORAL 70/30 SPLIT
        # -------------------------------------------------------
        train_size = int(n_tuning * 0.7)
        
        train_idx = tuning_idx[:train_size].tolist()
        val_idx = tuning_idx[train_size:].tolist()
        
        print(f"Total samples: {len(sample_indices)}")
        print(f"Tuning total: {n_tuning} samples")
        print(f"  Train: {len(train_idx)} (70%) | Val: {len(val_idx)} (30%)")
        print(f"Test samples: {len(test_idx)}")
        
        # Create loaders
        train_loader = create_loader_from_indices(test_dataset, train_idx, args.batch_size, shuffle=True)
        val_loader = create_loader_from_indices(test_dataset, val_idx, args.batch_size, shuffle=False)
        test_loader = create_loader_from_indices(test_dataset, test_idx, args.batch_size, shuffle=False)
        
        # Clone base model
        patient_model = deepcopy(base_model)
        patient_model = patient_model.to(args.device)
        
        # Fine-tune
        print(f"\nFine-tuning patient {patient_id}...")
        patient_model, history = finetune_patient_model(
            patient_model,
            train_loader,
            val_loader,
            device=args.device,
            max_epochs=args.max_epochs,
            lr=args.lr,
            smoothing_weight=args.smoothing_weight,
        )
        
        # Evaluate
        print(f"\nEvaluating personalized model on test data...")
        preds, targs, metrics = evaluate_patient_model(
            patient_model,
            test_loader,
            args.device,
            horizons=window_params['prediction_horizons'],
        )
        
        # Save results
        patient_dir = os.path.join(args.results_dir, patient_id)
        os.makedirs(patient_dir, exist_ok=True)
        
        # Save personalized model
        torch.save({
            'model_state_dict': patient_model.state_dict(),
            'patient_id': patient_id,
            'metrics': metrics,
            'history': history,
            'base_checkpoint': args.checkpoint,
        }, os.path.join(patient_dir, 'model.pt'))
        
        # Save metrics
        with open(os.path.join(patient_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Generate paper-ready visualizations
        print(f"\nGenerating paper-ready figures for patient {patient_id}...")
        generate_patient_paper_figures(
            preds=preds,
            targs=targs,
            horizons=window_params['prediction_horizons'],
            patient_id=patient_id,
            output_dir=patient_dir,
            dpi=300
        )
        
        # Print metrics
        print(f"\nPatient {patient_id} Results:")
        print(f"  Overall MAE:  {metrics['overall_mae']:.2f} mg/dL")
        print(f"  Overall RMSE: {metrics['overall_rmse']:.2f} mg/dL")
        print(f"  Per-horizon metrics:")
        for h in window_params['prediction_horizons']:
            print(f"    {h:3d} min - MAE: {metrics[f'mae_{h}min']:.2f}, RMSE: {metrics[f'rmse_{h}min']:.2f}, MAPE: {metrics[f'mape_{h}min']:.2f}%")
        
        all_metrics.append({'patient_id': patient_id, **metrics})
    
    # Aggregate across patients
    print(f"\n{'='*70}")
    print("AGGREGATE PERSONALIZED RESULTS")
    print(f"{'='*70}")
    
    avg_metrics = {}
    std_metrics = {}
    for key in all_metrics[0].keys():
        if key != 'patient_id':
            values = [m[key] for m in all_metrics]
            avg_metrics[key] = float(np.mean(values))
            std_metrics[key] = float(np.std(values))
            print(f"{key}: {avg_metrics[key]:.2f} ± {std_metrics[key]:.2f}")
    
    # Save aggregate results
    with open(os.path.join(args.results_dir, 'aggregate_metrics.json'), 'w') as f:
        json.dump({
            'per_patient': all_metrics, 
            'aggregate_mean': avg_metrics,
            'aggregate_std': std_metrics,
        }, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"✓ Personalization completed!")
    print(f"Results saved to: {args.results_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()