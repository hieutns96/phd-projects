import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import List, Callable


# ---------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------
def mae(pred, true):
    return np.mean(np.abs(pred - true))

def rmse(pred, true):
    return np.sqrt(np.mean((pred - true) ** 2))

def mape(pred, true, eps=1e-8):
    mask = np.abs(true) > eps
    if mask.sum() == 0:
        return 0.0
    return np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100


# ---------------------------------------------------------
# MAIN EVALUATION FUNCTION (TEST SET)
# ---------------------------------------------------------
def evaluate_model(
    model,
    test_loader,
    device,
    denormalize: Callable,
    horizons=[30, 60, 90],
    sampling_interval=15,
    save_plots=True,
    results_dir="results",
):
    """
    Evaluate Neural ODE model on test windows.
    
    Model outputs: (B, max_steps) - Predictions for ALL time points
    We aggregate metrics at specified horizons (30, 60, 90 min)
    
    Also produce all visualization plots.
    """

    if save_plots:
        os.makedirs(results_dir, exist_ok=True)

    preds_all = []
    targs_all = []
    
    # Convert horizons to step indices
    horizon_indices = [h // sampling_interval - 1 for h in horizons]  # 0-indexed

    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            # Batch = (time_grid, seq, target)
            tg, seq, target = batch
            
            # Match train.py device movement
            tg = tg.to(device)
            seq = seq.to(device)
            target = target.to(device)

            outputs = model(tg, seq)
            if isinstance(outputs, dict):
                pred_mean = outputs.get("y_pred_mean")
            elif isinstance(outputs, (list, tuple)) and len(outputs) == 2:
                pred_mean, _ = outputs
            else:
                pred_mean = outputs

            preds_all.append(pred_mean.cpu().numpy())
            targs_all.append(target.cpu().numpy())

    preds = np.concatenate(preds_all, axis=0)  # (N, max_steps)
    targs = np.concatenate(targs_all, axis=0)  # (N, max_steps)

    # Data is not normalized anymore - use raw values directly
    # preds = denormalize(preds)  # Removed: no normalization applied
    # targs = denormalize(targs)  # Removed: no normalization applied
    
    # 1. Compute Global Dense MAE (Matches train.py validation loss)
    dense_mae = mae(preds, targs)
    dense_rmse = rmse(preds, targs)

    # 2. Extract predictions at specific horizons for detailed reporting
    preds_at_horizons = preds[:, horizon_indices]  # (N, H)
    targs_at_horizons = targs[:, horizon_indices]  # (N, H)

    # Print results
    print("\n" + "="*70)
    print(" TEST SET RESULTS ")
    print("="*70)
    print(f"OVERALL DENSE MAE:  {dense_mae:.2f} (Matches Trainer Val Loss)")
    print(f"OVERALL DENSE RMSE: {dense_rmse:.2f}")
    print("-" * 70)
    print(f"{'Horizon':<10} {'MAE':<10} {'RMSE':<10} {'MAPE (%)':<10}")
    print("-" * 60)

    for i, h in enumerate(horizons):
        P = preds_at_horizons[:, i]
        T = targs_at_horizons[:, i]

        print(f"{h:<10} {mae(P,T):<10.2f} {rmse(P,T):<10.2f} {mape(P,T):<10.2f}")

    print("="*70)

    # Visualization
    if save_plots:
        plot_predictions_by_horizon(preds_at_horizons, targs_at_horizons, horizons, f"{results_dir}/predictions.png")
        plot_scatter(preds_at_horizons, targs_at_horizons, horizons, f"{results_dir}/scatter.png")
        plot_full_time_range_cases(
            model, test_loader, device, denormalize,
            horizons=horizons,
            horizon_indices=horizon_indices,
            num_cases=8,
            save_path=f"{results_dir}/time_domain_cases.png",
        )

    return preds_at_horizons, targs_at_horizons


# ---------------------------------------------------------
# Horizon-wise line plot
# ---------------------------------------------------------
def plot_predictions_by_horizon(preds, targs, horizons, save_path=None):
    N = min(6, preds.shape[0])
    idx = np.random.choice(preds.shape[0], N, replace=False)

    plt.figure(figsize=(10, 3*N))

    for row, j in enumerate(idx):
        plt.subplot(N, 1, row+1)
        plt.plot(horizons, targs[j], 'o-', label="True")
        plt.plot(horizons, preds[j], 's--', label="Pred")

        plt.title(f"Sample {j}")
        plt.xlabel("Horizon (min)")
        plt.ylabel("Glucose (mg/dL)")
        plt.grid(alpha=0.3)
        plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print("Saved:", save_path)
    plt.close()


# ---------------------------------------------------------
# Scatter plot per horizon
# ---------------------------------------------------------
def plot_scatter(preds, targs, horizons, save_path=None):

    H = len(horizons)
    plt.figure(figsize=(5*H, 4))

    for i, h in enumerate(horizons):
        plt.subplot(1, H, i+1)

        p = preds[:, i]
        t = targs[:, i]

        plt.scatter(t, p, alpha=0.5)
        mn, mx = min(t.min(), p.min()), max(t.max(), p.max())
        plt.plot([mn, mx], [mn, mx], "r--")

        plt.title(f"{h} min\nMAE={mae(p,t):.1f}")
        plt.xlabel("True")
        plt.ylabel("Pred")
        plt.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print("Saved:", save_path)
    plt.close()


# ---------------------------------------------------------
# Full time-domain plot: history + future prediction
# ---------------------------------------------------------
def plot_full_time_range_cases(
    model,
    test_loader,
    device,
    denorm,
    horizons=[30,60,90],
    horizon_indices=[1, 3, 5],
    sampling_interval=15,
    num_cases=8,
    save_path=None,
):

    model.eval()

    all_tg = []
    all_seq = []
    all_tgt = []
    with torch.no_grad():
        for batch in test_loader:
            # Batch = (time_grid, seq, tgt)
            tg, seq, tgt = batch
            all_tg.append(tg)
            all_seq.append(seq)
            all_tgt.append(tgt)

    all_tg   = torch.cat(all_tg, dim=0)
    all_seq  = torch.cat(all_seq, dim=0)
    all_tgt  = torch.cat(all_tgt, dim=0)

    N = all_seq.shape[0]
    idx = np.random.choice(N, min(num_cases, N), replace=False)

    rows = int(np.ceil(num_cases / 2))
    plt.figure(figsize=(15, 4*rows))

    with torch.no_grad():
        for k, j in enumerate(idx):
            plt.subplot(rows, 2, k+1)

            tg = all_tg[j].to(device)
            seq = all_seq[j:j+1].to(device)
            tgt = all_tgt[j].to(device)

            outputs = model(tg, seq)
            if isinstance(outputs, dict):
                pred_mean = outputs.get("y_pred_mean")
            elif isinstance(outputs, (list, tuple)) and len(outputs) == 2:
                pred_mean, _ = outputs
            else:
                pred_mean = outputs
            pred_mean = pred_mean[0]  # (max_steps,)
            
            # Data is not normalized - use raw values directly
            true_f_dense = tgt.cpu().numpy()  # All dense targets (raw mg/dL)
            pred_f_dense = pred_mean.cpu().numpy()  # All dense predictions (raw mg/dL)
            
            # Extract at horizons for comparison
            true_f = true_f_dense[horizon_indices]
            pred_f = pred_f_dense[horizon_indices]

            # History glucose (from input sequence, raw values)
            history = seq[0,:,0].cpu().numpy()  # Raw glucose values from input

            hist_t = tg.cpu().numpy() - tg[-1].cpu().item()
            fut_t = np.array(horizons)
            
            # Plot dense predictions as line
            fut_t_dense = np.arange(1, len(pred_f_dense) + 1) * sampling_interval

            plt.plot(hist_t, history, 'o-', label="History")
            plt.plot(fut_t, true_f, 's-', label="True (horizons)", markersize=8)
            plt.plot(fut_t, pred_f, '^--', label="Pred (horizons)", markersize=8)
            plt.plot(fut_t_dense, pred_f_dense, 'x:', alpha=0.5, label="Pred (dense)", markersize=4)

            plt.axvline(0, color='gray', linestyle='--')
            plt.title(f"Case {j} | MAE={mae(pred_f, true_f):.1f}")
            plt.xlabel("Time (min)")
            plt.ylabel("Glucose (mg/dL)")
            plt.grid(alpha=0.3)
            plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print("Saved:", save_path)
    plt.close()


def plot_training_history(history, save_path=None):
    """
    Plot training & validation loss curves + learning rate schedule.
    
    Expected history format:
        history = {
            "train_loss": [...],
            "val_loss": [...],
            "learning_rate": [...]
        }
    """

    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])

    epochs = range(1, len(train_loss) + 1)

    # --- Plot ---
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Loss curves (hiện tại là SmoothL1 trên full window)
    ax1.plot(epochs, train_loss, label="Train Loss (SmoothL1)", linewidth=2)
    ax1.plot(epochs, val_loss, label="Val Loss (SmoothL1)", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training History (SmoothL1 over full window)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right")

    # Learning rate curve (optional - skip if not available)
    lr = history.get("learning_rate", [])
    if len(lr) == len(train_loss) and len(lr) > 0:
        ax2 = ax1.twinx()
        ax2.plot(epochs, lr, color="green", linestyle="--", alpha=0.7)
        ax2.set_ylabel("Learning Rate")
        ax2.set_yscale("log")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history: {save_path}")

    plt.close()


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    import argparse
    from data import create_dataloaders, ShanghaiT1DMDataset
    
    parser = argparse.ArgumentParser(description="Evaluate Neural ODE Glucose Prediction Model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt file)")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to ShanghaiT1DM dataset directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--window", type=str, default="1h", choices=["30m", "1h", "2h", "4h"], help="Window size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--results_dir", type=str, default="results_evaluation", help="Directory to save results")
    
    args = parser.parse_args()
    
    # Map window to parameters (Matches main.py exactly)
    window_map = {
        "30m": {"window_length": 2, "prediction_horizons": [30, 60, 90]},
        "1h": {"window_length": 4, "prediction_horizons": [30, 60, 90]},
        "2h": {"window_length": 8, "prediction_horizons": [30, 60, 90]},
        "4h": {"window_length": 16, "prediction_horizons": [30, 60, 90]},
    }
    
    window_params = window_map[args.window]
    
    print("="*70)
    print("NEURAL ODE GLUCOSE PREDICTION - EVALUATION")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Data directory: {args.data_dir}")
    print(f"Window: {args.window}")
    print(f"Device: {args.device}")
    print("="*70)
    
    # Load model
    print("\nLoading model...")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    
    # Infer model configuration from checkpoint
    state_dict = checkpoint['model_state_dict']
    lstm_hidden = state_dict['encoder.lstm.weight_ih_l0'].shape[0] // 4  # 256/4 = 64
    encoder_hidden = lstm_hidden  # 64 (LSTM hidden size)
    ode_latent = state_dict['ode_func.fc2.weight'].shape[0]  # 32
    
    model_config = {
        'input_dim': 5,
        'latent_dim': ode_latent,       # 32 (ODE latent dimension)
        'augment_dim': 0,
        'encoder_hidden': encoder_hidden, # 64 (LSTM hidden size)
        'prediction_horizons': [30, 60, 90],
        'sampling_interval': 15,
        'max_prediction_steps': 6,
        'encoder_type': "lstm",
    }
    
    print(f"Inferred model config: {model_config}")
    
    # Import model (assuming it's in the same directory)
    import sys
    sys.path.append('.')
    from model import NeuralODEGlucoseControl
    
    model = NeuralODEGlucoseControl(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()
    
    print(f"✓ Model loaded (epoch {checkpoint.get('epoch', 'unknown')})")
    
    # Load data
    print("\nLoading data...")
    _, _, test_loader, _ = create_dataloaders(
        data_dir=args.data_dir,
        window_length=window_params["window_length"],
        prediction_horizons=window_params["prediction_horizons"],
        batch_size=args.batch_size,
        # shuffle and normalize parameters removed - handled internally
    )
    
    print(f"✓ Test set loaded ({len(test_loader.dataset)} samples)")
    
    # Evaluate (no denormalization needed since data is raw)
    print("\nRunning evaluation...")
    preds, targs = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=args.device,
        denormalize=lambda x: x,  # Identity function - data is already in raw mg/dL
        horizons=window_params["prediction_horizons"],
        sampling_interval=15,
        save_plots=True,
        results_dir=args.results_dir,
    )
    
    print(f"\n✓ Evaluation completed!")
    print(f"Results saved to: {args.results_dir}")
