"""
Baseline PINN Evaluation Script

Two evaluation modes:
1. Single-shot: Train on support_hours → predict next 30 minutes
2. Rolling forecast: Train on support_hours → rolling forecast (history=2h, horizon=30min)

Test subject: 1007 (for now)
"""

import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from data_loader import load_split_with_windows, normalize_data, denormalize_glucose, load_fasting_plasma_glucose_map
from pinn_model import BergmanPINN
from train_pinn import PINNTrainer


def calculate_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Calculate MAE, MAPE, RMSE."""
    if pred.size == 0 or truth.size == 0:
        return {'mae': float('nan'), 'mape': float('nan'), 'rmse': float('nan')}
    
    errors = pred - truth
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    eps = 1e-6
    mape = float(np.mean(np.abs(errors / (truth + eps))) * 100.0)
    
    return {'mae': mae, 'mape': mape, 'rmse': rmse}


def mode1_single_forecast(
    trainer: PINNTrainer,
    full_t: np.ndarray,
    full_G: np.ndarray,
    full_CHO: np.ndarray,
    full_I: np.ndarray,
    support_samples: int,
    horizon_samples: int,
    history_window_hours: float,
    sampling_interval: int,
    use_normalization: bool,
    norm_params: dict
) -> dict:
    """
    Mode 1: Single-shot forecast
    Predict the next 30 minutes right after support period.
    """
    print(f"\n{'='*80}")
    print("MODE 1: Single-Shot Forecast (next 30 minutes)")
    print(f"{'='*80}")
    
    # History: last history_window_hours of support
    history_samples = int(history_window_hours * 60 / sampling_interval)
    hist_start = max(0, support_samples - history_samples)
    
    history_t = full_t[hist_start:support_samples]
    history_G = full_G[hist_start:support_samples]
    history_CHO = full_CHO[hist_start:support_samples]
    history_I = full_I[hist_start:support_samples] if full_I is not None else None
    
    # Query: next 30 minutes
    query_start = support_samples
    query_end = min(support_samples + horizon_samples, len(full_t))
    
    if query_end <= query_start:
        print("[WARN] No query data available")
        return {'predictions': np.array([]), 'ground_truth': np.array([]), **calculate_metrics(np.array([]), np.array([]))}
    
    query_t = full_t[query_start:query_end]
    query_G = full_G[query_start:query_end]
    query_CHO = full_CHO[query_start:query_end]
    query_I = full_I[query_start:query_end] if full_I is not None else None
    
    # Predict
    G_pred, _, _, _ = trainer.predict(
        query_t,
        CHO_data=query_CHO,
        I_data=query_I,
        history_t=history_t,
        history_G=history_G,
        history_CHO=history_CHO,
        history_I=history_I,
        history_window_hours=history_window_hours
    )
    
    # Denormalize if needed
    if use_normalization and norm_params is not None:
        G_pred_denorm = denormalize_glucose(G_pred, norm_params)
        G_truth_denorm = denormalize_glucose(query_G, norm_params)
    else:
        G_pred_denorm = G_pred
        G_truth_denorm = query_G
    
    metrics = calculate_metrics(G_pred_denorm, G_truth_denorm)
    
    print(f"Predictions: {len(G_pred_denorm)}")
    print(f"MAE:  {metrics['mae']:.2f} mg/dL")
    print(f"MAPE: {metrics['mape']:.2f}%")
    print(f"RMSE: {metrics['rmse']:.2f} mg/dL")
    
    return {
        'predictions': G_pred_denorm,
        'ground_truth': G_truth_denorm,
        **metrics
    }


def mode2_rolling_forecast(
    trainer: PINNTrainer,
    full_t: np.ndarray,
    full_G: np.ndarray,
    full_CHO: np.ndarray,
    full_I: np.ndarray,
    support_samples: int,
    horizon_samples: int,
    history_window_hours: float,
    sampling_interval: int,
    use_normalization: bool,
    norm_params: dict
) -> dict:
    """
    Mode 2: Rolling forecast
    Use trained model to predict throughout entire timeline with sliding window.
    """
    print(f"\n{'='*80}")
    print("MODE 2: Rolling Forecast (history=2h, horizon=30min)")
    print(f"{'='*80}")
    
    history_samples = int(history_window_hours * 60 / sampling_interval)
    start_idx = support_samples
    end_idx = len(full_t)
    
    all_preds = []
    all_truth = []
    
    # Rolling forecast loop
    for idx in range(start_idx, end_idx):
        if idx - history_samples < 0:
            continue
        
        # Extract history
        hist_start = idx - history_samples
        history_t = full_t[hist_start:idx]
        history_G = full_G[hist_start:idx]
        history_CHO = full_CHO[hist_start:idx]
        history_I = full_I[hist_start:idx] if full_I is not None else None
        
        # Future horizon
        fut_start = idx
        fut_end = min(idx + horizon_samples, end_idx)
        
        if fut_end <= fut_start:
            break
        
        query_t = full_t[fut_start:fut_end]
        query_G = full_G[fut_start:fut_end]
        query_CHO = full_CHO[fut_start:fut_end]
        query_I = full_I[fut_start:fut_end] if full_I is not None else None
        
        # Predict
        G_pred, _, _, _ = trainer.predict(
            query_t,
            CHO_data=query_CHO,
            I_data=query_I,
            history_t=history_t,
            history_G=history_G,
            history_CHO=history_CHO,
            history_I=history_I,
            history_window_hours=history_window_hours
        )
        
        all_preds.append(G_pred)
        all_truth.append(query_G)
    
    # Aggregate predictions
    if len(all_preds) == 0:
        print("[WARN] No predictions generated")
        return {'predictions': np.array([]), 'ground_truth': np.array([]), **calculate_metrics(np.array([]), np.array([]))}
    
    G_pred_all = np.concatenate(all_preds, axis=0)
    G_truth_all = np.concatenate(all_truth, axis=0)
    
    # Denormalize if needed
    if use_normalization and norm_params is not None:
        G_pred_denorm = denormalize_glucose(G_pred_all, norm_params)
        G_truth_denorm = denormalize_glucose(G_truth_all, norm_params)
    else:
        G_pred_denorm = G_pred_all
        G_truth_denorm = G_truth_all
    
    metrics = calculate_metrics(G_pred_denorm, G_truth_denorm)
    
    print(f"Predictions: {len(G_pred_denorm)}")
    print(f"MAE:  {metrics['mae']:.2f} mg/dL")
    print(f"MAPE: {metrics['mape']:.2f}%")
    print(f"RMSE: {metrics['rmse']:.2f} mg/dL")
    
    return {
        'predictions': G_pred_denorm,
        'ground_truth': G_truth_denorm,
        'time_points': full_t[start_idx:start_idx+len(G_pred_denorm)],
        **metrics
    }



def mode5_pure_pinn(
    support_t: np.ndarray,
    support_G: np.ndarray,
    support_CHO: np.ndarray,
    support_I: np.ndarray,
    device: str,
    Gb_val: float,
    args,
    use_normalization: bool,
    norm_params: dict
) -> dict:
    """
    Mode 5: Pure PINN (NN approximates solution, not dynamics)
    
    Architecture:
        NN(t) → x(t) = [G, X, Ra1, Ra]
        Loss = ||G_NN - G_data||² + λ||dx/dt - f_Bergman||²
        Forecast = ODE solver only (no NN)
    """
    from pinn_model import PureBergmanPINN
    from train_pinn import PurePINNTrainer
    
    print(f"\n{'='*80}")
    print("MODE 5: Pure PINN (NN = Solution, Forecast = ODE)")
    print(f"{'='*80}")
    
    # 1. Initialize Model
    # Try to load params if model path provided
    init_params = {'Gb': Gb_val}
    loaded_state_dict = None
    
    if args.load_model_path and os.path.exists(args.load_model_path):
        print(f"[INFO] Loading model from: {args.load_model_path}")
        checkpoint = torch.load(args.load_model_path, map_location=device, weights_only=False)
        
        # Handle nested results
        if 'results' in checkpoint and isinstance(checkpoint['results'], dict):
            content = checkpoint['results']
        else:
            content = checkpoint
            
        if 'model_state_dict' in content:
            loaded_state_dict = content['model_state_dict']
            print("[OK] Found model state_dict.")
            
        if 'bergman_params' in content:
            loaded_bergman_params = content['bergman_params']
            init_params.update(loaded_bergman_params)
            print("[OK] Found learned Bergman params.")

    # Create model
    model = PureBergmanPINN(
        hidden_layers=[64, 64, 64],
        activation='tanh',
        init_params=init_params
    ).to(device)
    
    if loaded_state_dict is not None:
        model.load_state_dict(loaded_state_dict)
        print("[OK] Model weights loaded successfully.")
    
    # Create trainer
    trainer = PurePINNTrainer(
        model=model,
        t_data=support_t,
        G_data=support_G,
        CHO_data=support_CHO,
        I_data=support_I if support_I is not None else np.zeros_like(support_CHO),
        device=device,
        lambda_phys=args.lambda_phys,  # Physics loss weight
        n_collocation=100,
        preserve_t_max=(loaded_state_dict is not None)
    )
    
    # Train or Eval
    if loaded_state_dict is None:
        # --- TRAINING MODE ---
        print("\n[INFO] Starting Training...")
        trainer.train_adam(
            epochs=args.train_epochs,
            lr=args.train_lr,
            print_every=max(1, args.train_epochs // 5)
        )
    else:
        # --- EVALUATION MODE ---
        print("\n[INFO] Skipping Training (Model Loaded). Evaluating...")
        model.eval()
    
    # 3. Predict & Plot (Common for both)
    # A. Neural Network Prediction (Function fitting)
    G_pred, x_pred = trainer.predict_nn()
    
    # B. ODE Simulation (Physics validation)
    # Extract learned params
    learned_params = {
        'SG': model.SG.item(),
        'p2': model.p2.item(),
        'tau_m': model.tau_m.item(),
        'alpha': model.alpha.item(),
        'tau_I': model.tau_I.item(),
        'Gb': model.Gb.item()
    }
    
    # Run ODE forecast
    dt = args.sampling_interval # minutes
    G0 = support_G[0]
    
    # Ensure inputs are numpy
    G0_val = G0.item() if isinstance(G0, torch.Tensor) else G0
    x0 = np.array([G0_val, 0.0, 0.0, 0.0])
    
    # Create forecast inputs (numpy)
    CHO_seq = support_CHO if isinstance(support_CHO, np.ndarray) else support_CHO.detach().cpu().numpy()
    I_seq = support_I if support_I is not None else np.zeros_like(CHO_seq)
    if isinstance(I_seq, torch.Tensor):
        I_seq = I_seq.detach().cpu().numpy()
        
    _, x_traj_ode = trainer.forecast_ode(x0=x0, CHO_seq=CHO_seq[:-1], I_seq=I_seq[:-1], dt=dt)
    G_sim_ode = x_traj_ode[:, 0]
    
    # Match length
    if len(G_sim_ode) > len(support_G):
         G_sim_ode = G_sim_ode[:len(support_G)]
    
    # Denormalize if needed
    if use_normalization and norm_params is not None:
        from data_loader import denormalize_glucose
        G_pred_denorm = denormalize_glucose(G_pred, norm_params)
        G_sim_denorm = denormalize_glucose(G_sim_ode, norm_params)
        G_truth_denorm = denormalize_glucose(support_G, norm_params)
    else:
        G_pred_denorm = G_pred
        G_sim_denorm = G_sim_ode
        G_truth_denorm = support_G
    
    # Calculate metrics
    metrics_nn = calculate_metrics(G_pred_denorm, G_truth_denorm)
    metrics_ode = calculate_metrics(G_sim_denorm, G_truth_denorm)
    
    print(f"\n[NN Fitting Results] (Curve Reconstruction)")
    print(f"MAE:  {metrics_nn['mae']:.2f} mg/dL")
    print(f"RMSE: {metrics_nn['rmse']:.2f} mg/dL")
    
    print(f"\n[ODE Simulation Results] (Physics Check)")
    print(f"MAE:  {metrics_ode['mae']:.2f} mg/dL")
    
    # Plotting
    plt.figure(figsize=(14, 7))
    t_axis = support_t if isinstance(support_t, np.ndarray) else support_t.detach().cpu().numpy()
    
    plt.plot(t_axis, G_truth_denorm, 'k.-', label='Ground Truth', alpha=0.4)
    plt.plot(t_axis, G_pred_denorm, 'b-', label=f'NN Fitting (MAE={metrics_nn["mae"]:.1f})', linewidth=2, alpha=0.9)
    plt.plot(t_axis, G_sim_denorm, 'r--', label=f'ODE Sim (MAE={metrics_ode["mae"]:.1f})', linewidth=2, alpha=0.7)
    
    plt.title(f"Mode 5: Pure PINN (Subject {args.subject_id})\nNN Fit vs ODE Sim")
    plt.xlabel("Time (min)")
    plt.ylabel("Glucose (mg/dL)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_plot_path = os.path.join(args.save_dir, f'plot_subject{args.subject_id}_mode5.png')
    plt.savefig(save_plot_path)
    print(f"[OK] Saved plot to: {save_plot_path}")
    plt.close()
    
    return {
        'predictions': G_pred_denorm,     # NN Fitting
        'ode_simulation': G_sim_denorm,   # ODE Sim
        'ground_truth': G_truth_denorm,
        'state_trajectory': x_pred,
        'model_state_dict': trainer.model.state_dict(),  # Save for reuse
        'bergman_params': learned_params,
        **metrics_nn
    }


def mode6_ode_validation(
    full_t: np.ndarray,
    full_G: np.ndarray,
    full_CHO: np.ndarray,
    full_I: np.ndarray,
    simulate_hours: float,
    sampling_interval: int,
    device: str,
    args,
    use_normalization: bool,
    norm_params: dict,
    save_dir: str,
    subject_id: str
) -> dict:
    """
    Mode 6: Validate learned parameters from mode 5
    Load parameters from trained mode 5 model and run pure ODE simulation.
    """
    print(f"\n{'='*80}")
    print("MODE 6: ODE Validation (Pure Physics Simulation)")
    print(f"{'='*80}")
    
    # Validate model path
    if not args.load_model_path or not os.path.exists(args.load_model_path):
        raise ValueError(f"Mode 6 requires --load_model_path. Path not found: {args.load_model_path}")
    
    print(f"[INFO] Loading model from: {args.load_model_path}")
    checkpoint = torch.load(args.load_model_path, map_location=device, weights_only=False)
    
    # Extract parameters
    if 'results' in checkpoint and isinstance(checkpoint['results'], dict):
        content = checkpoint['results']
    else:
        content = checkpoint
    
    if 'bergman_params' not in content:
        raise ValueError("Model checkpoint does not contain 'bergman_params'. Make sure it's from mode 5.")
    
    learned_params = content['bergman_params']
    print(f"\n[OK] Loaded Bergman parameters:")
    for key, val in learned_params.items():
        print(f"  {key:8s} = {val:.6f}")
    
    # Load model state dict for NN prediction
    if 'model_state_dict' not in content:
        raise ValueError("Model checkpoint does not contain 'model_state_dict'. Make sure it's from mode 5.")
    
    model_state_dict = content['model_state_dict']
    print(f"[OK] Loaded model state_dict.")
    
    # Determine simulation range
    if simulate_hours <= 0:
        print(f"\n[INFO] simulate_hours=0 => Simulating ENTIRE DATASET")
        sim_samples = len(full_t)
    else:
        sim_samples = int(simulate_hours * 60 / sampling_interval)
        if sim_samples > len(full_t):
            sim_samples = len(full_t)
        print(f"\n[INFO] Simulating {simulate_hours}h ({sim_samples} samples)")
    
    sim_t = full_t[:sim_samples]
    sim_G = full_G[:sim_samples]
    sim_CHO = full_CHO[:sim_samples]
    sim_I = full_I[:sim_samples] if full_I is not None else np.zeros_like(sim_CHO)
    
    # Initial condition
    G0_val = sim_G[0].item() if isinstance(sim_G[0], torch.Tensor) else sim_G[0]
    x0 = np.array([G0_val, 0.0, 0.0, 0.0])
    
    print(f"\n[INFO] Initial state: G={G0_val:.2f}, X=0, Ra1=0, Ra=0")
    
    # Prepare inputs for ODE
    CHO_seq = sim_CHO if isinstance(sim_CHO, np.ndarray) else sim_CHO.detach().cpu().numpy()
    I_seq = sim_I if isinstance(sim_I, np.ndarray) else sim_I.detach().cpu().numpy()
    
    
    # ============================================================================
    # STEP 1: NN Prediction (Load model and predict)
    # ============================================================================
    print(f"\n[INFO] Running NN prediction...")
    from pinn_model import PureBergmanPINN
    
    # Initialize model with learned parameters
    model = PureBergmanPINN(
        hidden_layers=[64, 64, 64],
        activation='tanh',
        init_params=learned_params
    ).to(device)
    
    # Load trained weights
    model.load_state_dict(model_state_dict)
    model.eval()
    
    # NN prediction
    with torch.no_grad():
        sim_t_tensor = torch.FloatTensor(sim_t).reshape(-1, 1).to(device)
        x_nn = model(sim_t_tensor).cpu().numpy()  # [N, 4]: [G, X, Ra1, Ra]
        G_nn = x_nn[:, 0]
    
    # ============================================================================
    # STEP 2: ODE Simulation (Pure physics)
    # ============================================================================
    # Run ODE simulation
    dt = sampling_interval
    
    if args.ode_solver == 'rk45':
        print(f"\n[INFO] Running ODE simulation with RK45 solver...")
        from scipy.integrate import solve_ivp
        
        # Define ODE system
        def bergman_ode_system(t, x, params, CHO_func, I_func):
            G, X, Ra1, Ra = x
            
            SG = params['SG']
            p2 = params['p2']
            tau_m = params['tau_m']
            Gb = params['Gb']
            Ag = params.get('Ag', 0.8)
            BW = params.get('BW', 70.0)
            SI = params.get('SI', 0.0001)
            Ib = params.get('Ib', 0.0)
            
            # Get current CHO and insulin
            CHO_t = CHO_func(t)
            u_t = I_func(t)
            
            dG_dt = -SG * (G - Gb) - X * G + Ra
            dX_dt = -p2 * X + p2 * SI * (u_t - Ib)
            dRa1_dt = (Ag * CHO_t * 1000.0) / (tau_m * BW) - Ra1 / tau_m
            dRa_dt = (Ra1 - Ra) / tau_m
            
            return [dG_dt, dX_dt, dRa1_dt, dRa_dt]
        
        # Create interpolation functions for CHO and I
        from scipy.interpolate import interp1d
        t_points = np.arange(len(CHO_seq)) * dt
        CHO_func = interp1d(t_points, CHO_seq[:-1], kind='zero', fill_value='extrapolate', bounds_error=False)
        I_func = interp1d(t_points, I_seq[:-1], kind='zero', fill_value='extrapolate', bounds_error=False)
        
        # Initial condition from NN prediction at t=0
        x0_ode = x_nn[0]  # Use NN state at t=0 as IC
        
        # Solve
        t_span = (0, (len(CHO_seq) - 1) * dt)
        t_eval = np.arange(0, t_span[1] + dt, dt)
        
        sol = solve_ivp(
            bergman_ode_system,
            t_span,
            x0_ode,
            args=(learned_params, CHO_func, I_func),
            t_eval=t_eval,
            method='RK45',
            max_step=dt
        )
        
        x_traj_ode = sol.y.T
        G_sim_ode = x_traj_ode[:, 0]
    else:
        # Euler method (default)
        print(f"\n[INFO] Running ODE simulation with Euler method...")
        from pinn_model import ode_forecast
        
        # Initial condition from NN prediction at t=0
        x0_ode = x_nn[0]  # Use NN state at t=0 as IC
        
        x_traj_ode = ode_forecast(x0=x0_ode, CHO_seq=CHO_seq[:-1], u_seq=I_seq[:-1], dt=dt, params=learned_params)
        G_sim_ode = x_traj_ode[:, 0]
    
    # Match length
    if len(G_sim_ode) > len(sim_G):
        G_sim_ode = G_sim_ode[:len(sim_G)]
    if len(G_nn) > len(sim_G):
        G_nn = G_nn[:len(sim_G)]
    
    # ============================================================================
    # STEP 3: Denormalize & Calculate Metrics
    # ============================================================================
    # Denormalize if needed
    if use_normalization and norm_params is not None:
        from data_loader import denormalize_glucose
        G_nn_denorm = denormalize_glucose(G_nn, norm_params)
        G_sim_denorm = denormalize_glucose(G_sim_ode, norm_params)
        G_truth_denorm = denormalize_glucose(sim_G, norm_params)
    else:
        G_nn_denorm = G_nn
        G_sim_denorm = G_sim_ode
        G_truth_denorm = sim_G
    
    # Calculate metrics for both NN and ODE
    metrics_nn = calculate_metrics(G_nn_denorm, G_truth_denorm)
    metrics_ode = calculate_metrics(G_sim_denorm, G_truth_denorm)
    
    print(f"\n{'='*60}")
    print(f"COMPARISON RESULTS")
    print(f"{'='*60}")
    print(f"\n[NN Fit] (Function Approximation)")
    print(f"  MAE:  {metrics_nn['mae']:.2f} mg/dL")
    print(f"  RMSE: {metrics_nn['rmse']:.2f} mg/dL")
    print(f"  MAPE: {metrics_nn['mape']:.2f}%")
    
    print(f"\n[ODE Simulation] (Pure Physics)")
    print(f"  MAE:  {metrics_ode['mae']:.2f} mg/dL")
    print(f"  RMSE: {metrics_ode['rmse']:.2f} mg/dL")
    print(f"  MAPE: {metrics_ode['mape']:.2f}%")
    
    print(f"\n[Gap] NN - ODE")
    print(f"  ΔMAE:  {metrics_nn['mae'] - metrics_ode['mae']:.2f} mg/dL")
    print(f"  ΔRMSE: {metrics_nn['rmse'] - metrics_ode['rmse']:.2f} mg/dL")
    
    # ============================================================================
    # STEP 4: Plot 3 curves (NN vs ODE vs Truth)
    # ============================================================================
    plt.figure(figsize=(14, 7))
    t_axis = sim_t if isinstance(sim_t, np.ndarray) else sim_t.detach().cpu().numpy()
    
    plt.plot(t_axis, G_truth_denorm, 'k.-', label='Ground Truth', alpha=0.6, linewidth=2, markersize=3)
    plt.plot(t_axis, G_nn_denorm, 'b-', label=f'NN Fit (MAE={metrics_nn["mae"]:.1f})', linewidth=2, alpha=0.8)
    plt.plot(t_axis, G_sim_denorm, 'r--', label=f'ODE Simulation (MAE={metrics_ode["mae"]:.1f})', linewidth=2, alpha=0.8)
    
    plt.title(f"Mode 6: NN vs ODE Validation (Subject {subject_id})\nLearned Parameters from Mode 5", fontsize=14, fontweight='bold')
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Glucose (mg/dL)", fontsize=12)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    
    save_plot_path = os.path.join(save_dir, f'plot_subject{subject_id}_mode6.png')
    plt.tight_layout()
    plt.savefig(save_plot_path, dpi=150)
    print(f"\n[OK] Saved plot to: {save_plot_path}")
    plt.close()
    
    return {
        'predictions': G_sim_denorm,        # ODE simulation (primary output)
        'nn_predictions': G_nn_denorm,      # NN fit
        'ground_truth': G_truth_denorm,
        'state_trajectory_ode': x_traj_ode,
        'state_trajectory_nn': x_nn,
        'learned_params': learned_params,
        'metrics_ode': metrics_ode,         # ODE metrics
        'metrics_nn': metrics_nn,           # NN metrics
        **metrics_ode                       # Backward compatibility
    }


def main():
    parser = argparse.ArgumentParser(description='Baseline PINN Evaluation')
    
    # Data
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--summary_file', type=str, default="../ShanghaiDataset/Shanghai_T1DM_Summary.xlsx")
    parser.add_argument('--subject_id', type=str, default='1007', help='Test subject ID')
    
    # Training
    parser.add_argument('--support_hours', type=float, default=24.0, help='Hours for training')
    parser.add_argument('--train_epochs', type=int, default=5000, help='Training epochs')
    parser.add_argument('--train_lr', type=float, default=1e-3, help='Training learning rate')
    
    # Evaluation
    parser.add_argument('--mode', type=int, choices=[1, 2, 4, 5, 6], default=1, help='1=single-shot, 2=rolling forecast, 4=use preset params, 5=state-space dynamics, 6=validate learned params')
    parser.add_argument('--load_model_path', type=str, default=None, help='Path to saved model (required for mode 6)')
    parser.add_argument('--history_window_hours', type=float, default=4.0, help='History window (hours)')
    parser.add_argument('--forecast_horizon_minutes', type=float, default=60.0, help='Forecast horizon (minutes)')
    parser.add_argument('--sampling_interval', type=int, default=15, help='Sampling interval (minutes)')
    
    # Model
    parser.add_argument('--lambda_phys', type=float, default=1, help='Physics loss weight')
    parser.add_argument('--event_beta', type=float, default=10.0, help='Event weighting')
    parser.add_argument('--event_eps', type=float, default=0.1, help='Event threshold')
    
    # Mode 6 specific
    parser.add_argument('--simulate_hours', type=float, default=0, help='Hours to simulate in mode 6 (0=entire dataset)')
    parser.add_argument('--ode_solver', type=str, choices=['euler', 'rk45'], default='euler', help='ODE solver for mode 6')
    
    # System
    parser.add_argument('--use_normalization', action='store_true', help='Enable normalization')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--save_dir', type=str, default='results_pinn_baseline')
    
    args = parser.parse_args()
    
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
            torch.cuda.set_device(0)
        else:
            device = 'cpu'
    else:
        device = args.device
    os.makedirs(args.save_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("BASELINE PINN EVALUATION")
    print(f"{'='*80}")
    print(f"Device: {device}")
    print(f"Subject: {args.subject_id}")
    print(f"Support hours: {args.support_hours}h")
    mode_names = {1: 'Single-shot', 2: 'Rolling forecast', 4: 'Preset params', 5: 'Pure PINN', 6: 'Validate Params'}
    print(f"Mode: {args.mode} ({mode_names.get(args.mode, 'Unknown')})")
    
    # Load test data
    test_data = load_split_with_windows(
        args.data_dir,
        split='test',
        sampling_interval=args.sampling_interval
    )
    
    # Find subject
    subject_data = None
    for patient in test_data:
        if str(patient['subject_id']) == str(args.subject_id):
            subject_data = patient
            break
    
    if subject_data is None:
        raise ValueError(f"Subject {args.subject_id} not found in test split")
    
    full_data = subject_data['full_data']
    file_id = subject_data['file_id']
    
    # Load Gb
    fpg_map = load_fasting_plasma_glucose_map(args.summary_file)
    Gb_raw = float(fpg_map.get(str(file_id), 100.0))
    
    # Normalize if enabled
    if args.use_normalization:
        full_tdata, full_Gdata, full_CHO, full_I, norm_params = normalize_data(
            full_data['tdata'],
            full_data['Gdata'],
            full_data['CHO_data'],
            full_data['I_data']
        )
        Gb_val = (Gb_raw - norm_params['G_min']) / (norm_params['G_max'] - norm_params['G_min'] + 1e-8)
        Gb_val = float(np.clip(Gb_val, 0.0, 1.0))
        print(f"[INFO] Normalization enabled, Gb: {Gb_raw:.1f} -> {Gb_val:.3f}")
    else:
        full_tdata = full_data['tdata']
        full_Gdata = full_data['Gdata']
        full_CHO = full_data['CHO_data']
        full_I = full_data['I_data']
        norm_params = None
        Gb_val = Gb_raw
    
    # Extract support data
    if args.support_hours <= 0:
        print("[INFO] support_hours=0 => Using FULL DATASET for training")
        support_samples = len(full_tdata)
    else:
        support_samples = int(args.support_hours * 60 / args.sampling_interval)
        if support_samples > len(full_tdata):
            support_samples = len(full_tdata)
            
    support_t = full_tdata[:support_samples]
    support_G = full_Gdata[:support_samples]
    support_CHO = full_CHO[:support_samples]
    support_I = full_I[:support_samples] if full_I is not None else None
    
    print(f"\nSupport data: {len(support_t)} samples ({args.support_hours}h)")
    
    # Train PINN from scratch (skip for mode 4, 5, and 6)
    if args.mode == 4:
        print(f"\n{'='*80}")
        print("MODE 4: USING PRESET PARAMETERS (NO TRAINING)")
        print(f"{'='*80}")
        
        model = BergmanPINN(hidden_layers=[32, 64, 64, 32], activation='tanh').to(device)
        
        # Set Gb
        try:
            gb_tensor = torch.tensor(Gb_val, dtype=model.Gb.dtype, device=model.Gb.device)
            model.Gb.copy_(gb_tensor)
        except Exception:
            pass
        
        # Hardcoded parameters from training run
        # From: SG=0.010190, p2=0.006481, tau_m=65.52, alpha=0.000520, tau_I=30.16
        preset_params = {
            'SG': 0.010190,
            'p2': 0.006481,
            'tau_m': 65.52,
            'alpha': 0.000520,
            'tau_I': 30.16
        }
        
        print(f"Setting preset parameters:")
        for key, val in preset_params.items():
            print(f"  {key} = {val}")
        
        # Set parameters (stored as log values in model)
        with torch.no_grad():
            model.log_SG.copy_(torch.tensor(np.log(preset_params['SG']), device=device))
            model.log_p2.copy_(torch.tensor(np.log(preset_params['p2']), device=device))
            model.log_tau_m.copy_(torch.tensor(np.log(preset_params['tau_m']), device=device))
            model.log_alpha.copy_(torch.tensor(np.log(preset_params['alpha']), device=device))
            model.log_tau_I.copy_(torch.tensor(np.log(preset_params['tau_I']), device=device))
        
        trainer = PINNTrainer(
            model=model,
            tdata=support_t,
            Gdata=support_G,
            CHO_data=support_CHO,
            I_data=support_I,
            device=device,
            lambda_phys=args.lambda_phys,
            event_beta=args.event_beta,
            event_eps=args.event_eps,
            collocation_resolution=5.0,
            use_normalization=args.use_normalization,
            norm_params=norm_params
        )
        
        print(f"[OK] Model initialized with preset parameters (no training)")
    elif args.mode in [5, 6]:
        # Mode 5/6: Skip baseline PINN training
        print(f"\n{'='*80}")
        print(f"MODE {args.mode}: SKIPPING BASELINE PINN TRAINING")
        print(f"{'='*80}")
        print("[INFO] Dedicated mode logic will be executed later")
        
        # Create dummy trainer (not used)
        model = BergmanPINN(hidden_layers=[32, 64, 64, 32], activation='tanh').to(device)
        trainer = None  # Not used in mode 5
    else:
        print(f"\n{'='*80}")
        print("TRAINING BASELINE PINN FROM SCRATCH")
        print(f"{'='*80}")
        
        model = BergmanPINN(hidden_layers=[32, 64, 64, 32], activation='tanh').to(device)
        
        # Set Gb
        try:
            gb_tensor = torch.tensor(Gb_val, dtype=model.Gb.dtype, device=model.Gb.device)
            model.Gb.copy_(gb_tensor)
        except Exception:
            pass
        
        trainer = PINNTrainer(
            model=model,
            tdata=support_t,
            Gdata=support_G,
            CHO_data=support_CHO,
            I_data=support_I,
            device=device,
            lambda_phys=args.lambda_phys,
            event_beta=args.event_beta,
            event_eps=args.event_eps,
            collocation_resolution=5.0,
            use_normalization=args.use_normalization,
            norm_params=norm_params
        )
        
        trainer.train_adam(
            epochs=args.train_epochs,
            lr=args.train_lr,
            print_every=max(1, args.train_epochs // 5)
        )
        
        print(f"[OK] Training completed")
        print(f"  Final loss: {trainer.history['loss_total'][-1]:.4e}")
    
    # Evaluate based on mode
    horizon_samples = int(args.forecast_horizon_minutes / args.sampling_interval)
    
    if args.mode == 1:
        results = mode1_single_forecast(
            trainer, full_tdata, full_Gdata, full_CHO, full_I,
            support_samples, horizon_samples,
            args.history_window_hours, args.sampling_interval,
            args.use_normalization, norm_params
        )
    elif args.mode == 2:
        results = mode2_rolling_forecast(
            trainer, full_tdata, full_Gdata, full_CHO, full_I,
            support_samples, horizon_samples,
            args.history_window_hours, args.sampling_interval,
            args.use_normalization, norm_params
        )
    elif args.mode == 4:
        # Mode 4 uses preset params, already handled in training section
        results = mode1_single_forecast(
            trainer, full_tdata, full_Gdata, full_CHO, full_I,
            support_samples, horizon_samples,
            args.history_window_hours, args.sampling_interval,
            args.use_normalization, norm_params
        )
    elif args.mode == 5:
        results = mode5_pure_pinn(
            support_t, support_G, support_CHO, support_I,
            device, Gb_val, args,
            args.use_normalization, norm_params
        )
    elif args.mode == 6:
        results = mode6_ode_validation(
            full_tdata, full_Gdata, full_CHO, full_I,
            args.simulate_hours, args.sampling_interval,
            device, args,
            args.use_normalization, norm_params,
            args.save_dir, args.subject_id
        )
    
    # Save results
    results_path = os.path.join(args.save_dir, f'results_subject{args.subject_id}_mode{args.mode}.pt')
    torch.save({
        'results': results,
        'args': vars(args),
        'subject_id': args.subject_id,
        'file_id': file_id
    }, results_path)
    print(f"\n[OK] Saved results to: {results_path}")
    
    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    
    time_axis = np.arange(len(results['predictions'])) * args.sampling_interval / 60.0  # hours
    
    ax.plot(time_axis, results['ground_truth'], 'o-', label='Ground Truth', 
            color='black', linewidth=2, markersize=3, alpha=0.7)
    ax.plot(time_axis, results['predictions'], 's-', label=f'Baseline PINN (MAE={results["mae"]:.1f})', 
            color='blue', linewidth=1.5, markersize=3, alpha=0.6)
    
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Glucose (mg/dL)', fontsize=12)
    ax.set_title(f'Subject {args.subject_id} - Mode {args.mode} - Baseline PINN', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plot_path = os.path.join(args.save_dir, f'plot_subject{args.subject_id}_mode{args.mode}.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved plot to: {plot_path}")
    
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETED")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
