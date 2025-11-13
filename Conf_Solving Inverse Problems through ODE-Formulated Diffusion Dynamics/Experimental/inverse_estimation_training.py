"""
inverse_estimation_training.py
----------------------------------------
5-Fold Time-Series Cross-Validation for
glucose-insulin ODE/PDE model (personalized setup)
----------------------------------------
- Uses improved bounds from inverse_estimation.py
- Evaluates 30/60/90 min forecast horizons
- Computes average metrics across folds (+ std per time & per fold)
----------------------------------------
Author: Hieu (final version)
"""

import math
import time
import numpy as np
import pandas as pd
import os
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
from forward_simulation import glucose_insulin_pde, ModelParams
from scipy.interpolate import interp1d
from evaluation_metrics import calculate_metrics

# === Load experimental data ===
data = pd.read_excel("ShanghaiDataset/Shanghai_T1DM/1001_0_20210730.xlsx")
patient_name = "1001_0_20210730"
print(f"\nLoaded patient: {patient_name}")
data.columns = data.columns.str.strip()

# Clean data
data['Date'] = pd.to_datetime(data['Date'])
t0 = data['Date'].iloc[0]
data['time_min'] = (data['Date'] - t0).dt.total_seconds() / 60.0
if 'Glucose Input' not in data.columns:
    data['Glucose Input'] = 0.0
data['Glucose Input'] = pd.to_numeric(data['Glucose Input'], errors='coerce').fillna(0.0)
data = data.dropna(subset=['CGM (mg / dl)']).reset_index(drop=True)

t_data = data['time_min'].to_numpy()
G_data = data['CGM (mg / dl)'].to_numpy()
G_input = data['Glucose Input'].to_numpy()

# === Expand glucose input (meal absorption smoothing) ===
def expand_glucose_input(G_input, t_data, absorb_time=180, Vd_dL=120):
    t = np.asarray(t_data, dtype=float)
    G = np.asarray(G_input, dtype=float)
    G_in_expanded = np.zeros_like(G, dtype=float)
    diffs = np.diff(t)
    dt = np.median(diffs[diffs > 0])
    n_steps = max(1, int(math.ceil(absorb_time / dt)))
    for i, g in enumerate(G):
        if g > 0:
            mgdl_rate = (g * 1000 / Vd_dL) / absorb_time
            end_idx = min(i + n_steps, len(G))
            G_in_expanded[i:end_idx] += mgdl_rate
    return G_in_expanded


# === Simulation model ===
def simulate_model(params_vec, t_data, G_input=None, G_data=None, I_data=None, G0=None, I0=None):
    params = ModelParams()
    (
        params.d_G, params.d_I,
        params.v_G, params.v_I,
        params.c, params.a, params.m,
        params.mu_G, params.mu_I
    ) = params_vec
    params.n = 1  # Michaelis-Menten exponent fixed at 1

    # Initialize G0
    if G0 is None:
        G0 = float(G_data[0]) if G_data is not None and len(G_data) > 0 else 100.0

    # Steady-state insulin initialization
    if I0 is None:
        I0 = (params.a / params.mu_I) * (G0 ** params.n) / ((params.m + G0) ** params.n)
    else:
        I0 = float(I0)

    # Expand glucose input
    if G_input is None:
        G_input = np.zeros_like(t_data)
    else:
        G_input = expand_glucose_input(G_input, t_data)

    G_in_func = interp1d(t_data, G_input, kind='previous',
                         bounds_error=False, fill_value=(G_input[0], G_input[-1]))

    def pde_timevarying(t, y):
        params.G_in = G_in_func(t)
        return glucose_insulin_pde(t, y, params)

    y0 = np.concatenate([np.full(params.nx, G0), np.full(params.nx, I0)])
    sol = solve_ivp(pde_timevarying, [t_data[0], t_data[-1]], y0,
                    t_eval=t_data, method='RK45', rtol=1e-4, atol=1e-6)

    if not sol.success or sol.y.shape[1] != len(t_data):
        return np.full(len(t_data), np.nan), np.full(len(t_data), np.nan)

    center = params.nx // 2
    G_model = sol.y[center, :]
    I_model = sol.y[params.nx + center, :]
    return G_model, I_model


# === Loss function ===
def loss_L2_TV(params_vec, lam=0.1, t_data=None, G_data=None, G_input=None, penalty_weight=1e5):
    G_model, I_model = simulate_model(params_vec, t_data, G_input, G_data=G_data)
   
    data_term = np.sum((G_model - G_data)**2)
    smooth_term = lam * np.sum((np.diff(params_vec))**2)

    return data_term + smooth_term 

# === Optimizer ===
def estimate_parameters(loss_func, x0, method='L-BFGS-B', name='L2_TV', bounds=None):
    print(f"\n>>> Running inverse estimation: {name}")
    start = time.time()
    res = minimize(loss_func, x0, method=method, bounds=bounds,
                   options={'disp': False, 'maxiter': 200})
    elapsed = time.time() - start
    print(f"{name} done in {elapsed:.2f}s.\nEstimated params:\n{res.x}\n")
    return res.x


# === Main ===
if __name__ == "__main__":
    #params.d_G, params.d_I, params.v_G, params.v_I,  params.c, params.a, params.m,  params.mu_G, params.mu_I
    x0 = [0.0013, 0.00018, 0.05, 0.05, 0.0005, 1, 200, 0.001, 0.3]
    bounds = [
        (1e-5, 0.1), (1e-5, 0.1),
        (1e-5, 0.1), (1e-5, 0.1),
        (1e-5, 0.1), (1, 1),
        (100, 2000), (1e-5, 1), (0.00001, 1)
    ]

    # Time-series CV setup
    n_splits = 5
    tscv = TimeSeriesSplit(n_splits=n_splits)
    horizons = [30, 60, 90]
    dt = np.median(np.diff(t_data))
    horizon_steps = [int(h / dt) for h in horizons]
    fold_results = {f"{h}min": [] for h in horizons}

    # Create result dir
    day_str = data['Date'].dt.date.iloc[0].strftime("%Y-%m-%d")
    patient_dir = f"results/{patient_name}_{day_str}"
    os.makedirs(f"{patient_dir}/fold_plots", exist_ok=True)

    print("\n" + "="*60)
    print(f"5-FOLD TIME SERIES CROSS-VALIDATION ({patient_name})")
    print("="*60)

    fold_params = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(t_data)):
        print(f"\n--- Fold {fold+1}/{n_splits} ---")
        print(f"Train {train_idx[0]}–{train_idx[-1]} ({len(train_idx)} pts), "
              f"Test {test_idx[0]}–{test_idx[-1]} ({len(test_idx)} pts)")

        t_train, t_test = t_data[train_idx], t_data[test_idx]
        G_train, G_test = G_data[train_idx], G_data[test_idx]
        G_input_train, G_input_test = G_input[train_idx], G_input[test_idx]

        # Train model on current fold
        def fold_loss(params_vec):
            return loss_L2_TV(params_vec, lam=0.1,
                              t_data=t_train, G_data=G_train, G_input=G_input_train)

        theta_fold = estimate_parameters(fold_loss, x0, method='Nelder-Mead',
                                         name=f'Fold{fold+1}', bounds=bounds)
        fold_params.append(theta_fold)

        # Save parameters per fold
        param_file = f"{patient_dir}/params_fold_{fold+1}.txt"
        param_names = ['d_G', 'd_I', 'v_G', 'v_I', 'c', 'a', 'm', 'mu_G', 'mu_I']
        with open(param_file, 'w', encoding='utf-8') as pf:
            pf.write(f"Parameters for Fold {fold+1} ({patient_name})\n")
            pf.write(f"Training points: {len(train_idx)}, Testing points: {len(test_idx)}\n\n")
            for name, value in zip(param_names, theta_fold):
                pf.write(f"{name}: {value:.6f}\n")
        print(f"Saved fold {fold+1} parameters → {param_file}")

        # Predict full test segment
        G0 = float(G_train[-1])
        G_pred_full, _ = simulate_model(theta_fold, t_test, G_input_test, G0=G0)

        # === Rolling evaluation per horizon ===
        for h, h_steps in zip(horizons, horizon_steps):
            if len(t_test) <= h_steps:
                continue
            rolling_rmse, rolling_mae = [], []
            for start in range(0, len(G_test) - h_steps, 5):
                G_true = G_test[start:start + h_steps]
                G_pred = G_pred_full[start:start + h_steps]
                m = calculate_metrics(G_true, G_pred)
                rolling_rmse.append(m['RMSE'])
                rolling_mae.append(m['MAE'])

            avg_rmse = np.mean(rolling_rmse)
            std_rmse = np.std(rolling_rmse)
            avg_mae = np.mean(rolling_mae)
            std_mae = np.std(rolling_mae)

            fold_results[f"{h}min"].append({'RMSE': avg_rmse, 'MAE': avg_mae,
                                            'RMSE_std': std_rmse, 'MAE_std': std_mae})

            print(f"Horizon {h:3d}min → RMSE={avg_rmse:.2f} ± {std_rmse:.2f}, "
                  f"MAE={avg_mae:.2f} ± {std_mae:.2f}")

        # === Plot per fold ===
        # Model fit on training data
        G_fit_train, _ = simulate_model(theta_fold, t_train, G_input_train)
        
        plt.figure(figsize=(12, 6))
        plt.plot(t_train / 60, G_train, 'k.', alpha=0.5, label='Train Data')
        plt.plot(t_train / 60, G_fit_train, 'b-', linewidth=1.8, label='Model Fit (Train)')
        plt.plot(t_test / 60, G_test, 'gray', alpha=0.7, label='Test Data (True)')
        plt.plot(t_test / 60, G_pred_full, 'r-', linewidth=2, label='Predicted (Test)')
        plt.xlabel("Time (hours)")
        plt.ylabel("Glucose (mg/dL)")
        plt.title(f"Fold {fold+1} Fit - {patient_name}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plot_path = f"{patient_dir}/fold_plots/fold_{fold+1}_fit_{day_str}_{patient_name}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot → {plot_path}")

    # === Final summary ===
    print("\n" + "="*60)
    print("CROSS-VALIDATION SUMMARY (mean ± std per fold & per time)")
    print("="*60)
    results_file = f"{patient_dir}/5fold_results_{day_str}_{patient_name}.txt"
    param_names = ['d_G', 'd_I', 'v_G', 'v_I', 'c', 'a', 'm', 'mu_G', 'mu_I']

    with open(results_file, "w", encoding="utf-8") as f:
        f.write(f"5-FOLD CROSS-VALIDATION RESULTS for {patient_name}\n")
        f.write(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for h in horizons:
            rmses = [m['RMSE'] for m in fold_results[f"{h}min"]]
            maes  = [m['MAE'] for m in fold_results[f"{h}min"]]
            rmse_std_within = [m['RMSE_std'] for m in fold_results[f"{h}min"]]
            mae_std_within  = [m['MAE_std'] for m in fold_results[f"{h}min"]]

            rmse_mean, rmse_std_between = np.mean(rmses), np.std(rmses)
            mae_mean, mae_std_between   = np.mean(maes), np.std(maes)
            rmse_std_within_mean = np.mean(rmse_std_within)
            mae_std_within_mean  = np.mean(mae_std_within)

            print(f"{h:3d}min → RMSE={rmse_mean:.2f} ± {rmse_std_between:.2f} (fold), "
                  f"±{rmse_std_within_mean:.2f} (time); "
                  f"MAE={mae_mean:.2f} ± {mae_std_between:.2f} (fold), "
                  f"±{mae_std_within_mean:.2f} (time)")

            f.write(f"{h:3d}min → RMSE={rmse_mean:.2f} ± {rmse_std_between:.2f} (fold), "
                    f"±{rmse_std_within_mean:.2f} (time); "
                    f"MAE={mae_mean:.2f} ± {mae_std_between:.2f} (fold), "
                    f"±{mae_std_within_mean:.2f} (time)\n")

        f.write("\nParameter Averages (over 5 folds):\n")
        mean_params = np.mean(np.array(fold_params), axis=0)
        for name, val in zip(param_names, mean_params):
            f.write(f"{name}: {val:.6f}\n")

    print(f"\nAll results saved in: {patient_dir}")
