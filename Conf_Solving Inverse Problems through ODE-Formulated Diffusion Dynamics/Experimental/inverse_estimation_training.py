"""
inverse_estimation_training.py
----------------------------------------
Estimate model parameters (inverse problem)
for glucose-insulin ODE/PDE model using
different loss functions: L1, L2, Huber, etc.
----------------------------------------
Includes train/validation split and multi-horizon evaluation
----------------------------------------
Author: Hieu
"""
import math
import time
import numpy as np
import pandas as pd
import os
import glob
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from forward_simulation import glucose_insulin_pde, ModelParams
from scipy.interpolate import interp1d
from evaluation_metrics import calculate_metrics, print_metrics

# === Load experimental data ===
data = pd.read_excel("ShanghaiDataset/Shanghai_T1DM/1002_0_20210504.xls",  engine="xlrd")
patien_name = "1002_0_20210504"
print(patien_name)
data.columns = data.columns.str.strip()
# Làm sạch và chuẩn hóa dữ liệu
data['Date'] = pd.to_datetime(data['Date'])
t0 = data['Date'].iloc[0]
data['time_min'] = (data['Date'] - t0).dt.total_seconds() / 60.0

# Đảm bảo có cột 'Glucose Input'
if 'Glucose Input' not in data.columns:
    data['Glucose Input'] = 0.0

# Xử lý cột Glucose Input: chuyển đổi sang numeric, thay thế '.' bằng NaN
data['Glucose Input'] = pd.to_numeric(data['Glucose Input'], errors='coerce').fillna(0.0)
# Loại bỏ hàng không có dữ liệu CGM
data = data.dropna(subset=['CGM (mg / dl)']).reset_index(drop=True)

t_data = data['time_min'].to_numpy()
G_data = data['CGM (mg / dl)'].to_numpy()
G_input = data['Glucose Input'].to_numpy()

reduction_ratio = 1  # giảm còn 1/5 số lượng điểm
target_len = len(t_data) // reduction_ratio

# Tạo trục thời gian mới, liên tục từ min đến max
t_data_new = np.linspace(t_data.min(), t_data.max(), target_len)
G_data_new = np.interp(t_data_new, t_data, G_data)
G_input_new = np.interp(t_data_new, t_data, G_input)
t_data = t_data_new
G_data = G_data_new
G_input = G_input_new

def vessel_volume_dL(radius_cm, length_cm):
    """
    Tính thể tích mạch (dL) từ bán kính (cm) và chiều dài (cm).
    """
    V_ml = math.pi * (radius_cm ** 2) * length_cm  # cm^3 = mL
    V_dL = V_ml / 100.0
    return V_dL

def glucose_to_mgdl_per_min(glucose_g, absorb_time=90, Vd_dL=150):
    """
    Chuyển tổng glucose hấp thu (gram) sang tốc độ G_in (mg/dL/min)
    dùng cho mô hình PDE.
    """
    glucose_mg = glucose_g * 1000
    delta_G = glucose_mg / Vd_dL
    return delta_G / absorb_time  # mg/dL/min


def expand_glucose_input(G_input, t_data, absorb_time=90, Vd_dL=50):
    """
    Trải đều ảnh hưởng của glucose hấp thu trong khoảng absorb_time phút
    kể từ mỗi thời điểm bữa ăn.
    Sử dụng khoảng thời gian thực từ t_data (đã ở đơn vị phút).
    """
    t = np.asarray(t_data, dtype=float)
    G = np.asarray(G_input, dtype=float)
    G_in_expanded = np.zeros_like(G, dtype=float)

    # Tính khoảng thời gian trung bình giữa các mốc (đơn vị: phút)
    diffs = np.diff(t)
    dt = np.median(diffs[diffs > 0])  # loại bỏ giá trị 0 nếu có
    n_steps = max(1, int(math.ceil(absorb_time / dt)))  # số bước lan truyền hấp thu

    for i, g in enumerate(G):
        if g > 0:
            mgdl_rate = glucose_to_mgdl_per_min(g, absorb_time, Vd_dL)
            end_idx = min(i + n_steps, len(G))
            G_in_expanded[i:end_idx] += mgdl_rate

    return G_in_expanded

# === Data splitting function ===
def split_train_validation(t_data, G_data, G_input, train_ratio=0.8):
    """
    Split data into train and validation sets based on time.
    Train: first train_ratio portion of time
    Validation: remaining portion
    """
    n_total = len(t_data)
    n_train = int(n_total * train_ratio)

    # Split data
    t_train = t_data[:n_train]
    G_train = G_data[:n_train]
    G_input_train = G_input[:n_train]

    t_val = t_data[n_train:]
    G_val = G_data[n_train:]
    G_input_val = G_input[n_train:]

    print(f"Train set: {len(t_train)} points ({t_train[0]:.1f} to {t_train[-1]:.1f} min)")
    print(f"Validation set: {len(t_val)} points ({t_val[0]:.1f} to {t_val[-1]:.1f} min)")

    return t_train, G_train, G_input_train, t_val, G_val, G_input_val

# === Define general simulation wrapper ===
def simulate_model(params_vec, t_data, G_input=None, G0=100, I0=10):
    """
    Run PDE-based simulation using given parameter vector.
    Handles time-varying G_in(t) from experimental glucose input data.

    Parameters vector: [d_G, d_I, v_G, v_I, c, a, n, m, mu_G, mu_I]
    """
    # unpack params
    params = ModelParams()
    (
        params.d_G, params.d_I,
        params.v_G, params.v_I,
        params.c, params.a, params.n, params.m,
        params.mu_G, params.mu_I
    ) = params_vec

    # === create time-dependent G_in interpolation ===
    # === convert glucose input (g) → mg/dL/min ===
    if G_input is None:
        G_input = np.zeros_like(t_data)
    else:
        G_input = expand_glucose_input(G_input, t_data, absorb_time=120, Vd_dL=100)

    G_in_func = interp1d(t_data, G_input, kind='previous', bounds_error=False, fill_value=(G_input[0], G_input[-1]))

    # --- PDE system wrapper with time-varying G_in ---
    def pde_timevarying(t, y):
        params.G_in = G_in_func(t)
        return glucose_insulin_pde(t, y, params)

    # initial condition
    y0 = np.concatenate([np.full(params.nx, G0), np.full(params.nx, I0)])

    # solve PDE across the entire time window
    sol = solve_ivp(pde_timevarying, [t_data[0], t_data[-1]], y0,
                    t_eval=t_data, method='RK45', rtol=1e-4, atol=1e-6)

    # Check if solution was successful and has correct shape
    if not sol.success or sol.y.shape[1] != len(t_data):
        # If integration failed or returned wrong number of points, return NaN arrays
        # This will cause the loss function to return a large penalty value
        G_model = np.full(len(t_data), np.nan)
        I_model = np.full(len(t_data), np.nan)
        return G_model, I_model

    # lấy glucose và insulin tại trung tâm
    center = params.nx // 2
    G_model = sol.y[center, :]
    I_model = sol.y[params.nx + center, :]  # Insulin values at center

    return G_model, I_model


# === Loss functions ===
def loss_L1(params_vec, t_data, G_data, G_input):
    G_model, _ = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)):
        return 1e10  # Large penalty for failed simulations
    return np.sum(np.abs(G_model - G_data))

def loss_L2(params_vec, t_data, G_data, G_input):
    G_model, _ = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)):
        return 1e10  # Large penalty for failed simulations
    return np.sum((G_model - G_data)**2)

def loss_Huber(params_vec, delta=1.0, t_data=None, G_data=None, G_input=None):
    G_model, _ = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)):
        return 1e10  # Large penalty for failed simulations
    diff = np.abs(G_model - G_data)
    return np.sum(np.where(diff < delta, 0.5 * diff**2, delta * (diff - 0.5 * delta)))

def loss_L2_TV(params_vec, lam=0.1, penalty_weight=1e5, t_data=None, G_data=None, G_input=None):
    G_model, I_model = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)) or np.any(np.isnan(I_model)):
        return 1e10  # Large penalty for failed simulations
    data_term = np.sum((G_model - G_data)**2)
    smooth_term = lam * np.sum(np.abs(np.diff(params_vec)))


    return data_term + smooth_term


def loss_L1_TV(params_vec, lam=0.1, penalty_weight=1e5, t_data=None, G_data=None, G_input=None):
    """
    L1+TV loss function: same as L2_TV but uses L1 (absolute difference) for data term.
    This is less sensitive to outliers compared to L2.
    """
    G_model, I_model = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)) or np.any(np.isnan(I_model)):
        return 1e10  # Large penalty for failed simulations
    # Use L1 loss (absolute difference) instead of L2 (squared difference)
    data_term = np.sum(np.abs(G_model - G_data))
    smooth_term = lam * np.sum(np.abs(np.diff(params_vec)))

    # Add penalty for glucose values below 40 mg/dL (using sigmoid for smooth penalty)
    glucose_low_penalty = penalty_weight * np.sum(1 / (1 + np.exp((G_model - 40)/5)))
    # Add penalty for glucose values above 300 mg/dL
    glucose_high_penalty = penalty_weight * np.sum(np.maximum(0, G_model - 300))
    # Add penalty for insulin values below 0
    insulin_low_penalty = penalty_weight * np.sum(np.maximum(0, -I_model))
    # Penalize negative parameters strongly (physical positivity)
    params_vec = np.asarray(params_vec)
    param_neg_penalty = penalty_weight * np.sum(np.maximum(0.0, -params_vec))

    return data_term + smooth_term + glucose_low_penalty + glucose_high_penalty + insulin_low_penalty + param_neg_penalty

# === Optimization routine ===
def estimate_parameters(loss_func, x0, method='Nelder-Mead', name='L1', bounds=None):
    print(f"\n>>> Running inverse estimation with {name} loss...")
    start_time = time.time()
    res = minimize(loss_func, x0, method=method, options={'disp': True}, bounds=bounds)
    end_time = time.time()
    elapsed_time = end_time - start_time

    print(f"\n{name} optimization completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    print(f"{name} estimated params:\n", res.x)
    return res.x

# === Multi-horizon evaluation ===
def evaluate_forecast_horizons(t_data, G_true, G_pred, horizons_minutes=[30, 60, 90]):
    """
    Evaluate forecast accuracy at different horizons (30min, 60min, 90min)
    following international standards for glucose prediction.

    For each horizon, calculate forecasts at every time point and average the results.

    Returns metrics for each horizon.
    """
    dt = np.median(np.diff(t_data))  # average time step in minutes
    results = {}

    for horizon_min in horizons_minutes:
        # Number of steps for this horizon
        n_steps = int(horizon_min / dt)

        if n_steps >= len(G_true) - 1:
            print(f"Warning: Horizon {horizon_min}min too long for available data")
            continue

        # Collect all forecasts at this horizon
        true_values = []
        pred_values = []

        # For each starting point, get forecast at horizon
        for i in range(len(G_pred) - n_steps):
            # True value at t + horizon_min
            true_val = G_true[i + n_steps]
            # Model prediction at t + horizon_min (using current model prediction)
            pred_val = G_pred[i + n_steps]

            true_values.append(true_val)
            pred_values.append(pred_val)

        if len(true_values) > 10:  # Need minimum data points
            true_values = np.array(true_values)
            pred_values = np.array(pred_values)

            metrics = calculate_metrics(true_values, pred_values)
            results[f'{horizon_min}min'] = metrics
            print(f"\n--- {horizon_min}min Horizon Forecast ({len(true_values)} points) ---")
            print_metrics(metrics)
        else:
            print(f"Insufficient data for {horizon_min}min horizon (only {len(true_values)} points)")

    return results

# === Run training with validation ===
if __name__ == "__main__":
    # Initial parameter values: [d_G, d_I, v_G, v_I, c, a, n, m, mu_G, mu_I]
    # Note: m=150, mu_G=0.015, mu_I=0.2 are defaults in ModelParams
    x0 = [0.0013, 0.00018, 0.05, 0.05, 0.0005, 6.27, 2, 150, 0.015, 0.2]

    # Split data into train/validation
    t_train, G_train, G_input_train, t_val, G_val, G_input_val = split_train_validation(
        t_data, G_data, G_input, train_ratio=0.8
    )

    # Train on training set
    print("\n" + "="*60)
    print("TRAINING PHASE")
    print("="*60)

    # Create training loss function
    def train_loss_func(params_vec):
        return loss_L2_TV(params_vec, lam=0.1, t_data=t_train, G_data=G_train, G_input=G_input_train)

    bounds = [
            (1e-6, 5e-3),    # d_G
            (1e-7, 2e-4),    # d_I
            (0.005, 0.3),    # v_G
            (0.005, 0.3),    # v_I
            (1e-6, 1e-2),    # c
            (0.1, 50.0),     # a
            (0.5, 5.0),      # n
            (10.0, 500.0),   # m
            (1e-4, 0.1),     # mu_G
            (0.01, 1.0)      # mu_I
        ]
    theta = estimate_parameters(
        train_loss_func,
        method='Nelder-Mead',
        name='L2_TV_Train',
        x0=x0,
        bounds=bounds,
    )

    # Validation phase
    print("\n" + "="*60)
    print("VALIDATION PHASE")
    print("="*60)

    # Simulate with trained parameters on validation set
    G_fit_val, _ = simulate_model(theta, t_val, G_input_val)

    # Calculate validation metrics
    val_metrics = calculate_metrics(G_val, G_fit_val)
    print("\n--- Validation Metrics ---")
    print_metrics(val_metrics)

    # Multi-horizon forecast evaluation
    print("\n" + "="*60)
    print("MULTI-HORIZON FORECAST EVALUATION")
    print("="*60)

    # Use full data for forecasting evaluation
    G_fit_full, _ = simulate_model(theta, t_data, G_input)

    # Evaluate at different horizons
    horizon_results = evaluate_forecast_horizons(t_data, G_data, G_fit_full)

    # Create results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)

    # Plotting
    t_hours = t_data / 60.0
    t_train_hours = t_train / 60.0
    t_val_hours = t_val / 60.0

    plt.figure(figsize=(12, 8))

    # Plot training fit
    plt.subplot(2, 1, 1)
    plt.plot(t_train_hours, G_train, 'ko', markersize=3, label='Train Data', alpha=0.7)
    G_fit_train, _ = simulate_model(theta, t_train, G_input_train)
    plt.plot(t_train_hours, G_fit_train, 'b-', linewidth=2, label='Model Fit (Train)')
    plt.xlabel('Time (hours)')
    plt.ylabel('Glucose (mg/dL)')
    plt.title(f'Training Fit - {patien_name}')
    plt.legend()
    plt.grid(alpha=0.3)

    # Plot validation fit and forecast horizons
    plt.subplot(2, 1, 2)
    plt.plot(t_val_hours, G_val, 'ro', markersize=3, label='Validation Data', alpha=0.7)
    plt.plot(t_val_hours, G_fit_val, 'r-', linewidth=2, label='Model Fit (Validation)')

    # Add forecast horizon indicators
    for horizon_min in [30, 60, 90]:
        dt = np.median(np.diff(t_data))
        n_steps = int(horizon_min / dt)
        if n_steps < len(t_val_hours) - 1:
            plt.axvline(x=t_val_hours[-n_steps], color='orange', linestyle='--', alpha=0.7,
                       label=f'{horizon_min}min horizon' if horizon_min == 30 else "")

    plt.xlabel('Time (hours)')
    plt.ylabel('Glucose (mg/dL)')
    plt.title(f'Validation & Forecast Horizons - {patien_name}')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    # Save plot
    day_str = data['Date'].dt.date.iloc[0].strftime("%Y-%m-%d")
    plt.savefig(f"results/training_validation_{day_str}_{patien_name}.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Save results
    print("\nTraining and validation completed!")
    print(f"Results saved to: results/training_validation_{day_str}_{patien_name}.png")

    # Save parameters
    param_names = ['d_G', 'd_I', 'v_G', 'v_I', 'c', 'a', 'n', 'm', 'mu_G', 'mu_I']
    with open(f"results/trained_params_{patien_name}.txt", 'w', encoding='utf-8') as f:
        f.write(f"Trained parameters for {patien_name}\n")
        f.write(f"Training completed at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Validation RMSE: {val_metrics['RMSE']:.2f}\n")
        f.write(f"Validation MAE: {val_metrics['MAE']:.2f}\n")
        f.write("-" * 50 + "\n")
        for name, value in zip(param_names, theta):
            f.write(f"{name}: {value:.6f}\n")

    print(f"Parameters saved to: results/trained_params_{patien_name}.txt")
