"""
inverse_estimation.py
----------------------------------------
Estimate model parameters (inverse problem)
for glucose-insulin ODE/PDE model using 
different loss functions: L1, L2, Huber, etc.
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
data = pd.read_excel("ShanghaiDataset/Shanghai_T1DM/1001_0_20210730.xlsx")
patien_name = "1001_0_20210730"
print(patien_name)
data.columns = data.columns.str.strip()
# Làm sạch và chuẩn hóa dữ liệu
data['Date'] = pd.to_datetime(data['Date'])
t0 = data['Date'].iloc[0]
data['time_min'] = (data['Date'] - t0).dt.total_seconds() / 60.0

# Đảm bảo có cột 'Glucose Input'
if 'Glucose Input' not in data.columns:
    data['Glucose Input'] = 0.0
data['Glucose Input'] = data['Glucose Input'].fillna(0.0)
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
def loss_L1(params_vec):
    G_model, _ = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)):
        return 1e10  # Large penalty for failed simulations
    return np.sum(np.abs(G_model - G_data))

def loss_L2(params_vec):
    G_model, _ = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)):
        return 1e10  # Large penalty for failed simulations
    return np.sum((G_model - G_data)**2)

def loss_Huber(params_vec, delta=1.0):
    G_model, _ = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)):
        return 1e10  # Large penalty for failed simulations
    diff = np.abs(G_model - G_data)
    return np.sum(np.where(diff < delta, 0.5 * diff**2, delta * (diff - 0.5 * delta)))

def loss_L2_TV(params_vec, lam=0.1, penalty_weight=1e5):
    G_model, I_model = simulate_model(params_vec, t_data, G_input)
    if np.any(np.isnan(G_model)) or np.any(np.isnan(I_model)):
        return 1e10  # Large penalty for failed simulations
    data_term = np.sum((G_model - G_data)**2)
    smooth_term = lam * np.sum(np.abs(np.diff(params_vec)))

    # Add penalty for glucose values below 40 mg/dL (using sigmoid for smooth penalty)
    glucose_low_penalty = penalty_weight * np.sum(1 / (1 + np.exp((G_model - 40)/5)))
    # Add penalty for glucose values above 300 mg/dL
    glucose_high_penalty = penalty_weight * np.sum(np.maximum(0, G_model - 300))
    # Add penalty for insulin values below 0
    insulin_low_penalty = penalty_weight * np.sum(np.maximum(0, -I_model))
    # Penalize negative parameters strongly (physical positivity)
    #params_vec = np.asarray(params_vec)
    #param_neg_penalty = penalty_weight * np.sum(np.maximum(0.0, -params_vec))
    
    return data_term + smooth_term 


def loss_L1_TV(params_vec, lam=0.1, penalty_weight=1e5):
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
    res = minimize(loss_func, x0, method=method, options={'maxiter': 500, 'disp': True}, bounds=bounds)
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"\n{name} optimization completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    print(f"{name} estimated params:\n", res.x)
    return res.x


# === Run section ===
if __name__ == "__main__":
    # Initial parameter values: [d_G, d_I, v_G, v_I, c, a, n, m, mu_G, mu_I]
    # Note: m=150, mu_G=0.015, mu_I=0.2 are defaults in ModelParams
    x0 = [0.0013, 0.00018, 0.05, 0.05, 0.0005, 6.27, 2, 150, 0.015, 0.2]    
    
    # Load best parameters from most recent tuning results    
    if False:
        # Get most recent setting data        
        theta = [3.08917986e-03, 1.97618219e-04, 8.25470814e-02, 5.09128923e-02,
 2.35534660e-04, 4.71866509e+00, 2.61034525e+00, 2.71834874e+02,
 9.24857744e-04, 7.29016615e-01]

        print(f"Loaded parameters: {theta}")
    else:
        print("No best_params file found. Running optimization...")
        # Run L2+TV optimization        
        # suggested bounds
        bounds = [
            (1e-10, 2e-2),      # d_G — khuếch tán glucose: cho phép gấp 4 lần so trước, và xuống thấp hơn
            (1e-10, 1e-3),     # d_I — khuếch tán insulin: cho phép thấp hơn và cao hơn
            (1e-4, 1.0),       # v_G — advection glucose: cho phép tốc độ vận chuyển cao hơn
            (1e-4, 1.0),       # v_I — advection insulin: mở rộng cả hai chiều
            (1e-8, 0.1),       # c — hệ số tương tác glucose–insulin: gấp đôi max cũ
            (0.001, 500.0),     # a — biên độ phản ứng insulin: tăng 2.5–3× max cũ
            (0.001, 15.0),       # n — Hill coefficient: cho phép phi tuyến mạnh hơn
            (0.001, 5000.0),    # m — ngưỡng điều hòa: mở gấp 10× (để không bó)
            (1e-7, 0.5),       # mu_G — tỉ lệ thoái biến glucose: mở rộng xuống và lên gấp 5×
            (0.001, 3.0)       # mu_I — thoái biến insulin: mở rộng 2× trên
        ]
        
        theta = estimate_parameters(
            lambda x: loss_L2_TV(x, lam=0.1), 
            method='Nelder-Mead',
            name='L2_TV',
            x0=x0,
            bounds=bounds,
        )    
    
    # === Compare fitted vs data ===
    G_fit, _ = simulate_model(theta, t_data, G_input)

    # === Calculate evaluation metrics ===
    metrics = calculate_metrics(G_data, G_fit)
    print_metrics(metrics)

    # Convert time to hours for plotting
    t_hours = t_data / 60.0

    # Vẽ theo ngày/giờ
    plt.figure(figsize=(10, 5))
    plt.plot(t_hours, G_data, 'ko', label='Data (CGM)')
    plt.plot(t_hours, G_fit, 'r-', linewidth=2, label='Model Fit (L2+TV)')
    plt.xlabel('Time (hours)')
    plt.ylabel('Glucose (mg/dL)')
    plt.title('Glucose Model Fit with L2+TV Regularization')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Lưu biểu đồ theo ngày
    day_str = data['Date'].dt.date.iloc[0].strftime("%Y-%m-%d")
    plt.savefig(f"results/inverse_fit_L2_TV_{day_str}_{patien_name}.png", dpi=300)
    plt.close()
