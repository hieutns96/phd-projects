"""
test_parameters.py - Quick run-and-plot

Mục tiêu: test nhanh tham số trên một file dataset.
Chỉ cần: load file, simulate toàn bộ timeline, vẽ predict + true.
"""
from forward_simulation import ModelParams  # (đảm bảo đã import ở đầu)
import math
import time
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from forward_simulation import glucose_insulin_pde, ModelParams
from scipy.interpolate import interp1d
from evaluation_metrics import calculate_metrics, print_metrics

def load_dataset(path):
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'])
    t0 = df['Date'].iloc[0]
    df['time_min'] = (df['Date'] - t0).dt.total_seconds() / 60.0
    if 'Glucose Input' not in df.columns:
        df['Glucose Input'] = 0.0
    df['Glucose Input'] = pd.to_numeric(df['Glucose Input'], errors='coerce').fillna(0.0)
    df = df.dropna(subset=['CGM (mg / dl)']).reset_index(drop=True)
    return df

def expand_glucose_input(G_input, t_data, absorb_time=240, Vd_dL=100, tau=None):
    """Phân bố hấp thu glucose theo phân rã mũ (exponential decay).

    - G_input: lượng glucose ăn vào (grams) tại các thời điểm t_data.
    - t_data: mốc thời gian (phút).
    - absorb_time: khoảng thời gian hấp thu (phút) để phân bố ảnh hưởng.
    - Vd_dL: thể tích phân bố (dL) để đổi grams -> mg/dL.
    - tau: hằng số thời gian (phút) cho phân rã mũ; nếu None sẽ đặt ~ absorb_time/3.

    Bảo toàn khối lượng: tổng diện tích dưới đường cong infusion rate bằng delta_G (mg/dL).
    """
    t = np.asarray(t_data, dtype=float)
    G = np.asarray(G_input, dtype=float)
    G_in_expanded = np.zeros_like(G, dtype=float)

    diffs = np.diff(t)
    dt_candidates = diffs[diffs > 0]
    dt = np.median(dt_candidates) if len(dt_candidates) else 5.0
    n_steps = max(1, int(math.ceil(absorb_time / dt)))
    if tau is None or tau <= 0:
        tau = max(dt, absorb_time / 3.0)

    # Hạt nhân phân rã mũ theo thời gian k*dt
    k = np.arange(n_steps, dtype=float)
    weights = np.exp(-(k * dt) / tau)
    # Chuẩn hóa để diện tích (sum(rate*dt)) = delta_G
    norm = weights.sum() * dt
    if norm <= 0:
        norm = absorb_time  # fallback an toàn

    for i, g in enumerate(G):
        if g > 0:
            # Đổi grams -> mg/dL
            glucose_mg = g * 1000.0
            delta_G = glucose_mg / Vd_dL
            A = delta_G / norm  # biên độ rate (mg/dL per minute)

            end_idx = min(i + n_steps, len(G))
            steps = end_idx - i
            if steps > 0:
                # Áp dụng rate theo phân rã mũ cho các bước kế tiếp
                G_in_expanded[i:end_idx] += A * weights[:steps]

    return G_in_expanded


def simulate_model(params_vec, t_data, G_input=None, G0=100, I0=10):
    """Run PDE simulation with given parameters"""
    params = ModelParams()
    # Hỗ trợ vector 9 hoặc 10 phần tử (thiếu 'n' thì dùng mặc định)
    if len(params_vec) == 10:
        (params.d_G, params.d_I, params.v_G, params.v_I,
         params.c, params.a, params.n, params.m,
         params.mu_G, params.mu_I) = params_vec
    elif len(params_vec) == 9:
        (params.d_G, params.d_I, params.v_G, params.v_I,
         params.c, params.a, params.m, params.mu_G, params.mu_I) = params_vec
        # giữ params.n mặc định
    else:
        raise ValueError("params_vec must have length 9 or 10")

    if G_input is None:
        G_input = np.zeros_like(t_data)
    else:
        G_input = expand_glucose_input(G_input, t_data, absorb_time=120, Vd_dL=150, tau=30)

    G_in_func = interp1d(t_data, G_input, kind='previous',
                        bounds_error=False, fill_value=(G_input[0], G_input[-1]))
    def pde_timevarying(t, y):
        params.G_in = G_in_func(t)
        return glucose_insulin_pde(t, y, params)

    y0 = np.concatenate([np.full(params.nx, G0), np.full(params.nx, I0)])

    sol = solve_ivp(pde_timevarying, [t_data[0], t_data[-1]], y0,
                    t_eval=t_data, method='RK45', rtol=1e-4, atol=1e-6)

    if not sol.success or sol.y.shape[1] != len(t_data):
        print(f"⚠️ Solver failed at t={t_data[-1]:.2f} → {sol.message}")
        G_model = np.full(len(t_data), np.nan)
        I_model = np.full(len(t_data), np.nan)
        return G_model, I_model, sol

    center = params.nx // 2
    G_model = sol.y[center, :]
    I_model = sol.y[params.nx + center, :]

    return G_model, I_model, sol
    
def run_quick():
    dataset_path = "ShanghaiDataset/Shanghai_T1DM/1001_0_20210730.xlsx"
    data = load_dataset(dataset_path)
    patient_name = os.path.splitext(os.path.basename(dataset_path))[0]
    print(f"Processing dataset: {patient_name}")

    t_data = data['time_min'].to_numpy()
    G_data = data['CGM (mg / dl)'].to_numpy()
    G_input = data['Glucose Input'].to_numpy()
    print(f"Data loaded: {len(t_data)} points, {t_data[-1]/60:.1f} hours total")

    # Dùng tham số mặc định từ ModelParams, KHÔNG thay đổi n (luôn = 1)
    p = ModelParams()


    # Khóa mUi là từ 0.03-0.05 ( ngưỡng sinh lý) nhưng thật ra vì tổ hơp a m muG muI là tuyến tính
    # n là từ 100-200
    # Thứ tự tham số gốc trong params_vec: [d_G, d_I, v_G, v_I, c, a, m, mu_G, mu_I]
    params_vec = np.array([0.0011,0.000225, 0.05, 0.05,       0.00005, 1, 200, 0.01, 0.1], dtype=float)

    G0 = float(G_data[0])

    # Simulate toàn bộ timeline
    t0 = time.time()
    G_pred, _, sol = simulate_model(params_vec, t_data, G_input, G0=G0)
    sim_time = time.time() - t0
    print(f"Simulation done in {sim_time:.2f}s")


    p_tmp = ModelParams()
    analyze_flux_contributions(sol, p_tmp)

    # Evaluation metrics
    metrics = calculate_metrics(G_data, G_pred)
    print_metrics(metrics, title="QUICK TEST - MODEL EVALUATION METRICS")

    # Plot predict + true
    plt.figure(figsize=(12, 6))
    plt.plot(t_data/60.0, G_data, 'k-', alpha=0.7, label='True CGM')
    plt.plot(t_data/60.0, G_pred, 'r-', linewidth=2, label='Predicted')
    plt.xlabel('Time (hours)')
    plt.ylabel('Glucose (mg/dL)')
    if 'error' in metrics:
        plt.title(f'{patient_name} - Predicted vs True')
    else:
        plt.title(f'{patient_name} - Predicted vs True\nRMSE: {metrics["RMSE"]:.2f}, MAE: {metrics["MAE"]:.2f}, R²: {metrics["R²"]:.3f}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Save
    os.makedirs('results', exist_ok=True)
    day_str = data['Date'].dt.date.iloc[0].strftime('%Y-%m-%d')
    out_path = f"results/test_quick_{day_str}_{patient_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved plot → {out_path}")

    # Save text summary
    summary_path = f"results/quick_test_summary_{day_str}_{patient_name}.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"Quick Test Summary for {patient_name}\n")
        f.write(f"Dataset: {dataset_path}\n")
        f.write(f"Start glucose G0: {G0:.2f} mg/dL\n")
        f.write(f"Simulation time: {sim_time:.2f}s\n")
        f.write("\nParameters used (defaults from ModelParams):\n")
        f.write(f"d_G={p.d_G}, d_I={p.d_I}, v_G={p.v_G}, v_I={p.v_I}, c={p.c}, a={p.a}, m={p.m}, mu_G={p.mu_G}, mu_I={p.mu_I}, n={p.n}, nx={p.nx}\n")
        f.write("\nEvaluation Metrics:\n")
        if 'error' in metrics:
            f.write(f"Error: {metrics['error']}\n")
        else:
            f.write(f"MAE: {metrics['MAE']:.4f} mg/dL\n")
            f.write(f"MSE: {metrics['MSE']:.4f} (mg/dL)^2\n")
            f.write(f"RMSE: {metrics['RMSE']:.4f} mg/dL\n")
            f.write(f"MAPE: {metrics['MAPE']:.4f} %\n")
            f.write(f"R²: {metrics['R²']:.5f}\n")
            f.write(f"Correlation: {metrics['Correlation']:.5f}\n")
            f.write(f"Max Error: {metrics['Max Error']:.4f} mg/dL\n")
            f.write(f"Median AE: {metrics['Median AE']:.4f} mg/dL\n")
            f.write(f"Mean True: {metrics['Mean True']:.4f} mg/dL\n")
            f.write(f"Mean Pred: {metrics['Mean Pred']:.4f} mg/dL\n")
            f.write(f"Std True: {metrics['Std True']:.4f} mg/dL\n")
            f.write(f"Std Pred: {metrics['Std Pred']:.4f} mg/dL\n")
    print(f"Saved summary → {summary_path}")


# === Optional diagnostic: flux contribution analysis ===
def analyze_flux_contributions(sol, params):
    """
    Phân tích đóng góp của các term PDE tại node trung tâm.
    Trả về dict chứa phần trăm ảnh hưởng từng term.
    """
    nx = params.nx
    dx = params.dx
    t = sol.t
    G = np.maximum(sol.y[:nx, :], 0.0)
    I = np.maximum(sol.y[nx:, :], 0.0)
    center = nx // 2
    n_t = len(t)

    # lưu từng term
    dG_terms = {k: np.zeros(n_t) for k in ['diff', 'adv', 'meal', 'cons', 'mu']}
    dI_terms = {k: np.zeros(n_t) for k in ['diff', 'adv', 'prod', 'mu']}

    for k in range(n_t):
        i = center
        # đạo hàm không gian
        d2G_dx2 = (G[i+1, k] - 2*G[i, k] + G[i-1, k]) / dx**2
        dG_dx = (G[i+1, k] - G[i-1, k]) / (2*dx)
        d2I_dx2 = (I[i+1, k] - 2*I[i, k] + I[i-1, k]) / dx**2
        dI_dx = (I[i+1, k] - I[i-1, k]) / (2*dx)

        # từng thành phần PDE
        dG_terms['diff'][k] = params.d_G * d2G_dx2
        dG_terms['adv'][k]  = -params.v_G * dG_dx
        dG_terms['meal'][k] = params.G_in
        dG_terms['cons'][k] = -params.c * I[i, k] * G[i, k]
        dG_terms['mu'][k]   = -params.mu_G * G[i, k]

        dI_terms['diff'][k] = params.d_I * d2I_dx2
        dI_terms['adv'][k]  = -params.v_I * dI_dx
        insulin_prod = params.a * (G[i, k]**params.n) / ((params.m + G[i, k])**params.n)
        dI_terms['prod'][k] = insulin_prod
        dI_terms['mu'][k]   = -params.mu_I * I[i, k]

    # tính trung bình trị tuyệt đối
    meanG = {k: np.mean(np.abs(v)) for k, v in dG_terms.items()}
    meanI = {k: np.mean(np.abs(v)) for k, v in dI_terms.items()}
    totalG = sum(meanG.values()) or 1e-12
    totalI = sum(meanI.values()) or 1e-12
    relG = {k: 100 * v / totalG for k, v in meanG.items()}
    relI = {k: 100 * v / totalI for k, v in meanI.items()}

    print("\n=== Glucose PDE Term Contributions ===")
    for k, v in relG.items():
        print(f"{k:>6s}: {v:6.2f}%")
    print("=== Insulin PDE Term Contributions ===")
    for k, v in relI.items():
        print(f"{k:>6s}: {v:6.2f}%")

    # Vẽ biểu đồ đóng góp glucose
    import matplotlib.pyplot as plt
    plt.figure(figsize=(9,4))
    for k, arr in dG_terms.items():
        plt.plot(t, arr, label=k)
    plt.legend()
    plt.title("Glucose PDE Term Dynamics (center node)")
    plt.xlabel("Time (min)")
    plt.ylabel("Term value")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("flux_contribution_G.png", dpi=300)
    plt.close()
    print("Saved flux term plot → flux_contribution_G.png")

    return relG, relI


if __name__ == "__main__":
    run_quick()
