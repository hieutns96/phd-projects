#!/usr/bin/env python3
"""
Forward simulation for glucose-insulin model with Shanghai_T1DM dataset.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# === STEP 1: DEFINE PARAMETERS ===
class ModelParams:
    def __init__(self):
        self.L = 15.0
        self.mu_G = 0.015
        self.mu_I = 0.2
        self.v_G = 0.05
        self.v_I = 0.05
        self.d_G = 0.0013
        self.d_I = 0.00018
        self.m = 150
        self.G_in = 1.8
        self.a = 6.27
        self.c = 0.0005
        self.n = 1
        self.nx = 31
        self.dx = self.L / (self.nx - 1)
        self.x = np.linspace(0, self.L, self.nx)
        self.t_end = 200

# === STEP 2: DEFINE PDE SYSTEM (Neumann boundary) ===
def glucose_insulin_pde(t, y, params):
    nx = params.nx
    G = np.maximum(y[:nx], 0)
    I = np.maximum(y[nx:], 0)
    dG_dt = np.zeros(nx)
    dI_dt = np.zeros(nx)

     # --- Interior points ---
    for i in range(1, nx - 1):
        # Glucose
        d2G_dx2 = (G[i+1] - 2*G[i] + G[i-1]) / params.dx**2
        dG_dx = (G[i+1] - G[i-1]) / (2 * params.dx)
        dG_dt[i] = (
            params.d_G * d2G_dx2
            - params.v_G * dG_dx           
            - params.c * I[i] * G[i]
            - params.mu_G * G[i]
        )

        # Insulin
        d2I_dx2 = (I[i+1] - 2*I[i] + I[i-1]) / params.dx**2
        dI_dx = (I[i+1] - I[i-1]) / (2 * params.dx)
        insulin_prod = params.a * (G[i] ** params.n) / ((params.m + abs(G[i]) ) ** params.n)
        dI_dt[i] = (
            params.d_I * d2I_dx2
            - params.v_I * dI_dx
            + insulin_prod
            - params.mu_I * I[i]
        )

    # --- Neumann boundary conditions (zero flux) ---
    d2G_dx2_0 = 2 * (G[1] - G[0]) / params.dx**2
    dG_dt[0] = (
        params.d_G * d2G_dx2_0
        - params.v_G * (G[1] - G[0]) / params.dx  # one-sided gradient
        + params.G_in                   # inflow term only here!
        - params.c * I[0] * G[0]
        - params.mu_G * G[0]
    )

    # Insulin boundary x=0 (zero flux)
    d2I_dx2_0 = 2 * (I[1] - I[0]) / params.dx**2
    dI_dt[0] = (
        params.d_I * d2I_dx2_0
        - params.v_I * 0.0
        + params.a * (G[0] ** params.n) / ((params.m + abs(G[0]) + 1e-8) ** params.n)
        - params.mu_I * I[0]
    )

    # --- Right boundary (x=L): zero flux ---
    d2G_dx2_n = 2 * (G[-2] - G[-1]) / params.dx**2
    dG_dt[-1] = (
        params.d_G * d2G_dx2_n
        - params.v_G * 0.0
        - params.c * I[-1] * G[-1]
        - params.mu_G * G[-1]
    )

    d2I_dx2_n = 2 * (I[-2] - I[-1]) / params.dx**2
    dI_dt[-1] = (
        params.d_I * d2I_dx2_n
        - params.v_I * 0.0
        + params.a * (G[-1] ** params.n) / ((params.m + abs(G[-1]) + 1e-8) ** params.n)
        - params.mu_I * I[-1]
    )
    return np.concatenate([dG_dt, dI_dt])

# === STEP 3: LOAD SHANGHAI DATA ===
def load_shanghai_summary(summary_path):
    df = pd.read_excel(summary_path)
    print(f"Loaded {len(df)} patients from summary.")
    return df

# === STEP 4: RUN SIMULATION ===
def run_simulation(params, G0=100, I0=10):
    y0 = np.concatenate([np.full(params.nx, G0), np.full(params.nx, I0)])
    t_eval = np.linspace(0, params.t_end, 120)
    sol = solve_ivp(glucose_insulin_pde, [0, params.t_end], y0,
                    t_eval=t_eval, args=(params,), method='RK45', rtol=1e-4)
    return sol

# === STEP 5: MAIN EXECUTION ===
def main():
    dataset_dir = r"D:\phd-projects\Conf_Solving Inverse Problems through ODE-Formulated Diffusion Dynamics\Experimental\ShanghaiDataset"
    summary_file = os.path.join(dataset_dir, "Shanghai_T1DM_Summary.xlsx")

    if not os.path.exists(summary_file):
        print("❌ Dataset summary not found!")
        return

    summary = load_shanghai_summary(summary_file)
    params = ModelParams()

    # Example: simulate for first patient
    print("Running forward simulation for Patient 1...")
    sol = run_simulation(params)

    # Lấy chỉ số giữa của miền không gian
    center = params.nx // 2

    # Lấy nghiệm glucose tại vị trí giữa theo thời gian
    G_center = sol.y[center, :]

    # Plot glucose tại trung tâm
    plt.figure(figsize=(8,5))
    plt.plot(sol.t, G_center, 'b-', label='Simulated Glucose')

    plt.xlabel('Time (min)')
    plt.ylabel('Glucose (mg/dL)')
    plt.title('Forward Simulation - Patient 1 (Center position)')
    plt.legend()
    plt.grid(alpha=0.3)

    # 👇 thêm dòng này để trục Oy bắt đầu từ 0
    plt.ylim(bottom=0)

    plt.tight_layout()
    plt.savefig("forward_simulation_patient1.png", dpi=300)
    plt.close()


    print("✅ Simulation done. Result saved to forward_simulation_patient1.png")

if __name__ == "__main__":
    main()
