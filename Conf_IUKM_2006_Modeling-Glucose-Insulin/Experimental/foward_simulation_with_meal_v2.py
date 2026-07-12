#!/usr/bin/env python3
"""
Forward simulation for glucose-insulin model with meal intake.
Version 2: two-phase insulin secretion (I1 = fast phase, I2 = slow phase).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from pde_spatial_config import (
    PDE_L, PDE_NX, PDE_V_G, PDE_D_G, PDE_V_I, PDE_D_I,
    PDE_IDX_BLOOD, PDE_IDX_CGM,
)

# === STEP 1: DEFINE PARAMETERS ===
class ModelParams:
    def __init__(self):
        self.G0 = 100
        self.I0 = 10
        self.L = PDE_L
        self.mu_G = 0.001
        self.mu_I = 0.05
        self.v_G = PDE_V_G
        self.v_I = PDE_V_I
        self.d_G = PDE_D_G
        self.d_I = PDE_D_I
        self.m = 100
        # G_in will be time-dependent now
        self.G_in_hepatic = 0.6  # steady state glucose inflow

        # legacy single-phase gain (không dùng nữa nhưng giữ lại nếu cần)
        self.a = 1
        self.n = 1

        # Two-phase insulin parameters
        self.G_basal = 90.0   # đường huyết nền để tính G_excess
        self.a1 = 0.8         # gain pha nhanh
        self.a2 = 0.4         # gain pha chậm
        self.tau1 = 10.0      # thời hằng pha 1 (phút) – nhanh
        self.tau2 = 60.0      # thời hằng pha 2 (phút) – chậm

        # Nhạy insulin ngoại biên
        self.c = 0.0005

        self.nx = PDE_NX
        self.dx = self.L / (self.nx - 1)
        self.x = np.linspace(0, self.L, self.nx)
        self.idx_blood = PDE_IDX_BLOOD
        self.idx_cgm = PDE_IDX_CGM
        self.t_end = 300

        # Meal parameters
        self.meal_time = 10.0      # start meal at 10 minutes
        self.meal_duration = 60.0  # absorption window (min)
        self.meal_carbs = 60.0     # 60g carbohydrates
        self.Vg = 50.0             # glucose distribution volume in dL

# === STEP 2: MEAL RATE OF APPEARANCE FUNCTION ===
def meal_rate_of_appearance(t, params):
    t0 = getattr(params, 'meal_time', 0.0)
    T  = float(getattr(params, 'meal_duration', 0.0))
    if T <= 0:
        return 0.0
    if t < t0 or t > (t0 + T):
        return 0.0

    # Normalized time in [0,1]
    u = (t - t0) / T

    # Beta(2,2) PDF over [0,1]: f(u) = 6 u (1 - u), integrates to 1
    pdf_u = 6.0 * u * (1.0 - u)

    total_glucose_mg = float(getattr(params, 'meal_carbs', 0.0)) * 1000.0  # mg
    Vg_dL = float(getattr(params, 'Vg', 100.0))
    total_area_mgdl = (total_glucose_mg / Vg_dL) if Vg_dL > 0 else 0.0     # mg/dL

    # Ra(t) [mg/dL/min] so that ∫ Ra dt = total_area_mgdl
    Ra = total_area_mgdl * (pdf_u / T)
    return Ra


def glucose_inflow(t, params):
    meal_inflow = meal_rate_of_appearance(t, params)
    return meal_inflow

# === STEP 3: DEFINE PDE SYSTEM (Neumann boundary) ===
def glucose_insulin_pde(t, y, params):
    nx = params.nx

    # unpack state
    G  = np.maximum(y[:nx], 0)
    I  = np.maximum(y[nx:2*nx], 0)
    I1 = np.maximum(y[2*nx:3*nx], 0)
    I2 = np.maximum(y[3*nx:4*nx], 0)

    dG_dt  = np.zeros(nx)
    dI_dt  = np.zeros(nx)
    dI1_dt = np.zeros(nx)
    dI2_dt = np.zeros(nx)

    # --- Interior points ---
    for i in range(1, nx - 1):
        # Glucose
        d2G_dx2 = (G[i+1] - 2*G[i] + G[i-1]) / params.dx**2
        dG_dx   = (G[i+1] - G[i-1]) / (2 * params.dx)

        dG_dt[i] = (
            params.d_G * d2G_dx2
            - params.v_G * dG_dx
            - params.c * I[i] * G[i]
            - params.mu_G * G[i]
            + params.G_in_hepatic
        )

        # Insulin (circulating)
        d2I_dx2 = (I[i+1] - 2*I[i] + I[i-1]) / params.dx**2
        dI_dx   = (I[i+1] - I[i-1]) / (2 * params.dx)

        insulin_prod = I1[i] + I2[i]

        dI_dt[i] = (
            params.d_I * d2I_dx2
            - params.v_I * dI_dx
            + insulin_prod
            - params.mu_I * I[i]
        )

        # Two-phase secretion dynamics (no diffusion/advection)
        G_excess = max(G[i] - params.G_basal, 0.0)
        dI1_dt[i] = (-I1[i] + params.a1 * G_excess) / params.tau1
        dI2_dt[i] = (-I2[i] + params.a2 * G_excess) / params.tau2

    # ===== LEFT BOUNDARY (x = 0) =====
    G_meal_rate = glucose_inflow(t, params)
    d2G_dx2_0 = 2 * (G[1] - G[0]) / params.dx**2

    if G_meal_rate > 0:
        G_inlet_base = params.G0
        G_inlet_t = G_inlet_base + (params.dx / params.v_G) * G_meal_rate
        dG_dx_0 = (G[0] - G_inlet_t) / params.dx
        adv_0 = - params.v_G * dG_dx_0
        if adv_0 < 0:
            adv_0 = 0.0
    else:
        adv_0 = 0.0

    dG_dt[0] = (
        params.d_G * d2G_dx2_0
        + adv_0
        + params.G_in_hepatic
        - params.c * I[0] * G[0]
        - params.mu_G * G[0]
    )

    # Insulin at x=0
    d2I_dx2_0 = 2 * (I[1] - I[0]) / params.dx**2
    insulin_prod_0 = I1[0] + I2[0]
    dI_dt[0] = (
        params.d_I * d2I_dx2_0
        + insulin_prod_0
        - params.mu_I * I[0]
    )

    # I1, I2 at x=0 (ODE only)
    G_excess_0 = max(G[0] - params.G_basal, 0.0)
    dI1_dt[0] = (-I1[0] + params.a1 * G_excess_0) / params.tau1
    dI2_dt[0] = (-I2[0] + params.a2 * G_excess_0) / params.tau2

    # ===== RIGHT BOUNDARY (x = L, closed) =====
    d2G_dx2_L = 2 * (G[-2] - G[-1]) / params.dx**2
    dG_dt[-1] = (
        params.d_G * d2G_dx2_L
        - params.c * I[-1] * G[-1]
        - params.mu_G * G[-1]
        + params.G_in_hepatic
    )

    d2I_dx2_L = 2 * (I[-2] - I[-1]) / params.dx**2
    insulin_prod_L = I1[-1] + I2[-1]
    dI_dt[-1] = (
        params.d_I * d2I_dx2_L
        + insulin_prod_L
        - params.mu_I * I[-1]
    )

    G_excess_L = max(G[-1] - params.G_basal, 0.0)
    dI1_dt[-1] = (-I1[-1] + params.a1 * G_excess_L) / params.tau1
    dI2_dt[-1] = (-I2[-1] + params.a2 * G_excess_L) / params.tau2

    return np.concatenate([dG_dt, dI_dt, dI1_dt, dI2_dt])

# === STEP 4: LOAD SHANGHAI DATA (giữ nguyên nếu bạn dùng) ===
def load_shanghai_summary(summary_path):
    df = pd.read_excel(summary_path)
    print(f"Loaded {len(df)} patients from summary.")
    return df

# === STEP 5: RUN SIMULATION ===
def run_simulation(params, G0=100, I0=10):
    params.G0 = G0
    params.I0 = I0

    G_init  = np.full(params.nx, G0)
    I_init  = np.full(params.nx, I0)
    I1_init = np.zeros(params.nx)  # chưa kích thích
    I2_init = np.zeros(params.nx)

    y0 = np.concatenate([G_init, I_init, I1_init, I2_init])

    t_eval = np.linspace(0, params.t_end, 120)
    sol = solve_ivp(
        glucose_insulin_pde, [0, params.t_end], y0,
        t_eval=t_eval, args=(params,),
        method='RK45', rtol=1e-4
    )
    return sol

# === STEP 6: PLOT RESULTS ===
def plot_meal_simulation_case(sol, params, case_name, description):
    nx = params.nx
    G_blood = sol.y[params.idx_blood, :]
    G_cgm = sol.y[params.idx_cgm, :]
    I = sol.y[nx + params.idx_cgm, :]
    t = sol.t

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # 1) GLUCOSE (TOP): blood (x=0) vs interstitial/CGM (x=L)
    ax = axes[0]
    ax.plot(t, G_blood, 'b--', linewidth=1.5, alpha=0.8, label="Glucose blood (x=0)")
    ax.plot(t, G_cgm, 'b-', linewidth=2, label="Glucose CGM (x=L)")
    ax.axhspan(70, 180, color='green', alpha=0.15, label="Safe range")
    ax.axvline(params.meal_time, color='red', linestyle='--')
    ax.axvline(params.meal_time + params.meal_duration, color='red', linestyle=':')

    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_title(f"{case_name}: Glucose & Insulin Response (2-phase model)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    # disease annotation
    ax.text(
        0.02, 0.95, description,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    # 2) INSULIN (BOTTOM)
    ax = axes[1]
    ax.plot(t, I, 'orange', linewidth=2, label=f"Insulin ({case_name})")
    ax.axhspan(5, 25, color='orange', alpha=0.15)
    ax.axvline(params.meal_time, color='red', linestyle='--')
    ax.axvline(params.meal_time + params.meal_duration, color='red', linestyle=':')

    ax.set_ylabel("Insulin (a.u.)")
    ax.set_xlabel("Time (min)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    plt.tight_layout()
    filename = f"subplot_v2_{case_name.replace(' ', '_')}.png"
    plt.savefig(filename, dpi=300)
    plt.close()

def plot_glucose_rate_appearance(params):
    t_end_plot = max(params.meal_time + params.meal_duration * 1.2,
                     min(240.0, params.t_end))
    t = np.linspace(0.0, t_end_plot, 600)
    Ra = [meal_rate_of_appearance(tt, params) for tt in t]

    plt.figure(figsize=(10, 4.5))
    plt.plot(t, Ra, 'g-', linewidth=2, label='Ra (mg/dL/min)')
    plt.axvline(x=params.meal_time, color='r', linestyle='--', alpha=0.7,
                label=f'Meal start ({params.meal_time} min)')
    plt.axvline(x=params.meal_time + params.meal_duration, color='r',
                linestyle=':',  alpha=0.7,
                label=f'Meal end ({params.meal_time + params.meal_duration} min)')
    plt.title('Glucose rate appearance from meal')
    plt.xlabel('Time (min)')
    plt.ylabel('Ra (mg/dL/min)')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("glucose_rate_appearance_from_meal_v2.png", dpi=300)
    plt.close()

def simulate_clinical_states_v2():
    """
    Mô phỏng 3 trạng thái:
    - Normal
    - Diabetes T1DM
    - Diabetes T2DM (early, mất pha 1, pha 2 tăng + kháng insulin)
    """

    scenarios = {
        "Normal": {
            "a1": 0.8,
            "a2": 0.4,
            "tau1": 10.0,
            "tau2": 60.0,
            "c": 0.0005,
            "G0": 90,
            "I0": 9.5,
            "description": "Normal: pha 1 rõ, pha 2 vừa phải, nhạy insulin bình thường."
        },
        "Diabetes T1DM": {
            "a1": 0.0,
            "a2": 0.0,
            "tau1": 10.0,
            "tau2": 60.0,
            "c": 0.0005,
            "G0": 130,
            "I0": 5,
            "description": "Type 1: gần như không có tiết insulin nội sinh."
        },
        "Diabetes T2DM": {
            # mất pha 1, pha 2 mạnh + kháng insulin
            "a1": 0.05,
            "a2": 0.7,
            "tau1": 10.0,
            "tau2": 80.0,
            "c": 0.00025,
            "G0": 130,
            "I0": 15,
            "description": "Type 2 early: mất pha 1, pha 2 mạnh và đến muộn, kháng insulin."
        },
    }

    with open("clinical_scenarios_v2_summary.txt", "w", encoding="utf-8") as f:
        f.write("Mô phỏng các trạng thái glucose–insulin (version 2: two-phase insulin):\n\n")
        for name, cfg in scenarios.items():
            params = ModelParams()
            params.a1 = cfg["a1"]
            params.a2 = cfg["a2"]
            params.tau1 = cfg["tau1"]
            params.tau2 = cfg["tau2"]
            params.c = cfg["c"]

            G0 = cfg["G0"]
            I0 = cfg["I0"]

            f.write(f"{name}:\n")
            f.write(f"  Mô tả       : {cfg['description']}\n")
            f.write(f"  a1 (fast phase gain)  = {params.a1}\n")
            f.write(f"  a2 (slow phase gain)  = {params.a2}\n")
            f.write(f"  tau1 (min)            = {params.tau1}\n")
            f.write(f"  tau2 (min)            = {params.tau2}\n")
            f.write(f"  c (insulin sensitivity)= {params.c}\n")
            f.write(f"  G0 (initial glucose)  = {G0}\n")
            f.write(f"  I0 (initial insulin)  = {I0}\n\n")

            print(f"▶ Đang mô phỏng trạng thái: {name}")
            sol = run_simulation(params, G0=G0, I0=I0)
            plot_meal_simulation_case(sol, params, name, cfg["description"])

    print("✅ Đã mô phỏng xong các trạng thái (version 2).")
    print("  - Hình: subplot_v2_*.png")
    print("  - File mô tả: clinical_scenarios_v2_summary.txt")

# === STEP 7: MAIN EXECUTION ===
def main():
    simulate_clinical_states_v2()
    params = ModelParams()
    plot_glucose_rate_appearance(params)
    print("Saved 'glucose_rate_appearance_from_meal_v2.png'")

if __name__ == "__main__":
    main()
