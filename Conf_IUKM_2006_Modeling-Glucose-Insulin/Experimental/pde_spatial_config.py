"""
Shared spatial PDE settings for glucose-insulin forward simulation.

Axis: x=0 blood/gut inlet, x=L interstitial (CGM sensor site).
Transport delay scale ~ L / v_G  (advection-dominated).
"""

# --- Fixed domain (do not fit L with v_G, d_G simultaneously) ---
PDE_L = 15.0
PDE_NX = 11

# --- Transport defaults (fit within bounds below) ---
PDE_V_G = 0.5      # L/v_G ≈ 10 min at default
PDE_D_G = 0.0013
PDE_V_I = 0.5
PDE_D_I = 0.00018

# --- Safe bounds for inverse estimation ---
PDE_V_G_BOUNDS = (0.2, 1.0)    # delay L/v_G ∈ [5, 20] min when L=10
PDE_D_G_BOUNDS = (1e-4, 1e-2)
PDE_V_I_BOUNDS = (0.2, 1.0)
PDE_D_I_BOUNDS = (5e-5, 5e-4)

# Grid indices: CGM ↔ glucose at x = L
PDE_IDX_BLOOD = 0
PDE_IDX_CGM = PDE_NX - 1


def pde_dx(L: float = PDE_L, nx: int = PDE_NX) -> float:
    return L / (nx - 1)


def transport_delay_min(v_G: float = PDE_V_G, L: float = PDE_L) -> float:
    """Approximate advection delay (minutes) from x=0 to x=L."""
    return L / v_G if v_G > 0 else float("inf")
