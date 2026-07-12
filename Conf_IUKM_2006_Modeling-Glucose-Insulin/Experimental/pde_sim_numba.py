"""Numba JIT spatial PDE core for OhioT1DM parameter estimation.

Axis: x=0 blood/inlet, x=L (index NX-1) interstitial CGM site.
Derived from ``foward_simulation_with_meal_v2.glucose_insulin_pde``.
"""

import numpy as np

from pde_spatial_config import PDE_NX, PDE_IDX_CGM, pde_dx

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **kw):
        def _wrap(f):
            return f
        return _wrap if (len(a) == 0 or not callable(a[0])) else a[0]

NX = int(PDE_NX)
IDX_CGM = int(PDE_IDX_CGM)
G_MIN = 40.0
G_MAX = 400.0


@njit(cache=True, fastmath=True)
def _clamp_g(g):
    if g < G_MIN:
        return G_MIN
    if g > G_MAX:
        return G_MAX
    return g


@njit(cache=True, fastmath=True)
def _clamp_g_vec(G):
    for i in range(NX):
        G[i] = _clamp_g(G[i])


@njit(cache=True, fastmath=True)
def _pde_rhs(G, I, I1, I2, dG, dI, dI1, dI2,
             Ra, u, G_drive_sec, G0_inlet,
             c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
             v_G, d_G, v_I, d_I, dx):
    inv2dx = 1.0 / (2.0 * dx)
    invdx2 = 1.0 / (dx * dx)
    ge_sec = G_drive_sec - Gbas
    if ge_sec < 0.0:
        ge_sec = 0.0

    for i in range(1, NX - 1):
        Gim = G[i - 1]
        Gi = G[i]
        Gip = G[i + 1]
        d2G = (Gip - 2.0 * Gi + Gim) * invdx2
        dGx = (Gip - Gim) * inv2dx
        dG[i] = d_G * d2G - v_G * dGx - c * I[i] * Gi - mu_G * Gi + Gin

        Iim = I[i - 1]
        Ii = I[i]
        Iip = I[i + 1]
        d2I = (Iip - 2.0 * Ii + Iim) * invdx2
        dIx = (Iip - Iim) * inv2dx
        dI[i] = d_I * d2I - v_I * dIx + I1[i] + I2[i] + ki * u - mu_I * Ii

        dI1[i] = (-I1[i] + a1 * ge_sec) / tau1
        dI2[i] = (-I2[i] + a2 * ge_sec) / tau2

    d2G_0 = 2.0 * (G[1] - G[0]) * invdx2
    adv_0 = 0.0
    if Ra > 0.0 and v_G > 0.0:
        G_inlet = G0_inlet + (dx / v_G) * Ra
        dG_dx_0 = (G[0] - G_inlet) / dx
        adv_0 = -v_G * dG_dx_0
        if adv_0 < 0.0:
            adv_0 = 0.0
    dG[0] = d_G * d2G_0 + adv_0 + Gin - c * I[0] * G[0] - mu_G * G[0]

    d2I_0 = 2.0 * (I[1] - I[0]) * invdx2
    dI[0] = d_I * d2I_0 + I1[0] + I2[0] + ki * u - mu_I * I[0]
    dI1[0] = (-I1[0] + a1 * ge_sec) / tau1
    dI2[0] = (-I2[0] + a2 * ge_sec) / tau2

    im = NX - 1
    d2G_L = 2.0 * (G[im - 1] - G[im]) * invdx2
    dG[im] = d_G * d2G_L - c * I[im] * G[im] - mu_G * G[im] + Gin
    d2I_L = 2.0 * (I[im - 1] - I[im]) * invdx2
    dI[im] = d_I * d2I_L + I1[im] + I2[im] + ki * u - mu_I * I[im]
    dI1[im] = (-I1[im] + a1 * ge_sec) / tau1
    dI2[im] = (-I2[im] + a2 * ge_sec) / tau2


@njit(cache=True, fastmath=True)
def _pde_rk4_step(G, I, I1, I2, G0_inlet, Ra, u, G_drive_sec, h,
                  c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
                  v_G, d_G, v_I, d_I, dx):
    kG1 = np.empty(NX)
    kI1 = np.empty(NX)
    kI11 = np.empty(NX)
    kI21 = np.empty(NX)
    _pde_rhs(G, I, I1, I2, kG1, kI1, kI11, kI21, Ra, u, G_drive_sec, G0_inlet,
             c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
             v_G, d_G, v_I, d_I, dx)

    Gt = G + 0.5 * h * kG1
    It = I + 0.5 * h * kI1
    I1t = I1 + 0.5 * h * kI11
    I2t = I2 + 0.5 * h * kI21
    kG2 = np.empty(NX)
    kI2 = np.empty(NX)
    kI12 = np.empty(NX)
    kI22 = np.empty(NX)
    _pde_rhs(Gt, It, I1t, I2t, kG2, kI2, kI12, kI22, Ra, u, G_drive_sec, G0_inlet,
             c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
             v_G, d_G, v_I, d_I, dx)

    Gt = G + 0.5 * h * kG2
    It = I + 0.5 * h * kI2
    I1t = I1 + 0.5 * h * kI12
    I2t = I2 + 0.5 * h * kI22
    kG3 = np.empty(NX)
    kI3 = np.empty(NX)
    kI13 = np.empty(NX)
    kI23 = np.empty(NX)
    _pde_rhs(Gt, It, I1t, I2t, kG3, kI3, kI13, kI23, Ra, u, G_drive_sec, G0_inlet,
             c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
             v_G, d_G, v_I, d_I, dx)

    Gt = G + h * kG3
    It = I + h * kI3
    I1t = I1 + h * kI13
    I2t = I2 + h * kI23
    kG4 = np.empty(NX)
    kI4 = np.empty(NX)
    kI14 = np.empty(NX)
    kI24 = np.empty(NX)
    _pde_rhs(Gt, It, I1t, I2t, kG4, kI4, kI14, kI24, Ra, u, G_drive_sec, G0_inlet,
             c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
             v_G, d_G, v_I, d_I, dx)

    for i in range(NX):
        G[i] += h / 6.0 * (kG1[i] + 2.0 * kG2[i] + 2.0 * kG3[i] + kG4[i])
        I[i] += h / 6.0 * (kI1[i] + 2.0 * kI2[i] + 2.0 * kI3[i] + kI4[i])
        I1[i] += h / 6.0 * (kI11[i] + 2.0 * kI12[i] + 2.0 * kI13[i] + kI14[i])
        I2[i] += h / 6.0 * (kI21[i] + 2.0 * kI22[i] + 2.0 * kI23[i] + kI24[i])
    _clamp_g_vec(G)


@njit(cache=True, fastmath=True)
def _pde_cgm_finite(G):
    g = G[IDX_CGM]
    return np.isfinite(g) and g >= G_MIN and g <= G_MAX


@njit(cache=True, fastmath=True)
def _pde_forecast_one_window(Ra_arr, u_arr, cgm_arr, n_hist,
                             G0_inlet, I0_init,
                             c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
                             v_G, d_G, v_I, d_I, dx, dt_out):
    n = Ra_arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    G = np.full(NX, _clamp_g(G0_inlet))
    G[IDX_CGM] = _clamp_g(G0_inlet)
    I = np.full(NX, I0_init if I0_init > 0.0 else 0.0)
    I1 = np.zeros(NX)
    I2 = np.zeros(NX)

    for i in range(n_hist):
        out[i] = cgm_arr[i]

    h = dt_out
    for i in range(n - 1):
        if i == n_hist - 1:
            G[IDX_CGM] = _clamp_g(cgm_arr[n_hist - 1])

        Ra = Ra_arr[i]
        u = u_arr[i]
        if i < n_hist:
            G_drive = cgm_arr[i]
        else:
            G_drive = G[IDX_CGM]

        _pde_rk4_step(G, I, I1, I2, G0_inlet, Ra, u, G_drive, h,
                      c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
                      v_G, d_G, v_I, d_I, dx)

        if not _pde_cgm_finite(G):
            for j in range(i + 1, n):
                out[j] = np.nan
            return out

        if (i + 1) >= n_hist:
            out[i + 1] = G[IDX_CGM]

    return out


@njit(cache=True, fastmath=True)
def _batch_forecast_loss(Ra_flat, u_flat, cgm_flat, starts,
                         n_hist, n_pred,
                         c, mu_G, Gin, mu_I, ki, a1, a2,
                         tau1, tau2, Gbas, I0_init,
                         v_G, d_G, v_I, d_I, dx, dt_out, huber_delta):
    nw = starts.shape[0]
    if nw == 0:
        return 1e8
    n_win = n_hist + n_pred
    d = huber_delta
    total = 0.0
    valid = 0

    for k in range(nw):
        s = starts[k]
        Ra_w = Ra_flat[s:s + n_win]
        u_w = u_flat[s:s + n_win]
        cgm_w = cgm_flat[s:s + n_win]
        G0 = _clamp_g(cgm_w[0])
        out = _pde_forecast_one_window(
            Ra_w, u_w, cgm_w, n_hist, G0, I0_init,
            c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
            v_G, d_G, v_I, d_I, dx, dt_out)
        if not np.isfinite(out[n_win - 1]):
            total += 1e6
            continue
        loss_w = 0.0
        for j in range(n_pred):
            err = out[n_hist + j] - cgm_w[n_hist + j]
            a_ = err if err >= 0.0 else -err
            if a_ <= d:
                loss_w += 0.5 * a_ * a_
            else:
                loss_w += d * (a_ - 0.5 * d)
        total += loss_w / n_pred
        valid += 1

    if valid == 0:
        return 1e8
    return total / nw


@njit(cache=True, fastmath=True)
def _batch_forecast_mse(Ra_flat, u_flat, cgm_flat, starts,
                        n_hist, n_pred,
                        c, mu_G, Gin, mu_I, ki, a1, a2,
                        tau1, tau2, Gbas, I0_init,
                        v_G, d_G, v_I, d_I, dx, dt_out):
    nw = starts.shape[0]
    if nw == 0:
        return 1e8
    n_win = n_hist + n_pred
    total = 0.0
    valid = 0
    for k in range(nw):
        s = starts[k]
        out = _pde_forecast_one_window(
            Ra_flat[s:s + n_win], u_flat[s:s + n_win], cgm_flat[s:s + n_win],
            n_hist, _clamp_g(cgm_flat[s]), I0_init,
            c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
            v_G, d_G, v_I, d_I, dx, dt_out)
        if not np.isfinite(out[n_win - 1]):
            continue
        loss_w = 0.0
        for j in range(n_pred):
            err = out[n_hist + j] - cgm_flat[s + n_hist + j]
            loss_w += err * err
        total += loss_w / n_pred
        valid += 1
    if valid == 0:
        return 1e8
    return total / valid


@njit(cache=True, fastmath=True)
def _batch_forecast_mae(Ra_flat, u_flat, cgm_flat, starts,
                        n_hist, n_pred,
                        c, mu_G, Gin, mu_I, ki, a1, a2,
                        tau1, tau2, Gbas, I0_init,
                        v_G, d_G, v_I, d_I, dx, dt_out):
    nw = starts.shape[0]
    if nw == 0:
        return 1e8
    n_win = n_hist + n_pred
    total = 0.0
    valid = 0
    for k in range(nw):
        s = starts[k]
        out = _pde_forecast_one_window(
            Ra_flat[s:s + n_win], u_flat[s:s + n_win], cgm_flat[s:s + n_win],
            n_hist, _clamp_g(cgm_flat[s]), I0_init,
            c, mu_G, Gin, mu_I, ki, a1, a2, tau1, tau2, Gbas,
            v_G, d_G, v_I, d_I, dx, dt_out)
        if not np.isfinite(out[n_win - 1]):
            total += 1e6
            continue
        loss_w = 0.0
        for j in range(n_pred):
            err = out[n_hist + j] - cgm_flat[s + n_hist + j]
            loss_w += err if err >= 0.0 else -err
        total += loss_w / n_pred
        valid += 1
    if valid == 0:
        return 1e8
    return total / nw


def simulate_forecast_pde(Ra_arr, u_arr, cgm_arr, n_hist, params, dt_out):
    """Python wrapper returning CGM-site glucose trajectory."""
    out = _pde_forecast_one_window(
        np.ascontiguousarray(Ra_arr, dtype=np.float64),
        np.ascontiguousarray(u_arr, dtype=np.float64),
        np.ascontiguousarray(cgm_arr, dtype=np.float64),
        int(n_hist),
        _clamp_g(float(cgm_arr[0])),
        float(params.get("I0", 5.0)),
        float(params["c"]), float(params["mu_G"]),
        float(params["G_in_hepatic"]), float(params["mu_I"]),
        float(params["ki"]), float(params["a1"]), float(params["a2"]),
        float(params["tau1"]), float(params["tau2"]), float(params["G_basal"]),
        float(params["v_G"]), float(params["d_G"]),
        float(params["v_I"]), float(params["d_I"]),
        float(params["dx"]), float(dt_out),
    )
    if not np.all(np.isfinite(out)):
        return None
    return out
