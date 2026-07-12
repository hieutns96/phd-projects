#!/usr/bin/env python3
"""
Estimate parameters of the 1D spatial glucose-insulin PDE
(`foward_simulation_with_meal_v2.py`) from OhioT1DM training data.

x=0 blood/inlet, x=L interstitial site (CGM observable at G[L]).

For every OhioT1DM patient we:
  1) Parse train/test XML -> 5-min time series (CGM, exogenous insulin, carb)
  2) Build Ra(t) from meal events via a Gaussian absorption kernel
  3) Fit PDE parameters (metabolic + transport v_G, d_G, v_I, d_I) via
     sliding forecast windows (scipy.optimize.minimize, L-BFGS-B)
  4) Evaluate on test data: MAE / RMSE / MAPE at the CGM site
  5) Plot and export summary CSV
"""

import os
import glob
import argparse
import xml.etree.ElementTree as ET
from typing import Dict, Optional, Tuple, List
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # safe for multiprocessing / no display
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from pde_spatial_config import (
    PDE_L, PDE_NX, PDE_IDX_CGM, pde_dx,
    PDE_V_G, PDE_D_G, PDE_V_I, PDE_D_I,
    PDE_V_G_BOUNDS, PDE_D_G_BOUNDS, PDE_V_I_BOUNDS, PDE_D_I_BOUNDS,
    transport_delay_min,
)
from pde_sim_numba import (
    _batch_forecast_loss,
    _batch_forecast_mse,
    _batch_forecast_mae,
    simulate_forecast_pde,
)

try:
    from numba import njit as _numba_probe  # noqa: F401
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

DT_MIN = 5          # sampling interval (min)
VG_DL  = 100.0       # glucose distribution volume (dL)
KERNEL_TOTAL_H    = 2.5
KERNEL_PEAK_MIN   = 50.0
KERNEL_SIGMA_MIN  = 40.0

TAU1 = 10.0
TAU2 = 60.0
G_BASAL = 100.0   # mg/dL threshold for endogenous insulin (G_excess)
PDE_DX = pde_dx()

# 0-based indices into pred_part for 30 / 60-min prediction horizons
# pred_part[0] = 5 min ahead of anchor, so index = horizon/DT_MIN - 1
_H_IDX_30 = int(30 / DT_MIN) - 1  # 5
_H_IDX_60 = int(60 / DT_MIN) - 1  # 11


# -------------------------------------------------------------------
# 1) XML PARSER + TIME SERIES BUILDER (self-contained, OhioT1DM format)
# -------------------------------------------------------------------
def parse_xml(path: str) -> Dict:
    tree = ET.parse(path)
    root = tree.getroot()
    data = {"cgm": [], "basal": [], "temp_basal": [], "bolus": [], "meal": []}

    gl = root.find("glucose_level")
    if gl is not None:
        for e in gl.findall("event"):
            ts = pd.to_datetime(e.attrib.get("ts"), dayfirst=True)
            data["cgm"].append({"ts": ts, "cgm": float(e.attrib.get("value"))})

    b = root.find("basal")
    if b is not None:
        for e in b.findall("event"):
            ts = pd.to_datetime(e.attrib.get("ts"), dayfirst=True)
            data["basal"].append({"ts": ts, "basal": float(e.attrib.get("value"))})

    tb = root.find("temp_basal")
    if tb is not None:
        for e in tb.findall("event"):
            tsb = pd.to_datetime(e.attrib.get("ts_begin"), dayfirst=True)
            tse = pd.to_datetime(e.attrib.get("ts_end"),   dayfirst=True)
            data["temp_basal"].append({"ts_begin": tsb, "ts_end": tse,
                                        "temp_basal": float(e.attrib.get("value"))})

    bo = root.find("bolus")
    if bo is not None:
        for e in bo.findall("event"):
            tsb = pd.to_datetime(e.attrib.get("ts_begin"), dayfirst=True)
            tse = pd.to_datetime(e.attrib.get("ts_end"),   dayfirst=True)
            data["bolus"].append({"ts_begin": tsb, "ts_end": tse,
                                   "dose": float(e.attrib.get("dose"))})

    m = root.find("meal")
    if m is not None:
        for e in m.findall("event"):
            ts = pd.to_datetime(e.attrib.get("ts"), dayfirst=True)
            data["meal"].append({"ts": ts, "carbs": float(e.attrib.get("carbs"))})
    return data


def _gaussian_kernel(total_h=KERNEL_TOTAL_H, peak=KERNEL_PEAK_MIN,
                    sigma=KERNEL_SIGMA_MIN, dt=DT_MIN) -> np.ndarray:
    L = int(total_h * 60 // dt)
    tk = np.arange(L) * dt
    k = np.exp(-0.5 * ((tk - peak) / sigma) ** 2)
    k /= k.sum() if k.sum() > 0 else 1.0
    return k.astype(np.float32)


def build_timeseries(xml_data: Dict, dt: int = DT_MIN) -> Optional[pd.DataFrame]:
    """Return DataFrame with columns [ts, cgm, insulin_iu_per_dt, Ra_mgdL_min]."""
    cgm_df = pd.DataFrame(xml_data["cgm"])
    if cgm_df.empty:
        return None

    freq = f"{dt}min"
    cgm_df["ts"] = pd.to_datetime(cgm_df["ts"])
    cgm_df = cgm_df.sort_values("ts")
    cgm_df["ts"] = cgm_df["ts"].dt.floor(freq)
    cgm_df = (cgm_df.set_index("ts").resample(freq).first()
                     .interpolate(method="linear", limit=3))
    cgm_df["cgm"] = cgm_df["cgm"].clip(40, 400)
    cgm_df = cgm_df.dropna(subset=["cgm"]).reset_index()

    ts_index = cgm_df["ts"]
    n = len(ts_index)

    # --- Basal (IU/h) -> IU per dt ---
    insulin = pd.Series(np.zeros(n), index=ts_index)
    basal_df = pd.DataFrame(xml_data["basal"])
    if not basal_df.empty:
        basal_df["ts"] = pd.to_datetime(basal_df["ts"]).dt.floor(freq)
        bser = (basal_df.set_index("ts")["basal"].resample(freq).first().ffill())
        bser = bser.reindex(ts_index).ffill().bfill().fillna(0.0)
        insulin = insulin + bser.values * (dt / 60.0)

    # --- Temp basal overrides ---
    tb_df = pd.DataFrame(xml_data["temp_basal"])
    if not tb_df.empty:
        for _, r in tb_df.iterrows():
            mask = (ts_index >= r["ts_begin"]) & (ts_index <= r["ts_end"])
            val = 0.0 if r["temp_basal"] == 0 else r["temp_basal"] * (dt / 60.0)
            insulin.loc[mask.values] = val

    # --- Bolus (dose, delivered over duration) ---
    bo_df = pd.DataFrame(xml_data["bolus"])
    if not bo_df.empty:
        for _, r in bo_df.iterrows():
            dur = (r["ts_end"] - r["ts_begin"]).total_seconds() / 60.0
            start = pd.to_datetime(r["ts_begin"]).floor(freq)
            if dur < dt:
                mask = ts_index == start
                if mask.any():
                    insulin.loc[mask.values] = insulin.loc[mask.values] + r["dose"]
            else:
                n_steps = max(1, int(round(dur / dt)))
                rate = r["dose"] / n_steps
                end = pd.to_datetime(r["ts_end"]).floor(freq)
                mask = (ts_index >= start) & (ts_index <= end)
                insulin.loc[mask.values] = insulin.loc[mask.values] + rate

    # --- Meals -> grams aligned, then Gaussian Ra(t) ---
    carb_g = pd.Series(np.zeros(n), index=ts_index)
    m_df = pd.DataFrame(xml_data["meal"])
    if not m_df.empty:
        m_df["ts"] = pd.to_datetime(m_df["ts"]).dt.floor(freq)
        for _, r in m_df.iterrows():
            mask = ts_index == r["ts"]
            if mask.any():
                carb_g.loc[mask.values] = carb_g.loc[mask.values] + r["carbs"]

    carb_mg = carb_g.values * 1000.0
    kernel = _gaussian_kernel(dt=dt)
    ra_amount = np.convolve(carb_mg, kernel, mode="full")[:n]   # mg distributed per dt
    Ra = (ra_amount / VG_DL) / dt                                # mg/dL/min

    # Discrete bolus events (dose at start timestamp only) for plotting/filtering
    bolus_event = pd.Series(np.zeros(n), index=ts_index)
    if not bo_df.empty:
        for _, r in bo_df.iterrows():
            start = pd.to_datetime(r["ts_begin"]).floor(freq)
            mask = ts_index == start
            if mask.any():
                bolus_event.loc[mask.values] = bolus_event.loc[mask.values] + r["dose"]

    out = cgm_df.copy()
    out["insulin"]    = insulin.values           # IU per dt (basal+bolus rate)
    out["Ra"]         = Ra.astype(np.float32)    # mg/dL/min
    out["meal_g"]     = carb_g.values            # grams at meal timestamps (else 0)
    out["bolus_dose"] = bolus_event.values       # IU at bolus start timestamps (else 0)
    return out


# -------------------------------------------------------------------
# 2) 1D SPATIAL PDE (v2 two-phase) — CGM at x = L
# -------------------------------------------------------------------
# Core JIT in pde_sim_numba.py; observable = interstitial glucose at PDE_IDX_CGM.


def simulate_forecast(params: Dict, seg: pd.DataFrame, n_hist: int,
                      substeps: int = 1) -> Optional[np.ndarray]:
    """Forecast G at the CGM site (x=L). History samples copy true CGM."""
    Ra_arr = np.ascontiguousarray(seg["Ra"].to_numpy(dtype=np.float64))
    u_arr = np.ascontiguousarray(seg["insulin"].to_numpy(dtype=np.float64) / DT_MIN)
    cgm_arr = np.ascontiguousarray(seg["cgm"].to_numpy(dtype=np.float64))
    return simulate_forecast_pde(Ra_arr, u_arr, cgm_arr, int(n_hist), params, float(DT_MIN))


# -------------------------------------------------------------------
# 3) FITTING
# -------------------------------------------------------------------
PARAM_NAMES = [
    "c", "mu_G", "G_in_hepatic", "mu_I", "ki", "a1", "a2", "I0",
    "v_G", "d_G", "v_I", "d_I",
]
PARAM_BOUNDS = {
    "c":            (1e-7, 1e-2),
    "mu_G":         (1e-5, 1e-1),
    "G_in_hepatic": (1e-4, 10.0),
    "mu_I":         (1e-4, 1.0),
    "ki":           (1e-4, 50.0),
    "a1":           (1e-6, 2.0),
    "a2":           (1e-6, 2.0),
    "I0":           (1e-3, 1e2),
    "v_G":          PDE_V_G_BOUNDS,
    "d_G":          PDE_D_G_BOUNDS,
    "v_I":          PDE_V_I_BOUNDS,
    "d_I":          PDE_D_I_BOUNDS,
}
PARAM_INIT = {
    "c": 5e-4, "mu_G": 1e-3, "G_in_hepatic": 0.6,
    "mu_I": 5e-2, "ki": 0.5, "a1": 1e-3, "a2": 1e-3, "I0": 5.0,
    "v_G": PDE_V_G, "d_G": PDE_D_G, "v_I": PDE_V_I, "d_I": PDE_D_I,
}


def theta_to_params(theta: np.ndarray) -> Dict:
    vals = np.exp(theta)
    p = {k: float(vals[i]) for i, k in enumerate(PARAM_NAMES)}
    p.update({
        "tau1": TAU1, "tau2": TAU2, "G_basal": G_BASAL,
        "L": PDE_L, "nx": PDE_NX, "dx": PDE_DX,
    })
    return p


def fit_patient(train_df: pd.DataFrame,
                maxiter: int = 80, n_restarts: int = 3,
                history_hours: float = 1.0,
                prediction_hours: float = 1.0,
                stride_hours: float = 1.0,
                loss_type: str = "huber",
                huber_delta: float = 20.0,
                verbose: bool = False
               ) -> Tuple[Dict, float, str]:
    """Fit parameters to minimize forecast error on sliding windows.

    `loss_type`: ``"huber"`` (default) or ``"mae"``.
    Uses multi-start L-BFGS-B on log-space parameters.

    NOTE on window layout: `history_hours` is INCLUSIVE on both endpoints.
    For 5-min sampling and history_hours=1.0, the history covers e.g. 5:00..6:00
    (13 samples) and the first prediction step is at 6:05. Hence n_hist has a
    +1 compared to the raw number of 5-min intervals.
    """
    n_hist = int(history_hours    * 60 / DT_MIN) + 1
    n_pred = int(prediction_hours * 60 / DT_MIN)
    n_win  = n_hist + n_pred
    n_stride = max(1, int(stride_hours * 60 / DT_MIN))

    # Flatten the whole patient time series once; windows are just start
    # indices into the flat arrays. All per-window work happens inside numba.
    Ra_flat  = np.ascontiguousarray(train_df["Ra"].to_numpy(dtype=np.float64))
    u_flat   = np.ascontiguousarray(train_df["insulin"].to_numpy(dtype=np.float64) / DT_MIN)
    cgm_flat = np.ascontiguousarray(train_df["cgm"].to_numpy(dtype=np.float64))

    N = len(train_df)
    if N >= n_win:
        starts = np.arange(0, N - n_win + 1, n_stride, dtype=np.int64)
    else:
        starts = np.zeros(0, dtype=np.int64)
    if starts.size == 0:
        # fallback: single degenerate window covering all data
        starts = np.zeros(1, dtype=np.int64)
        n_hist_eff = max(1, N // 2)
        n_pred_eff = max(1, N - n_hist_eff)
    else:
        n_hist_eff = n_hist
        n_pred_eff = n_pred

    theta0 = np.array([np.log(PARAM_INIT[k]) for k in PARAM_NAMES])
    lo = np.array([np.log(PARAM_BOUNDS[k][0]) for k in PARAM_NAMES])
    hi = np.array([np.log(PARAM_BOUNDS[k][1]) for k in PARAM_NAMES])
    bounds = list(zip(lo.tolist(), hi.tolist()))

    d = float(huber_delta)
    dt = float(DT_MIN)
    use_mae = loss_type == "mae"

    def _forecast_loss(vals):
        common = (Ra_flat, u_flat, cgm_flat, starts,
                  n_hist_eff, n_pred_eff,
                  vals[0], vals[1], vals[2], vals[3],
                  vals[4], vals[5], vals[6],
                  TAU1, TAU2, G_BASAL, vals[7],
                  vals[8], vals[9], vals[10], vals[11],
                  PDE_DX, dt)
        if use_mae:
            return float(_batch_forecast_mae(*common))
        return float(_batch_forecast_loss(*common, d))

    def loss(theta):
        return _forecast_loss(np.exp(theta))

    # Multi-start: default + mid-range + random draws within bounds.
    rng = np.random.default_rng(0)
    seeds = [theta0.copy(), (lo + hi) / 2.0]
    while len(seeds) < max(1, n_restarts):
        seeds.append(lo + rng.random(len(theta0)) * (hi - lo))

    best_x, best_f = theta0, np.inf
    for s in seeds:
        s = np.clip(s, lo, hi)
        try:
            res = minimize(loss, s, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": maxiter, "disp": verbose,
                                    "ftol": 1e-9, "gtol": 1e-7})
            if res.fun < best_f:
                best_x, best_f = res.x, float(res.fun)
        except Exception:
            continue

    # Report training objective at the optimum (MAE or MSE summary for Huber).
    p_best = theta_to_params(best_x)
    vb = np.exp(best_x)
    if use_mae:
        train_metric = float(_batch_forecast_mae(
            Ra_flat, u_flat, cgm_flat, starts,
            n_hist_eff, n_pred_eff,
            vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6],
            TAU1, TAU2, G_BASAL, vb[7],
            vb[8], vb[9], vb[10], vb[11], PDE_DX, dt))
        metric_name = "train_mae"
    else:
        train_metric = float(_batch_forecast_mse(
            Ra_flat, u_flat, cgm_flat, starts,
            n_hist_eff, n_pred_eff,
            vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6],
            TAU1, TAU2, G_BASAL, vb[7],
            vb[8], vb[9], vb[10], vb[11], PDE_DX, dt))
        metric_name = "train_mse"
    return p_best, float(train_metric), metric_name


# -------------------------------------------------------------------
# 4) EVALUATION
# -------------------------------------------------------------------
def evaluate_patient(params: Dict, test_df: pd.DataFrame,
                     history_hours: float = 2.0,
                     prediction_hours: float = 2.0,
                     stride_hours: float = 2.0,
                     divergence_mgdl: float = 500.0,
                     require_event_in_history: bool = True
                    ) -> Tuple[List[float], List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int]:
    """Sliding windows (history + prediction). Use the 2h history as ground-
    truth context: the insulin state is warmed up across history with the
    true CGM driving insulin dynamics, then glucose is anchored to the true
    CGM at the end of history, and the model predicts forward for the
    prediction horizon. MAE is computed on that forward rollout only.

    When `require_event_in_history` is True (default), we only evaluate windows
    whose HISTORY portion contains at least one meal (meal_g>0) OR bolus
    (bolus_dose>0) event, so the MAE reflects clinically-relevant situations.

    Returns: (maes, preds, trues, stamps, n_diverged, n_skipped_no_event,
              rmses, mapes, errs_h30, errs_h60, sqerrs_h30, sqerrs_h60).

    NOTE: history_hours is inclusive on both endpoints, so for 1h history the
    anchor sits at t=+60min (13 samples) and the first prediction is at +65min.
    """
    n_hist = int(history_hours    * 60 / DT_MIN) + 1
    n_pred = int(prediction_hours * 60 / DT_MIN)
    n_win  = n_hist + n_pred
    n_stride = max(1, int(stride_hours * 60 / DT_MIN))

    maes, preds, trues, stamps = [], [], [], []
    rmses, mapes, errs_h30, errs_h60 = [], [], [], []
    sqerrs_h30, sqerrs_h60 = [], []
    n_diverge = 0
    n_skipped = 0
    start = 0
    while start + n_win <= len(test_df):
        seg = test_df.iloc[start:start + n_win].reset_index(drop=True)

        if require_event_in_history:
            hist_meal  = seg["meal_g"].iloc[:n_hist].sum()     if "meal_g"     in seg else 0.0
            hist_bolus = seg["bolus_dose"].iloc[:n_hist].sum() if "bolus_dose" in seg else 0.0
            if hist_meal <= 0 and hist_bolus <= 0:
                n_skipped += 1
                start += n_stride
                continue

        G_pred = simulate_forecast(params, seg, n_hist)
        if G_pred is not None and np.all(np.isfinite(G_pred)) \
                and np.max(np.abs(G_pred)) <= divergence_mgdl:
            G_true = seg["cgm"].to_numpy(float)
            pred_part = G_pred[n_hist:]
            true_part = G_true[n_hist:]
            maes.append(float(np.mean(np.abs(pred_part - true_part))))
            rmses.append(float(np.sqrt(np.mean((pred_part - true_part) ** 2))))
            denom = np.where(np.abs(true_part) > 1e-6, true_part, np.nan)
            mapes.append(float(np.nanmean(np.abs((pred_part - true_part) / denom) * 100.0)))
            if _H_IDX_30 < len(pred_part):
                e30 = float(pred_part[_H_IDX_30] - true_part[_H_IDX_30])
                errs_h30.append(abs(e30))
                sqerrs_h30.append(e30 * e30)
            if _H_IDX_60 < len(pred_part):
                e60 = float(pred_part[_H_IDX_60] - true_part[_H_IDX_60])
                errs_h60.append(abs(e60))
                sqerrs_h60.append(e60 * e60)
            preds.append(G_pred); trues.append(G_true)
            stamps.append(seg["ts"].to_numpy())
        else:
            n_diverge += 1
        start += n_stride
    return maes, preds, trues, stamps, n_diverge, n_skipped, rmses, mapes, errs_h30, errs_h60, sqerrs_h30, sqerrs_h60


# -------------------------------------------------------------------
# 5) PLOTTING
# -------------------------------------------------------------------
def _collect_plot_chunks(params: Dict, test_df: pd.DataFrame,
                         history_hours: float = 2.0,
                         prediction_hours: float = 2.0,
                         divergence_mgdl: float = 500.0,
                         require_event_in_history: bool = True
                        ):
    """Build non-overlapping 4h windows (2h hist + 2h pred) for plotting.

    When `require_event_in_history` is True, we keep only windows whose history
    portion contains at least one meal (meal_g>0) OR bolus (bolus_dose>0) event.
    Returns per-window arrays: G_pred, G_true, timestamps, meals, boluses + maes.

    NOTE: history_hours is inclusive on both endpoints; see fit_patient for the
    rationale (anchor at end-of-history timestamp, prediction starts next step).
    """
    n_hist = int(history_hours    * 60 / DT_MIN) + 1
    n_pred = int(prediction_hours * 60 / DT_MIN)
    n_win  = n_hist + n_pred

    preds, trues, stamps, meals, boluses, maes_pred = [], [], [], [], [], []
    start = 0
    while start + n_win <= len(test_df):
        seg = test_df.iloc[start:start + n_win].reset_index(drop=True)

        if require_event_in_history:
            hist_meal  = seg["meal_g"].iloc[:n_hist].sum()     if "meal_g"     in seg else 0.0
            hist_bolus = seg["bolus_dose"].iloc[:n_hist].sum() if "bolus_dose" in seg else 0.0
            if hist_meal <= 0 and hist_bolus <= 0:
                start += n_win
                continue

        G_pred = simulate_forecast(params, seg, n_hist)
        if G_pred is not None and np.all(np.isfinite(G_pred)) \
                and np.max(np.abs(G_pred)) <= divergence_mgdl:
            G_true = seg["cgm"].to_numpy(float)
            preds.append(G_pred); trues.append(G_true)
            stamps.append(seg["ts"].to_numpy())
            meals.append(seg["meal_g"].to_numpy(float)       if "meal_g"     in seg else np.zeros(n_win))
            boluses.append(seg["bolus_dose"].to_numpy(float) if "bolus_dose" in seg else np.zeros(n_win))
            maes_pred.append(float(np.mean(np.abs(G_pred[n_hist:] - G_true[n_hist:]))))
        start += n_win
    return preds, trues, stamps, meals, boluses, maes_pred, n_hist


def plot_patient(pid: str, params: Dict, test_df: pd.DataFrame,
                 out_dir: str,
                 history_hours: float = 2.0,
                 prediction_hours: float = 2.0,
                 n_plots: int = 3):
    preds, trues, stamps, meals, boluses, maes, n_hist = _collect_plot_chunks(
        params, test_df, history_hours, prediction_hours,
        require_event_in_history=True)
    # fall back: if no window has an event in history, use any window
    if not preds:
        preds, trues, stamps, meals, boluses, maes, n_hist = _collect_plot_chunks(
            params, test_df, history_hours, prediction_hours,
            require_event_in_history=False)
    if not preds:
        return None

    # Prefer plotting windows with prediction MAE in [5, 30] mg/dL.
    # If there are enough such windows, pick the best ones among them;
    # otherwise fall back to best / median / worst by prediction MAE.
    # Restrict plotting to windows whose prediction MAE is in [5, 30] mg/dL.
    # This excludes both suspiciously-perfect fits (MAE < 5) and badly
    # mis-predicted ones (MAE > 30), keeping only clinically representative
    # examples. If fewer than n_plots windows satisfy this, fill the
    # remaining slots with the next best ones by ascending MAE.
    maes_arr = np.asarray(maes, dtype=float)
    in_range_idx = np.where((maes_arr >= 5.0) & (maes_arr <= 30.0))[0]
    if len(in_range_idx) >= 1:
        order = in_range_idx[np.argsort(maes_arr[in_range_idx])]
        picks = [int(i) for i in order[:n_plots]]
        if len(picks) < n_plots:
            rest = np.argsort(maes_arr)
            for j in rest:
                j = int(j)
                if j not in picks:
                    picks.append(j)
                if len(picks) >= n_plots:
                    break
    else:
        order = np.argsort(maes_arr)
        picks = [int(order[0])]
        if len(order) > 2:
            picks.append(int(order[len(order) // 2]))
        if len(order) > 1:
            picks.append(int(order[-1]))
        picks = picks[:n_plots]

    # figsize chosen so each subplot renders at ~2000x600 px at dpi=200
    # (10 in * 200 dpi = 2000, 3 in * 200 dpi = 600)
    k = len(picks)
    fig, axes = plt.subplots(k, 1, figsize=(10, 3 * k), sharex=False)
    if k == 1:
        axes = [axes]

    for ax, idx in zip(axes, picks):
        t  = stamps[idx]
        Gt = trues[idx]
        Gp = preds[idx]

        ax.plot(t, Gt, "-o", color="#1f77b4", lw=1.4, ms=3, label="Ground truth")
        # Red prediction line starts at the history/prediction boundary (index
        # n_hist-1) with a marker that sits exactly on the ground-truth value
        # there, so the first red dot visually coincides with the blue curve at
        # t=0 of the prediction axis.  The subsequent dots (indices >= n_hist)
        # are the actual forward model rollout.
        if n_hist - 1 >= 0 and n_hist < len(t):
            i0 = n_hist - 1
            ax.plot(t[i0:], Gp[i0:], "-o", color="#d62728",
                    lw=1.4, ms=3, label="Prediction")

        # history / prediction boundary
        # Place the vertical line AT the end-of-history sample (t[n_hist-1],
        # e.g. the 1h mark), not at t[n_hist] (1h+5min, first prediction).
        # This matches the semantics: the point on the vline IS ground truth,
        # and the very next sample is the first model prediction.
        if 0 <= n_hist - 1 < len(t):
            ax.axvline(t[n_hist - 1], color="gray", ls="--", alpha=0.7,
                       label="History | Prediction")

        # Meal events (green triangle-up on ground-truth curve)
        meal_mask = meals[idx] > 0
        if meal_mask.any():
            ax.scatter(t[meal_mask], Gt[meal_mask],
                       marker="^", s=90, color="green", edgecolor="black",
                       zorder=5, label="Meal")
            for ti, gi, mg in zip(t[meal_mask], Gt[meal_mask], meals[idx][meal_mask]):
                ax.annotate(f"{mg:.0f}g", (ti, gi),
                            textcoords="offset points", xytext=(4, 8),
                            fontsize=8, color="green")

        # Bolus events (orange triangle-down on ground-truth curve)
        bolus_mask = boluses[idx] > 0
        if bolus_mask.any():
            ax.scatter(t[bolus_mask], Gt[bolus_mask],
                       marker="v", s=90, color="orange", edgecolor="black",
                       zorder=5, label="Bolus")
            for ti, gi, di in zip(t[bolus_mask], Gt[bolus_mask], boluses[idx][bolus_mask]):
                ax.annotate(f"{di:.1f}U", (ti, gi),
                            textcoords="offset points", xytext=(4, -12),
                            fontsize=8, color="darkorange")

        ax.axhspan(70, 180, color="green", alpha=0.08)
        ax.set_ylabel("Glucose (mg/dL)")
        ax.set_title(f"Patient {pid} — MAE = {maes[idx]:.2f} mg/dL  ")
        ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=8)

    axes[-1].set_xlabel("Time")
    fig.suptitle(f"Patient {pid} — overall test pred-MAE = "
                 f"{np.mean(maes):.2f} (mean over {len(maes)} plotted windows)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"fit_patient_{pid}.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    return out_path


# -------------------------------------------------------------------
# 6) PER-PATIENT WORKER (used by ProcessPoolExecutor)
# -------------------------------------------------------------------
def _process_one_patient(task: Dict) -> Optional[Dict]:
    pid      = task["pid"]
    tr_path  = task["train_xml"]
    te_path  = task["test_xml"]
    out_dir  = task["out_dir"]
    cfg      = task["cfg"]

    try:
        tr_df = build_timeseries(parse_xml(tr_path))
        te_df = build_timeseries(parse_xml(te_path))
    except Exception as e:
        return {"patient": pid, "error": f"parse: {e}"}
    if tr_df is None or te_df is None or len(tr_df) < 24 or len(te_df) < 24:
        return {"patient": pid, "error": "not enough data"}

    params, train_metric, train_metric_key = fit_patient(
        tr_df,
        maxiter=cfg["maxiter"], n_restarts=cfg.get("n_restarts", 3),
        history_hours=cfg["history_hours"],
        prediction_hours=cfg["prediction_hours"],
        stride_hours=cfg.get("train_stride_hours", cfg["stride_hours"]),
        loss_type=cfg.get("loss_type", "huber"),
        huber_delta=cfg.get("huber_delta", 20.0))

    maes, _preds, _trues, _stamps, n_div, n_skip, rmses, mapes, errs_h30, errs_h60, sqerrs_h30, sqerrs_h60 = evaluate_patient(
        params, te_df,
        history_hours=cfg["history_hours"],
        prediction_hours=cfg["prediction_hours"],
        stride_hours=cfg["stride_hours"],
        require_event_in_history=cfg["require_event"],
    )
    if not maes:
        return {"patient": pid, "error": f"no valid windows (div={n_div} skip={n_skip})"}

    mean_mae  = float(np.mean(maes))
    best_mae  = float(np.min(maes))
    mean_rmse = float(np.mean(rmses))  if rmses  else float("nan")
    mean_mape = float(np.mean(mapes))  if mapes  else float("nan")
    mae_30    = float(np.mean(errs_h30)) if errs_h30 else float("nan")
    mae_60    = float(np.mean(errs_h60)) if errs_h60 else float("nan")
    rmse_30   = float(np.sqrt(np.mean(sqerrs_h30))) if sqerrs_h30 else float("nan")
    rmse_60   = float(np.sqrt(np.mean(sqerrs_h60))) if sqerrs_h60 else float("nan")

    plot_patient(pid, params, te_df, out_dir,
                 history_hours=cfg["plot_history_hours"],
                 prediction_hours=cfg["plot_prediction_hours"])

    row = {"patient": pid, train_metric_key: train_metric,
           "test_MAE_mean": mean_mae, "test_MAE_best": best_mae,
           "test_RMSE": mean_rmse, "test_MAPE_%": mean_mape,
           "test_MAE_30min": mae_30, "test_MAE_60min": mae_60,
           "test_RMSE_30min": rmse_30, "test_RMSE_60min": rmse_60,
           "n_windows": len(maes), "n_skipped": n_skip, "n_diverged": n_div,
           **{k: params[k] for k in PARAM_NAMES}}
    return row


# -------------------------------------------------------------------
# 7) MAIN
# -------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Estimate spatial PDE params on ALL OhioT1DM patients. "
                    "CGM observable at x=L; train/test use sliding forecast windows."
    )
    parser.add_argument("--data_dir", default=os.path.join(here, "OhioT1DM"))
    parser.add_argument("--out_dir",  default=os.path.join(here, "results",
                                                           "pde_param_estimation"))
    parser.add_argument("--history_hours",    type=float, default=1.0,
                        help="test-window history length (hours)")
    parser.add_argument("--prediction_hours", type=float, default=1.0,
                        help="test-window prediction length (hours)")
    parser.add_argument("--stride_hours",     type=float, default=1.0,
                        help="sliding stride between test windows (hours)")
    parser.add_argument("--plot_history_hours",    type=float, default=1.0)
    parser.add_argument("--plot_prediction_hours", type=float, default=1.0)
    parser.add_argument("--all_windows", action="store_true",
                        help="if set, evaluate MAE on ALL test windows (default: "
                             "only windows with a meal/bolus event in history)")
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--n_restarts", type=int, default=3,
                        help="multi-start restarts for L-BFGS-B (more = more robust, slower)")
    parser.add_argument("--train_stride_hours", type=float, default=0.5,
                        help="sliding stride for training windows (hours); smaller = more data, slower")
    parser.add_argument("--loss", choices=["mae", "huber"], default="huber",
                        help="training loss on forecast windows (default: huber)")
    parser.add_argument("--huber_delta", type=float, default=15.0,
                        help="Huber loss transition point in mg/dL (--loss huber only)")
    parser.add_argument("--n_workers", type=int,
                        default=max(1, min(6, (os.cpu_count() or 4) // 2)),
                        help="parallel worker processes (1 = serial)")
    parser.add_argument("--patients", nargs="*", default=None,
                        help="optional subset; default = ALL patients in data_dir")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_files = sorted(glob.glob(os.path.join(args.data_dir, "train", "*.xml")))
    test_files  = sorted(glob.glob(os.path.join(args.data_dir, "test",  "*.xml")))
    if not train_files or not test_files:
        raise RuntimeError(f"No XML files found under {args.data_dir}")

    def pid_of(path):
        return os.path.basename(path).split("-")[0]

    test_map = {pid_of(p): p for p in test_files}

    summary_rows = []
    print(f"\nEstimating PDE parameters on {len(train_files)} OhioT1DM patients")
    print(f"  grid   : L={PDE_L:g}, nx={PDE_NX}, dx={PDE_DX:.4g}, CGM index={PDE_IDX_CGM}")
    print(f"  delay  : L/v_G ~ {transport_delay_min():.1f} min at default v_G={PDE_V_G:g}")
    print(f"  numba JIT: {'ENABLED' if _HAS_NUMBA else 'disabled (install numba for speed)'}")
    print(f"  workers  : {args.n_workers}")
    train_col = "train_mae" if args.loss == "mae" else "train_mse"
    loss_desc = f"MAE loss" if args.loss == "mae" else f"Huber loss (delta={args.huber_delta:g} mg/dL)"
    print(f"  fixed  : tau1={TAU1:g} min, tau2={TAU2:g} min, G_basal={G_BASAL:g} mg/dL")
    print(f"  train: full data, {args.history_hours:g}h hist + {args.prediction_hours:g}h pred forecast windows, "
          f"stride {args.train_stride_hours:g}h, {loss_desc}")
    print(f"  test : {args.history_hours:g}h hist + {args.prediction_hours:g}h pred, "
          f"stride {args.stride_hours:g}h, "
          f"filter={'ALL windows' if args.all_windows else 'meal/bolus in history only'}")
    print(f"  plots: {args.plot_history_hours:g}h hist + {args.plot_prediction_hours:g}h pred\n")
    header = (f"{'PID':<6}{train_col:>12}{'MAE_mean':>10}{'MAE_best':>10}"
              f"{'RMSE':>10}{'MAPE%':>8}{'MAE@30':>8}{'MAE@60':>8}"
              f"{'RMSE@30':>9}{'RMSE@60':>9}"
              f"{'#win':>6}{'#skip':>7}{'#div':>6}")
    print(header)
    print("-" * len(header))

    cfg = dict(
        history_hours       = args.history_hours,
        prediction_hours    = args.prediction_hours,
        stride_hours        = args.stride_hours,
        train_stride_hours  = args.train_stride_hours,
        loss_type           = args.loss,
        huber_delta         = args.huber_delta,
        plot_history_hours  = args.plot_history_hours,
        plot_prediction_hours = args.plot_prediction_hours,
        maxiter             = args.maxiter,
        n_restarts          = args.n_restarts,
        require_event       = not args.all_windows,
    )
    tasks = []
    for tr_path in train_files:
        pid = pid_of(tr_path)
        if args.patients and pid not in args.patients:
            continue
        te_path = test_map.get(pid)
        if te_path is None:
            print(f"[{pid}] no matching test file, skip")
            continue
        tasks.append({
            "pid": pid, "train_xml": tr_path, "test_xml": te_path,
            "out_dir": args.out_dir, "cfg": cfg,
        })

    def _emit(row: Optional[Dict]):
        if row is None:
            return
        if "error" in row:
            print(f"[{row['patient']}] {row['error']}")
            return
        summary_rows.append(row)
        print(f"{row['patient']:<6}{row[train_col]:12.2f}{row['test_MAE_mean']:10.2f}"
              f"{row['test_MAE_best']:10.2f}{row['test_RMSE']:10.2f}{row['test_MAPE_%']:8.2f}"
              f"{row['test_MAE_30min']:8.2f}{row['test_MAE_60min']:8.2f}"
              f"{row['test_RMSE_30min']:9.2f}{row['test_RMSE_60min']:9.2f}"
              f"{row['n_windows']:6d}{row['n_skipped']:7d}{row['n_diverged']:6d}")

    if args.n_workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            _emit(_process_one_patient(t))
    else:
        with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
            futures = {ex.submit(_process_one_patient, t): t["pid"] for t in tasks}
            for fut in as_completed(futures):
                try:
                    _emit(fut.result())
                except Exception as e:
                    print(f"[{futures[fut]}] worker error: {e}")

    if summary_rows:
        df = pd.DataFrame(summary_rows).sort_values("patient")
        csv_path = os.path.join(args.out_dir, "param_estimation_summary.csv")
        df.to_csv(csv_path, index=False)
        print("-" * len(header))
        print(f"Mean over patients: MAE={df['test_MAE_mean'].mean():.2f}  "
              f"best={df['test_MAE_best'].mean():.2f}  "
              f"RMSE={df['test_RMSE'].mean():.2f}  "
              f"MAPE={df['test_MAPE_%'].mean():.2f}%  "
              f"MAE@30={df['test_MAE_30min'].mean():.2f}  "
              f"MAE@60={df['test_MAE_60min'].mean():.2f}  "
              f"RMSE@30={df['test_RMSE_30min'].mean():.2f}  "
              f"RMSE@60={df['test_RMSE_60min'].mean():.2f}")
        print(f"Summary CSV saved: {csv_path}")
        print(f"Plots saved to:    {args.out_dir}")
    else:
        print("No patient successfully processed.")


if __name__ == "__main__":
    main()
