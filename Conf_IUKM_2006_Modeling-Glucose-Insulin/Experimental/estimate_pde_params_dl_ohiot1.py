#!/usr/bin/env python3
"""
Estimate parameters of the 1D spatial glucose-insulin PDE
(`foward_simulation_with_meal_v2.py`) from OhioT1DM data using a
DEEP LEARNING estimator instead of per-patient L-BFGS-B.

Same overall flow as `estimate_pde_params_ohiot1.py`, but PERSONALIZED --
one independently-trained network PER PATIENT (mirrors `fit_patient` being
called once per patient in the L-BFGS-B script):
  1) Parse train/test XML -> 5-min time series (CGM, exogenous insulin, carb)
  2) Build Ra(t) from meal events via a Gaussian absorption kernel
  3) Fit PDE parameters (metabolic + transport v_G, d_G, v_I, d_I) -- but here,
     for EACH patient independently, a GRU encoder + MLP head is trained from
     scratch on that patient's own sliding forecast windows, swapping the
     L-BFGS-B optimizer for Adam + a bounded neural reparametrization of the
     12 PDE parameters. 12 patients -> 12 independently-trained networks
     (no weight sharing across patients).
  4) Evaluate on test data: MAE / RMSE / MAPE at the CGM site
  5) Plot and export summary CSV

Steps 1, 2, 4 and 5 are reused unchanged from `estimate_pde_params_ohiot1.py`
(imported directly) so behaviour there is identical. Only step 3 (fitting) is
replaced.

Persisted outputs (under --out_dir); the first two are written per patient:
  - gru_mlp_model_<pid>.pt   : that patient's GRU+MLP weights + architecture
                               (see `save_checkpoint`/`load_checkpoint`)
  - patient_params.json     : {patient_id: {PDE param dict}} predicted by
                               each patient's own trained network
  - param_estimation_summary_dl.csv : per-patient params + test metrics

Pass --eval_only to skip training entirely and reload each patient's saved
gru_mlp_model_<pid>.pt (from --out_dir) for inference + evaluation + plotting.

Why a custom autograd bridge is needed
---------------------------------------
The PDE forward simulator (`pde_sim_numba._batch_forecast_loss`) is a numba
JIT kernel and is not differentiable via PyTorch autograd. To still train the
GRU+MLP with gradient descent against the *exact* physics loss used by the
original script, `_PDEForecastLossFn` wraps that kernel in a
`torch.autograd.Function` whose backward pass estimates
d(loss)/d(params) with central finite differences (12 parameters -> 24
extra numba evaluations per training step). Everything upstream of the
parameter vector (GRU, MLP, bounded log-sigmoid transform) is ordinary
differentiable torch code, so gradients flow into the network normally.
"""

import os
import glob
import json
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pde_spatial_config import PDE_L, PDE_NX, PDE_IDX_CGM, transport_delay_min, PDE_V_G
from pde_sim_numba import _batch_forecast_loss, _batch_forecast_mae, _batch_forecast_mse

from estimate_pde_params_ohiot1 import (
    parse_xml, build_timeseries, evaluate_patient, plot_patient,
    PARAM_NAMES, PARAM_BOUNDS, DT_MIN, TAU1, TAU2, G_BASAL, PDE_DX,
)

try:
    from numba import njit as _numba_probe  # noqa: F401
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

# --- Encoder input normalization (fixed scales; not fit per patient) ---
CGM_MEAN     = 140.0
CGM_STD      = 50.0
INSULIN_SCALE = 2.0     # IU per 5-min step
RA_SCALE      = 2.0     # mg/dL/min
MEAL_SCALE    = 60.0    # grams
BOLUS_SCALE   = 5.0     # IU
N_FEATURES    = 5


# -------------------------------------------------------------------
# 1) GRU + MLP -> bounded PDE parameter vector
# -------------------------------------------------------------------
class ParamHead(nn.Module):
    """Maps an unbounded feature vector to physical, bounded PDE params.

    Uses the same log-space bounds as the L-BFGS-B fit
    (`PARAM_BOUNDS`), transformed via sigmoid so the output always lies
    within [lo, hi] regardless of raw network output.
    """

    def __init__(self, in_dim: int, param_names: List[str], bounds: Dict[str, Tuple[float, float]]):
        super().__init__()
        self.param_names = list(param_names)
        log_lo = torch.tensor([np.log(bounds[k][0]) for k in param_names], dtype=torch.float32)
        log_hi = torch.tensor([np.log(bounds[k][1]) for k in param_names], dtype=torch.float32)
        self.register_buffer("log_lo", log_lo)
        self.register_buffer("log_hi", log_hi)
        self.linear = nn.Linear(in_dim, len(param_names))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frac = torch.sigmoid(self.linear(x))
        log_theta = self.log_lo + frac * (self.log_hi - self.log_lo)
        return torch.exp(log_theta)


class GRUParamPredictor(nn.Module):
    """GRU encoder over a patient's own time series -> MLP -> PDE params."""

    def __init__(self, n_features: int = N_FEATURES, hidden_size: int = 32,
                num_layers: int = 1, mlp_hidden: int = 32, dropout: float = 0.0,
                param_names: List[str] = PARAM_NAMES,
                bounds: Dict[str, Tuple[float, float]] = PARAM_BOUNDS):
        super().__init__()
        self.gru = nn.GRU(input_size=n_features, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden), nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden), nn.ReLU(),
        )
        self.head = ParamHead(mlp_hidden, param_names, bounds)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """`seq`: (1, T, n_features) -> (n_params,) bounded physical params."""
        _, h_n = self.gru(seq)
        feat = self.mlp(h_n[-1])
        return self.head(feat).squeeze(0)


# -------------------------------------------------------------------
# 2) Autograd bridge to the numba PDE forecast loss (finite-diff backward)
# -------------------------------------------------------------------
class _PDEForecastLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params: torch.Tensor, Ra_flat: np.ndarray, u_flat: np.ndarray,
                cgm_flat: np.ndarray, starts: np.ndarray, n_hist: int, n_pred: int,
                dx: float, dt: float, huber_delta: float, fd_rel_eps: float,
                lo: np.ndarray, hi: np.ndarray):
        p = params.detach().cpu().numpy().astype(np.float64)

        def _loss(vals):
            return float(_batch_forecast_loss(
                Ra_flat, u_flat, cgm_flat, starts, n_hist, n_pred,
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6],
                TAU1, TAU2, G_BASAL, vals[7],
                vals[8], vals[9], vals[10], vals[11], dx, dt, huber_delta))

        base = _loss(p)
        grad = np.zeros_like(p)
        for i in range(p.shape[0]):
            step = max(fd_rel_eps * abs(p[i]), 1e-8)
            p_plus, p_minus = p.copy(), p.copy()
            p_plus[i] = min(p[i] + step, hi[i])
            p_minus[i] = max(p[i] - step, lo[i])
            denom = p_plus[i] - p_minus[i]
            if denom <= 0:
                continue
            grad[i] = (_loss(p_plus) - _loss(p_minus)) / denom

        ctx.grad_np = grad
        ctx.out_dtype = params.dtype
        ctx.out_device = params.device
        return torch.tensor(base, dtype=params.dtype, device=params.device)

    @staticmethod
    def backward(ctx, grad_output):
        grad = torch.as_tensor(ctx.grad_np, dtype=ctx.out_dtype, device=ctx.out_device)
        return (grad_output * grad,) + (None,) * 12


# -------------------------------------------------------------------
# 3) Per-patient feature sequence + training windows
# -------------------------------------------------------------------
def build_feature_sequence(df: pd.DataFrame, max_len: int = 2000) -> torch.Tensor:
    """Normalized (1, T, N_FEATURES) tensor fed to the GRU encoder.

    Uniformly subsamples to `max_len` points (if longer) so the encoder sees
    the whole patient history without the sequence becoming unbounded.
    """
    n = len(df)
    if n > max_len:
        idx = np.linspace(0, n - 1, max_len).astype(int)
        df = df.iloc[idx]
    feats = np.stack([
        (df["cgm"].to_numpy(dtype=np.float64) - CGM_MEAN) / CGM_STD,
        df["insulin"].to_numpy(dtype=np.float64) / INSULIN_SCALE,
        df["Ra"].to_numpy(dtype=np.float64) / RA_SCALE,
        df["meal_g"].to_numpy(dtype=np.float64) / MEAL_SCALE,
        df["bolus_dose"].to_numpy(dtype=np.float64) / BOLUS_SCALE,
    ], axis=1)
    return torch.tensor(feats, dtype=torch.float32).unsqueeze(0)


def build_training_windows(df: pd.DataFrame, history_hours: float,
                           prediction_hours: float, stride_hours: float
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Sliding forecast windows for the training loss.

    Mirrors the window-construction logic in
    `estimate_pde_params_ohiot1.fit_patient`, decoupled from the optimizer.
    """
    n_hist = int(history_hours * 60 / DT_MIN) + 1
    n_pred = int(prediction_hours * 60 / DT_MIN)
    n_win = n_hist + n_pred
    n_stride = max(1, int(stride_hours * 60 / DT_MIN))

    Ra_flat = np.ascontiguousarray(df["Ra"].to_numpy(dtype=np.float64))
    u_flat = np.ascontiguousarray(df["insulin"].to_numpy(dtype=np.float64) / DT_MIN)
    cgm_flat = np.ascontiguousarray(df["cgm"].to_numpy(dtype=np.float64))

    N = len(df)
    if N >= n_win:
        starts = np.arange(0, N - n_win + 1, n_stride, dtype=np.int64)
    else:
        starts = np.zeros(0, dtype=np.int64)
    if starts.size == 0:
        starts = np.zeros(1, dtype=np.int64)
        n_hist_eff = max(1, N // 2)
        n_pred_eff = max(1, N - n_hist_eff)
    else:
        n_hist_eff, n_pred_eff = n_hist, n_pred
    return Ra_flat, u_flat, cgm_flat, starts, n_hist_eff, n_pred_eff


def params_vec_to_dict(params_vec: np.ndarray) -> Dict:
    p = {k: float(params_vec[i]) for i, k in enumerate(PARAM_NAMES)}
    p.update({"tau1": TAU1, "tau2": TAU2, "G_basal": G_BASAL,
              "L": PDE_L, "nx": PDE_NX, "dx": PDE_DX})
    return p


# -------------------------------------------------------------------
# 3b) Checkpoint save/load (architecture + weights, for --eval_only reuse)
# -------------------------------------------------------------------
def save_checkpoint(path: str, model: "GRUParamPredictor", hidden_size: int,
                    num_layers: int, mlp_hidden: int) -> None:
    """Persist weights *and* the architecture/normalization needed to
    reconstruct the model later, so `--eval_only` can reload it without
    retraining."""
    torch.save({
        "state_dict": model.state_dict(),
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "mlp_hidden": mlp_hidden,
        "n_features": N_FEATURES,
        "param_names": PARAM_NAMES,
        "norm": {
            "CGM_MEAN": CGM_MEAN, "CGM_STD": CGM_STD,
            "INSULIN_SCALE": INSULIN_SCALE, "RA_SCALE": RA_SCALE,
            "MEAL_SCALE": MEAL_SCALE, "BOLUS_SCALE": BOLUS_SCALE,
        },
    }, path)


def load_checkpoint(path: str, device: torch.device) -> "GRUParamPredictor":
    """Rebuild a `GRUParamPredictor` with the exact architecture used at
    train time, then load its trained weights."""
    ckpt = torch.load(path, map_location=device)
    model = GRUParamPredictor(
        n_features=ckpt.get("n_features", N_FEATURES),
        hidden_size=ckpt["hidden_size"],
        num_layers=ckpt["num_layers"],
        mlp_hidden=ckpt["mlp_hidden"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


# -------------------------------------------------------------------
# 4) Personalized training: ONE GRU+MLP trained from scratch PER PATIENT
# -------------------------------------------------------------------
def train_one_patient(pdata: Dict, model: GRUParamPredictor,
                      optimizer: torch.optim.Optimizer, epochs: int,
                      huber_delta: float, fd_rel_eps: float,
                      device: torch.device) -> List[float]:
    """Train `model` on a SINGLE patient's own sliding forecast windows.

    The GRU only ever sees this one patient's history (the same fixed input
    every epoch); each epoch is one Adam step against the same PDE forecast
    loss the L-BFGS-B fit uses, via the finite-difference autograd bridge.
    """
    lo = np.array([PARAM_BOUNDS[k][0] for k in PARAM_NAMES], dtype=np.float64)
    hi = np.array([PARAM_BOUNDS[k][1] for k in PARAM_NAMES], dtype=np.float64)
    dt = float(DT_MIN)
    seq = pdata["seq_tensor"].to(device)
    Ra_flat, u_flat, cgm_flat, starts, n_hist, n_pred = pdata["windows"]

    model.train()
    losses = []
    for _epoch in range(1, epochs + 1):
        params = model(seq)
        loss = _PDEForecastLossFn.apply(
            params, Ra_flat, u_flat, cgm_flat, starts, n_hist, n_pred,
            PDE_DX, dt, huber_delta, fd_rel_eps, lo, hi)
        if not torch.isfinite(loss):
            losses.append(float("inf"))
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def train_patient_with_restarts(pdata: Dict, epochs: int, n_restarts: int,
                                lr: float, hidden_size: int, num_layers: int,
                                mlp_hidden: int, huber_delta: float,
                                fd_rel_eps: float, device: torch.device,
                                seed_base: int, verbose: bool = True
                               ) -> Tuple[GRUParamPredictor, float]:
    """Multi-start personalized training, mirroring the multi-start L-BFGS-B
    in `estimate_pde_params_ohiot1.fit_patient`: train `n_restarts` freshly
    initialized networks on this patient only, keep the one with the lowest
    final training loss."""
    best_model, best_loss = None, float("inf")
    for r in range(max(1, n_restarts)):
        torch.manual_seed(seed_base + r)
        model = GRUParamPredictor(hidden_size=hidden_size, num_layers=num_layers,
                                  mlp_hidden=mlp_hidden).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = train_one_patient(pdata, model, optimizer, epochs,
                                   huber_delta, fd_rel_eps, device)
        final_loss = losses[-1] if losses else float("inf")
        if verbose:
            print(f"    restart {r + 1}/{n_restarts}  final_loss={final_loss:.4f}")
        if final_loss < best_loss:
            best_model, best_loss = model, final_loss
    return best_model, best_loss


@torch.no_grad()
def predict_patient_params(model: GRUParamPredictor, seq_tensor: torch.Tensor,
                           device: torch.device) -> Dict:
    model.eval()
    vec = model(seq_tensor.to(device)).cpu().numpy().astype(np.float64)
    return params_vec_to_dict(vec)


def final_train_metric(params: Dict, windows, loss_type: str) -> Tuple[float, str]:
    """Report the same train_mae / train_mse summary as the L-BFGS-B script,
    evaluated on the final NN-predicted params for that patient."""
    Ra_flat, u_flat, cgm_flat, starts, n_hist, n_pred = windows
    dt = float(DT_MIN)
    args = (Ra_flat, u_flat, cgm_flat, starts, n_hist, n_pred,
            params["c"], params["mu_G"], params["G_in_hepatic"], params["mu_I"],
            params["ki"], params["a1"], params["a2"],
            TAU1, TAU2, G_BASAL, params["I0"],
            params["v_G"], params["d_G"], params["v_I"], params["d_I"], PDE_DX, dt)
    if loss_type == "mae":
        return float(_batch_forecast_mae(*args)), "train_mae"
    return float(_batch_forecast_mse(*args)), "train_mse"


# -------------------------------------------------------------------
# 5) Per-patient evaluation + plotting (reuses original script's flow)
# -------------------------------------------------------------------
def process_patient_result(pid: str, params: Dict, te_df: pd.DataFrame,
                           out_dir: str, cfg: Dict, train_metric: float,
                           train_metric_key: str) -> Optional[Dict]:
    maes, _preds, _trues, _stamps, n_div, n_skip, _rmses, _mapes, \
        errs_h30, errs_h60, sqerrs_h30, sqerrs_h60 = evaluate_patient(
            params, te_df,
            history_hours=cfg["history_hours"],
            prediction_hours=cfg["prediction_hours"],
            stride_hours=cfg["stride_hours"],
            require_event_in_history=cfg["require_event"],
        )
    if not maes:
        return {"patient": pid, "error": f"no valid windows (div={n_div} skip={n_skip})"}

    mae_30    = float(np.mean(errs_h30)) if errs_h30 else float("nan")
    mae_60    = float(np.mean(errs_h60)) if errs_h60 else float("nan")
    rmse_30   = float(np.sqrt(np.mean(sqerrs_h30))) if sqerrs_h30 else float("nan")
    rmse_60   = float(np.sqrt(np.mean(sqerrs_h60))) if sqerrs_h60 else float("nan")

    plot_patient(pid, params, te_df, out_dir,
                history_hours=cfg["plot_history_hours"],
                prediction_hours=cfg["plot_prediction_hours"])

    row = {"patient": pid, train_metric_key: train_metric,
          "test_MAE_30min": mae_30, "test_MAE_60min": mae_60,
          "test_RMSE_30min": rmse_30, "test_RMSE_60min": rmse_60,
          "n_windows": len(maes), "n_skipped": n_skip, "n_diverged": n_div,
          **{k: params[k] for k in PARAM_NAMES}}
    return row


# -------------------------------------------------------------------
# 6) MAIN
# -------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Estimate spatial PDE params on ALL OhioT1DM patients using "
                    "a PERSONALIZED GRU+MLP deep-learning estimator (one network "
                    "trained per patient) instead of L-BFGS-B."
    )
    parser.add_argument("--data_dir", default=os.path.join(here, "OhioT1DM"))
    parser.add_argument("--out_dir",  default=os.path.join(here, "results",
                                                           "pde_param_estimation_dl"))
    parser.add_argument("--history_hours",    type=float, default=1.0)
    parser.add_argument("--prediction_hours", type=float, default=1.0)
    parser.add_argument("--stride_hours",     type=float, default=1.0)
    parser.add_argument("--plot_history_hours",    type=float, default=1.0)
    parser.add_argument("--plot_prediction_hours", type=float, default=1.0)
    parser.add_argument("--all_windows", action="store_true",
                        help="if set, evaluate MAE on ALL test windows (default: "
                             "only windows with a meal/bolus event in history)")
    parser.add_argument("--train_stride_hours", type=float, default=0.5,
                        help="sliding stride for training windows (hours)")
    parser.add_argument("--loss", choices=["mae", "huber"], default="huber",
                        help="training loss on forecast windows")
    parser.add_argument("--huber_delta", type=float, default=15.0)
    parser.add_argument("--fd_rel_eps", type=float, default=0.05,
                        help="relative step for finite-difference gradient "
                             "of the PDE loss w.r.t. predicted params")
    parser.add_argument("--hidden_size", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--mlp_hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60,
                        help="Adam steps per patient (each step reuses that "
                             "patient's own fixed windows, like L-BFGS-B iterations)")
    parser.add_argument("--n_restarts", type=int, default=1,
                        help="independently-initialized training restarts PER "
                             "PATIENT, keeping the lowest final-loss network "
                             "(mirrors L-BFGS-B multi-start; default 1 for speed "
                             "since each restart re-pays the finite-diff gradient cost)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq_max_len", type=int, default=2000,
                        help="max sequence length fed to the GRU (downsampled if longer)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patients", nargs="*", default=None,
                        help="optional subset; default = ALL patients in data_dir")
    parser.add_argument("--eval_only", action="store_true",
                        help="skip training; load each patient's saved "
                             "<out_dir>/gru_mlp_model_<pid>.pt and only run "
                             "inference + evaluation + plotting")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    train_files = sorted(glob.glob(os.path.join(args.data_dir, "train", "*.xml")))
    test_files  = sorted(glob.glob(os.path.join(args.data_dir, "test",  "*.xml")))
    if not train_files or not test_files:
        raise RuntimeError(f"No XML files found under {args.data_dir}")

    def pid_of(path):
        return os.path.basename(path).split("-")[0]

    test_map = {pid_of(p): p for p in test_files}

    print(f"\nEstimating PDE parameters via a PERSONALIZED GRU+MLP per patient "
          f"on OhioT1DM patients")
    print(f"  grid   : L={PDE_L:g}, nx={PDE_NX}, dx={PDE_DX:.4g}, CGM index={PDE_IDX_CGM}")
    print(f"  delay  : L/v_G ~ {transport_delay_min():.1f} min at default v_G={PDE_V_G:g}")
    print(f"  numba JIT: {'ENABLED' if _HAS_NUMBA else 'disabled (install numba for speed)'}")
    print(f"  device   : {device}")
    print(f"  model  : GRU(hidden={args.hidden_size}, layers={args.num_layers}) "
          f"-> MLP(hidden={args.mlp_hidden}) -> {len(PARAM_NAMES)} bounded params "
          f"(one such network trained PER patient)")
    print(f"  train  : {args.epochs} epochs/restart, {args.n_restarts} restart(s)/patient, "
          f"lr={args.lr:g}, loss={args.loss}, fd_rel_eps={args.fd_rel_eps:g}")
    print(f"  windows: train {args.history_hours:g}h hist + {args.prediction_hours:g}h pred, "
          f"stride {args.train_stride_hours:g}h\n")

    # ---- Load + prepare each patient's data (sequence + training windows) ----
    patients: List[Dict] = []
    test_dfs: Dict[str, pd.DataFrame] = {}
    for tr_path in train_files:
        pid = pid_of(tr_path)
        if args.patients and pid not in args.patients:
            continue
        te_path = test_map.get(pid)
        if te_path is None:
            print(f"[{pid}] no matching test file, skip")
            continue
        try:
            tr_df = build_timeseries(parse_xml(tr_path))
            te_df = build_timeseries(parse_xml(te_path))
        except Exception as e:
            print(f"[{pid}] parse error: {e}")
            continue
        if tr_df is None or te_df is None or len(tr_df) < 24 or len(te_df) < 24:
            print(f"[{pid}] not enough data, skip")
            continue

        seq_tensor = build_feature_sequence(tr_df, max_len=args.seq_max_len)
        windows = build_training_windows(
            tr_df, args.history_hours, args.prediction_hours, args.train_stride_hours)
        patients.append({"pid": pid, "seq_tensor": seq_tensor, "windows": windows})
        test_dfs[pid] = te_df

    if not patients:
        print("No patient successfully loaded.")
        return

    # ---- Per-patient: train (or load) a personalized GRU+MLP, then evaluate/plot ----
    train_col = "train_mae" if args.loss == "mae" else "train_mse"
    cfg = dict(
        history_hours       = args.history_hours,
        prediction_hours    = args.prediction_hours,
        stride_hours        = args.stride_hours,
        plot_history_hours  = args.plot_history_hours,
        plot_prediction_hours = args.plot_prediction_hours,
        require_event       = not args.all_windows,
    )

    header = (f"{'PID':<6}{train_col:>12}{'MAE@30':>8}{'MAE@60':>8}"
              f"{'RMSE@30':>9}{'RMSE@60':>9}"
              f"{'#win':>6}{'#skip':>7}{'#div':>6}")
    print(header)
    print("-" * len(header))

    summary_rows = []
    patient_params: Dict[str, Dict] = {}
    for pdata in patients:
        pid = pdata["pid"]
        ckpt_path = os.path.join(args.out_dir, f"gru_mlp_model_{pid}.pt")

        if args.eval_only:
            if not os.path.isfile(ckpt_path):
                print(f"[{pid}] --eval_only set but no checkpoint at {ckpt_path}, skip")
                continue
            model = load_checkpoint(ckpt_path, device)
        else:
            print(f"[{pid}] training personalized network...")
            model, _best_loss = train_patient_with_restarts(
                pdata, epochs=args.epochs, n_restarts=args.n_restarts, lr=args.lr,
                hidden_size=args.hidden_size, num_layers=args.num_layers,
                mlp_hidden=args.mlp_hidden, huber_delta=args.huber_delta,
                fd_rel_eps=args.fd_rel_eps, device=device, seed_base=args.seed)
            save_checkpoint(ckpt_path, model, args.hidden_size, args.num_layers, args.mlp_hidden)

        params = predict_patient_params(model, pdata["seq_tensor"], device)
        patient_params[pid] = params
        train_metric, train_metric_key = final_train_metric(params, pdata["windows"], args.loss)
        row = process_patient_result(pid, params, test_dfs[pid], args.out_dir, cfg,
                                     train_metric, train_metric_key)
        if row is None:
            continue
        if "error" in row:
            print(f"[{row['patient']}] {row['error']}")
            continue
        summary_rows.append(row)
        print(f"{row['patient']:<6}{row[train_col]:12.2f}"
              f"{row['test_MAE_30min']:8.2f}{row['test_MAE_60min']:8.2f}"
              f"{row['test_RMSE_30min']:9.2f}{row['test_RMSE_60min']:9.2f}"
              f"{row['n_windows']:6d}{row['n_skipped']:7d}{row['n_diverged']:6d}")

    params_json_path = os.path.join(args.out_dir, "patient_params.json")
    with open(params_json_path, "w") as f:
        json.dump(patient_params, f, indent=2)
    print(f"Per-patient params saved: {params_json_path}")

    if summary_rows:
        df = pd.DataFrame(summary_rows).sort_values("patient")
        csv_path = os.path.join(args.out_dir, "param_estimation_summary_dl.csv")
        df.to_csv(csv_path, index=False)
        print("-" * len(header))
        print(f"Mean over patients: "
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
