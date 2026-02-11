"""
Data Loader for PINN Bergman Minimal Model

Loads individual patient data from Shanghai T1DM dataset for PINN training.
Handles:
- Excel file loading
- Timestamp normalization (minutes from start)
- RAW carb and insulin events (no preprocessing!)
- Data resampling to fixed intervals

Note: For Bergman model, absorption dynamics are learned by the model,
      NOT preprocessed with convolution kernels.
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict


def load_patient_data(
    file_path: str,
    sampling_interval: int = 15,
    glucose_input_scale: float = 1.0,
    insulin_input_scale: float = 1.0,
    max_hours: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and preprocess single patient data for PINN Bergman model training.
    
    Args:
        file_path: Path to Excel file (e.g., Shanghai_T1DM/1001_0_20210730.xlsx)
        sampling_interval: Resampling interval in minutes (default: 15)
        glucose_input_scale: Scale factor for glucose input (default: 1.0)
        insulin_input_scale: Scale factor for insulin input (default: 1.0)
        max_hours: If set, limit the returned time-series to the first `max_hours` hours
                   after resampling (useful for debugging). Set to None or <= 0 to
                   disable limiting (default: None).
    
    Returns:
        tdata: Time in minutes from start (N,)
        Gdata: Glucose values in mg/dL (N,)
        G_in_data: RAW carbohydrate events in grams (N,) - NO preprocessing!
        I_in_data: RAW insulin bolus events (N,) - NO preprocessing!
    
    Note:
        For Bergman minimal model, carb and insulin data are returned as RAW events.
        The model learns absorption dynamics internally via:
        - Meal absorption: Ra1 -> Ra compartments (tau_m parameter)
        - Insulin action: X dynamics driven by filtered bolus signal u_tilde(t) (tau_I, alpha, p2)
        DO NOT apply convolution kernels - it interferes with physics learning!
    """
    # Read Excel file
    if file_path.lower().endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)
    
    # Normalize column names
    colmap = {}
    for c in df.columns:
        low = c.lower().replace(" ", "")
        
        if any(k in low for k in ["date", "time", "timestamp"]):
            colmap[c] = "timestamp"
        elif "cgm" in low or ("glucose" in low and "input" not in low):
            colmap[c] = "glucose"
        elif "glucoseinput" in low:
            colmap[c] = "carb"
        elif "insulininput" in low:
            colmap[c] = "insulin"
    
    df = df.rename(columns=colmap)
    
    # Check required columns
    if "timestamp" not in df.columns or "glucose" not in df.columns:
        raise ValueError(f"Missing required columns in {file_path}")
    
    # Add missing columns
    if "carb" not in df.columns:
        df["carb"] = 0.0
    if "insulin" not in df.columns:
        df["insulin"] = 0.0
    
    # Process timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "glucose"])
    df = df.sort_values("timestamp")
    df = df.set_index("timestamp")
    
    # Resample to fixed interval
    freq = f"{sampling_interval}min"
    resampled = df[["glucose"]].resample(freq).mean()
    resampled["carb"] = df["carb"].resample(freq).sum()
    resampled["insulin"] = df["insulin"].resample(freq).sum()
    
    # Fill missing values
    resampled["carb"] = resampled["carb"].fillna(0.0)
    resampled["insulin"] = resampled["insulin"].fillna(0.0)
    resampled["glucose"] = resampled["glucose"].ffill(limit=2)
    resampled = resampled.dropna(subset=["glucose"])

    # Optional: limit to first N hours (debugging convenience)
    if max_hours is not None and max_hours > 0:
        max_points = int((max_hours * 60) / sampling_interval)
        if max_points > 0:
            resampled = resampled.iloc[:max_points].copy()
    
    # Get raw carb and insulin data (NO ABSORPTION KERNEL!)
    # The Bergman model handles absorption dynamics internally via:
    # - Meal absorption: Ra1 -> Ra compartments (dRa1/dt, dRa/dt with tau_m)
    # - Insulin action: X dynamics driven by filtered bolus signal u_tilde(t) (tau_I, alpha, p2)
    G_in = resampled["carb"].to_numpy(dtype=np.float32)
    I_in = resampled["insulin"].to_numpy(dtype=np.float32)
    
    # Scale glucose and insulin input
    G_in = G_in * glucose_input_scale
    I_in = I_in * insulin_input_scale
    
    # Extract arrays
    Gdata = resampled["glucose"].to_numpy(dtype=np.float32)
    
    # Time in minutes from start
    timestamps = resampled.index
    tdata = (timestamps - timestamps[0]).total_seconds().to_numpy() / 60.0
    tdata = tdata.astype(np.float32)
    
    return tdata, Gdata, G_in, I_in


def normalize_data(
    tdata: np.ndarray,
    Gdata: np.ndarray,
    G_in_data: np.ndarray,
    I_in_data: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Normalize data for PINN training (optional - improves convergence).
    
    Args:
        tdata: Time in minutes (N,)
        Gdata: Glucose in mg/dL (N,)
        G_in_data: Glucose input rate (N,)
        I_in_data: Insulin input rate (N,) - optional
    
    Returns:
        tdata_norm: Time in minutes (UNCHANGED; not normalized)
        Gdata_norm: Normalized glucose [0, 1]
        G_in_norm: Normalized glucose input [0, 1]
        I_in_norm: Normalized insulin input [0, 1]
        norm_params: Dictionary with normalization parameters for denormalization
    """
    # Time is NOT normalized (keep physical units, especially for sliding windows).
    t_min, t_max = tdata.min(), tdata.max()
    tdata_norm = tdata
    
    # Glucose normalization
    G_min, G_max = Gdata.min(), Gdata.max()
    Gdata_norm = (Gdata - G_min) / (G_max - G_min + 1e-8)
    
    # Glucose input normalization
    G_in_min, G_in_max = G_in_data.min(), G_in_data.max()
    if G_in_max > G_in_min:
        G_in_norm = (G_in_data - G_in_min) / (G_in_max - G_in_min)
    else:
        G_in_norm = G_in_data  # No carb input
    
    # Insulin input normalization
    if I_in_data is not None:
        I_in_min, I_in_max = I_in_data.min(), I_in_data.max()
        if I_in_max > I_in_min:
            I_in_norm = (I_in_data - I_in_min) / (I_in_max - I_in_min)
        else:
            I_in_norm = I_in_data  # No insulin input
    else:
        I_in_min, I_in_max = 0.0, 0.0
        I_in_norm = np.zeros_like(tdata)
    
    norm_params = {
        't_min': t_min, 't_max': t_max,
        'G_min': G_min, 'G_max': G_max,
        'G_in_min': G_in_min, 'G_in_max': G_in_max,
        'I_in_min': I_in_min, 'I_in_max': I_in_max,
    }
    
    return tdata_norm, Gdata_norm, G_in_norm, I_in_norm, norm_params


def denormalize_glucose(G_norm: np.ndarray, norm_params: dict) -> np.ndarray:
    """Denormalize glucose values."""
    return G_norm * (norm_params['G_max'] - norm_params['G_min']) + norm_params['G_min']


def denormalize_insulin(I_norm: np.ndarray, norm_params: dict) -> np.ndarray:
    """Denormalize insulin input values (I_in)."""
    return I_norm * (norm_params['I_in_max'] - norm_params['I_in_min']) + norm_params['I_in_min']


def denormalize_time(t_norm: np.ndarray, norm_params: dict) -> np.ndarray:
    """Denormalize time values."""
    return t_norm * (norm_params['t_max'] - norm_params['t_min']) + norm_params['t_min']





def load_fasting_plasma_glucose_map(summary_xlsx_path: str) -> Dict[str, float]:
    """
    Load fasting plasma glucose (mg/dL) from Shanghai_T1DM_Summary.xlsx.

    Returns a dict mapping patient_id (string) -> fasting plasma glucose (float).
    """
    df = pd.read_excel(summary_xlsx_path)

    # Find columns robustly (exact column names in dataset:
    # "Patient Number" and "Fasting Plasma Glucose (mg/dl)")
    def _norm_col(c: str) -> str:
        return str(c).strip().lower().replace(" ", "")

    cols = {_norm_col(c): c for c in df.columns}
    patient_col = cols.get("patientnumber")
    fpg_col = cols.get("fastingplasmaglucose(mg/dl)")

    if patient_col is None or fpg_col is None:
        raise ValueError(
            f"Missing required columns in summary file: {summary_xlsx_path}. "
            f"Expected 'Patient Number' and 'Fasting Plasma Glucose (mg/dl)'."
        )

    tmp = df[[patient_col, fpg_col]].copy()
    tmp = tmp.dropna(subset=[patient_col, fpg_col])

    tmp[patient_col] = tmp[patient_col].astype(str).str.strip()
    tmp[fpg_col] = pd.to_numeric(tmp[fpg_col], errors="coerce")
    tmp = tmp.dropna(subset=[fpg_col])

    # last occurrence wins if duplicates exist
    return dict(zip(tmp[patient_col].tolist(), tmp[fpg_col].astype(float).tolist()))


# =============================================================================
# Sliding Window Functions for Meta-Learning
# =============================================================================

def create_sliding_windows(
    tdata: np.ndarray,
    Gdata: np.ndarray,
    CHO_data: np.ndarray,
    I_data: np.ndarray,
    window_size_hours: float = 4.0,
    stride_hours: float = 1.0,
    sampling_interval: int = 15,
) -> list:
    """
    Create sliding windows from patient data.
    
    Args:
        tdata: Time array (minutes from start)
        Gdata: Glucose measurements (mg/dL)
        CHO_data: Carbohydrate inputs (grams)
        I_data: Insulin inputs (μU)
        window_size_hours: Window duration in hours (default: 4.0)
        stride_hours: Stride between windows in hours (default: 1.0)
        sampling_interval: Sampling interval in minutes (default: 15)
    
    Returns:
        List of window dicts with normalized time starting from 0
    """
    window_size_min = window_size_hours * 60
    stride_min = stride_hours * 60
    
    window_samples = int(window_size_min / sampling_interval)
    stride_samples = int(stride_min / sampling_interval)
    
    windows = []
    idx = 0
    
    while idx + window_samples <= len(tdata):
        end_idx = idx + window_samples
        
        # Extract window data
        window_tdata = tdata[idx:end_idx].copy()
        window_tdata = window_tdata - window_tdata[0]  # Normalize to start from 0
        
        window = {
            'tdata': window_tdata,
            'Gdata': Gdata[idx:end_idx],
            'CHO_data': CHO_data[idx:end_idx],
            'I_data': I_data[idx:end_idx] if I_data is not None else None,
            'start_idx': idx,
            'end_idx': end_idx,
            'window_id': len(windows)
        }
        
        windows.append(window)
        idx += stride_samples
    
    return windows


def load_patient_with_windows(
    file_path: str,
    sampling_interval: int = 15,
    window_size_hours: float = 4.0,
    stride_hours: float = 1.0,
) -> dict:
    """
    Load patient data and create sliding windows.
    
    Returns:
        Dict with:
        - 'subject_id': str (e.g., '1004')
        - 'file_id': str (full filename e.g., '1004_0_20210730')
        - 'full_data': full time series
        - 'windows': list of window dicts
        - 'n_windows': number of windows
    """
    # Load full data
    tdata, Gdata, CHO_data, I_data = load_patient_data(
        file_path, sampling_interval=sampling_interval
    )
    
    # Create windows
    windows = create_sliding_windows(
        tdata, Gdata, CHO_data, I_data,
        window_size_hours=window_size_hours,
        stride_hours=stride_hours,
        sampling_interval=sampling_interval
    )
    
    # Extract IDs
    filename = os.path.splitext(os.path.basename(file_path))[0]
    subject_id = filename.split('_')[0]  # '1004_0_20210730' -> '1004'
    
    return {
        'subject_id': subject_id,
        'file_id': filename,
        'file_path': file_path,
        'full_data': {
            'tdata': tdata,
            'Gdata': Gdata,
            'CHO_data': CHO_data,
            'I_data': I_data
        },
        'windows': windows,
        'n_windows': len(windows)
    }


def load_split_with_windows(
    data_dir: str,
    split: str = 'train',
    window_size_hours: float = 4.0,
    stride_hours: float = 1.0,
    sampling_interval: int = 15
) -> list:
    """
    Load all files for a given split with sliding windows.
    
    Args:
        data_dir: Path to Shanghai_T1DM folder
        split: 'train', 'val', or 'test'
        window_size_hours: Window duration
        stride_hours: Window stride
        sampling_interval: Sampling interval
    
    Returns:
        List of patient data dicts with windows
    """
    from utils.subject_split import get_split_files
    
    splits = get_split_files(data_dir)
    file_list = splits[split]
    
    print(f"\nLoading {split.upper()} split: {len(file_list)} files")
    
    all_data = []
    for file_path in file_list:
        try:
            patient_data = load_patient_with_windows(
                file_path,
                sampling_interval=sampling_interval,
                window_size_hours=window_size_hours,
                stride_hours=stride_hours
            )
            all_data.append(patient_data)
            print(f"  [OK] {patient_data['file_id']}: "
                  f"{patient_data['n_windows']} windows")
        except Exception as e:
            print(f"  [FAIL] {os.path.basename(file_path)}: {e}")
    
    # Summary statistics
    total_windows = sum(p['n_windows'] for p in all_data)
    print(f"\n{split.upper()} split loaded:")
    print(f"  Files: {len(all_data)}")
    print(f"  Total windows: {total_windows}")
    
    return all_data