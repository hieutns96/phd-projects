"""
ShanghaiT1DM Dataset Loader (FINAL, FIXED VERSION)

Hỗ trợ dữ liệu dạng:
    Date, CGM (mg/dL), GlucoseInput, InsulinInput

Bao gồm:
- Load nhiều bệnh nhân
- Chuẩn hóa tên cột
- Resample về sampling_interval
- Tạo sliding windows (glucose, carb, insulin)
- Subject-wise split 10–2–4 (16 bệnh nhân)
"""

import os
import glob
import random
from typing import List
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler


# =============================================================================
# 1. IOB (Insulin on Board) Calculation
# =============================================================================
def calculate_iob(insulin_events: np.ndarray, sampling_interval: int = 15, tau_hours: float = 5.0) -> np.ndarray:
    """
    Calculate Insulin on Board (IOB) from insulin events.
    
    Args:
        insulin_events: Array of total insulin (bolus + basal) at each time point
        sampling_interval: Time interval in minutes (default: 15)
        tau_hours: Insulin action time constant in hours (default: 5 for Regular insulin)
    
    Returns:
        IOB values at each time point
    """
    n = len(insulin_events)
    iob = np.zeros(n, dtype=np.float32)
    dt_hours = sampling_interval / 60.0  # Convert minutes to hours
    
    # For each insulin event, calculate its decay contribution
    for i in range(n):
        if insulin_events[i] > 0:  # Only process non-zero insulin
            # Calculate decay over time (exponential decay)
            for j in range(i, n):
                time_elapsed_hours = (j - i) * dt_hours
                decay_factor = np.exp(-time_elapsed_hours / tau_hours)
                iob[j] += insulin_events[i] * decay_factor
    
    return iob


# =============================================================================
# 2. Exponential kernel for absorption modeling
# =============================================================================
def make_exp_kernel(hours: float = 4.0, tau_hours: float = 2.0, dt_min: int = 15) -> np.ndarray:
    """
    Create exponential decay kernel for carb/insulin absorption modeling.
    
    Args:
        hours: Total kernel duration in hours (4h for full tail)
        tau_hours: Time constant in hours (2h for physiological absorption)
        dt_min: Sampling interval in minutes
    
    Returns:
        Normalized exponential kernel k[n] = exp(-n/tau) / sum(k)
    """
    L = int(hours * 60 // dt_min)      # Number of steps (4h -> 16 steps at 15min)
    tau_steps = tau_hours * 60 / dt_min  # 2h -> 8 steps
    n = np.arange(L, dtype=np.float32)
    k = np.exp(-n / tau_steps)
    k /= k.sum()  # Normalize for scale preservation
    return k


# =============================================================================
# 2. Dataset class
# =============================================================================
class ShanghaiT1DMDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        window_length: int = 24,
        prediction_horizons: List[int] = [30, 60, 90],
        sampling_interval: int = 15,
        split: str = "train",
        normalize: bool = True,
        seed: int = 42,
        augment: bool = None,  # Data augmentation (default: True for train, False otherwise)
    ):
        super().__init__()

        assert split in ("train", "val", "test")

        self.data_dir = data_dir
        self.window_length = window_length
        self.prediction_horizons = prediction_horizons
        self.sampling_interval = sampling_interval
        self.split = split
        self.normalize = normalize
        self.seed = seed
        
        # Augmentation: DISABLED
        self.augment = False
        
        print("Augmentation", self.augment)
        
        # Augmentation hyperparameters (reduced for stability)
        self.aug_prob = 0.3            # probability of applying augmentation
        self.aug_glucose_sigma = 0.025  # noise std for glucose (reduced from 0.05)
        self.aug_carb_ins_scale = 0.025 # jitter scale for carb/insulin (reduced from 0.05)

        self.samples = []
        self.subject_ids = []  # Track subject_id for each sample (Phase 2 training)
        self.glucose_mean = 0.0
        self.glucose_std = 1.0

        self._load_all()


    # =============================================================================
    # 2. Load tất cả file bệnh nhân
    # =============================================================================
    def _load_raw_files(self) -> pd.DataFrame:
        patterns = ["*.csv", "*.xlsx", "*.xls"]
        paths = []
        for p in patterns:
            paths.extend(glob.glob(os.path.join(self.data_dir, p)))

        if len(paths) == 0:
            raise ValueError("No files found")

        dfs = []

        for path in paths:
            ext = path.lower().split('.')[-1]
            try:
                if ext == "csv":
                    df = pd.read_csv(path)
                elif ext == "xlsx":
                    try:
                        df = pd.read_excel(path, engine="openpyxl")
                    except Exception:
                        # Sometimes .xlsx files are actually legacy .xls or .csv
                        try:
                            df = pd.read_excel(path, engine="xlrd")
                        except Exception:
                            df = pd.read_csv(path)
                elif ext == "xls":
                    try:
                        df = pd.read_excel(path, engine="xlrd")
                    except Exception:
                        df = pd.read_csv(path)
                else:
                    df = pd.read_excel(path)
            except Exception as e:
                print(f"Warning: Could not read file {path}: {e}")
                continue

            filename = os.path.splitext(os.path.basename(path))[0]  # e.g., "1003_0_20210831"
            subject_id = filename.split('_')[0]  # Extract patient ID: "1003"
            df["subject_id"] = subject_id  # Store ONLY the patient ID, not whole filename
            dfs.append(df)

        df_all = pd.concat(dfs, ignore_index=True)
        return df_all


    # =============================================================================
    # 3. Chuẩn hóa cột (timestamp, glucose, carb, insulin)
    # =============================================================================
    def _normalize_columns(self, df_all: pd.DataFrame) -> pd.DataFrame:
        df = df_all.copy()
        colmap = {}

        for c in df.columns:
            low = c.lower().replace(" ", "")

            # timestamp
            if any(k in low for k in ["date", "time", "timestamp"]):
                colmap[c] = "timestamp"

            # glucose CGM
            elif "cgm" in low or ("glucose" in low and "input" not in low):
                colmap[c] = "glucose"

            # GlucoseInput → carb
            elif "glucoseinput" in low:
                colmap[c] = "carb"

            # InsulinInputBolus / InsulinInputBasal → separate channels
            elif "insulininputbolus" in low or ("insulininput" in low and "bolus" in low):
                colmap[c] = "insulin_bolus"
            elif "insulininputbasal" in low or ("insulininput" in low and "basal" in low):
                colmap[c] = "insulin_basal"
            # Legacy single InsulinInput → insulin
            elif "insulininput" in low:
                colmap[c] = "insulin"

        df = df.rename(columns=colmap)

        required = ["timestamp", "glucose"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        if "carb" not in df.columns:
            df["carb"] = 0.0

        # Ensure insulin-related columns exist
        has_bolus = "insulin_bolus" in df.columns
        has_basal = "insulin_basal" in df.columns

        if not has_bolus and not has_basal:
            # Fallback: single insulin column
            if "insulin" not in df.columns:
                df["insulin"] = 0.0
        else:
            if not has_bolus:
                df["insulin_bolus"] = 0.0
            if not has_basal:
                df["insulin_basal"] = 0.0

        return df


    # =============================================================================
    # 4. Preprocess 1 bệnh nhân (resample 15 phút)
    # =============================================================================
    def _preprocess_subject(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Timestamp
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # Drop invalid rows (timestamp hoặc glucose NaN)
        df = df.dropna(subset=["timestamp", "glucose"])
        df = df.sort_values("timestamp")
        df = df.set_index("timestamp")

        freq = f"{self.sampling_interval}min"

        # Glucose mean
        resampled = df[["glucose"]].resample(freq).mean()

        # Carb sum (grams per window)
        resampled["carb"] = df["carb"].resample(freq).sum()

        # Insulin channels
        if "insulin_bolus" in df.columns or "insulin_basal" in df.columns:
            # Bolus insulin: sum of IU events within window
            if "insulin_bolus" in df.columns:
                resampled["insulin_bolus"] = df["insulin_bolus"].resample(freq).sum()
            else:
                resampled["insulin_bolus"] = 0.0

            # Basal insulin: average IU/h over window (assume near-constant infusion)
            if "insulin_basal" in df.columns:
                resampled["insulin_basal"] = df["insulin_basal"].resample(freq).mean()
            else:
                resampled["insulin_basal"] = 0.0

            # Fill NaNs
            resampled["insulin_bolus"] = resampled["insulin_bolus"].fillna(0.0)
            resampled["insulin_basal"] = resampled["insulin_basal"].fillna(0.0)

            # Convert to exogenous insulin rate I_ext(t) in IU/min
            bolus = resampled["insulin_bolus"].to_numpy(dtype=np.float32)  # IU
            basal = resampled["insulin_basal"].to_numpy(dtype=np.float32)  # IU/h
            basal_rate = basal / 60.0  # IU/min
            bolus_rate = bolus         # IU/min, assume bolus delivered within 1 minute
            I_ext = bolus_rate + basal_rate
            resampled["insulin"] = I_ext
        else:
            # Legacy single insulin channel (sum over window)
            resampled["insulin"] = df["insulin"].resample(freq).sum()

        # Fill NA carb/insulin
        resampled["carb"] = resampled["carb"].fillna(0.0)
        resampled["insulin"] = resampled["insulin"].fillna(0.0)

        # Fill glucose forward
        resampled["glucose"] = resampled["glucose"].ffill(limit=2)

        # Drop windows missing glucose
        resampled = resampled.dropna(subset=["glucose"])

        # ------------------------------------------------------------------
        # Calculate IOB (Insulin on Board) from total insulin
        # ------------------------------------------------------------------
        # Combine bolus and basal insulin
        if "insulin_bolus" in resampled.columns and "insulin_basal" in resampled.columns:
            total_insulin = resampled["insulin_bolus"] + resampled["insulin_basal"]
        else:
            total_insulin = resampled["insulin"]
        
        # Calculate IOB using exponential decay model
        iob_values = calculate_iob(
            total_insulin.to_numpy(dtype=np.float32),
            sampling_interval=self.sampling_interval,
            tau_hours=5.0  # Regular insulin time constant
        )
        resampled["IOB"] = iob_values.astype(np.float32)

        # ------------------------------------------------------------------
        # Convert meal carb events to appearance rate D(t)
        # ------------------------------------------------------------------
        k = make_exp_kernel(hours=2.0, tau_hours=2.0, dt_min=self.sampling_interval)
        
        # Meal carb events are in grams; convert to mg before building D(t)
        carb_events_g = resampled["carb"].to_numpy(dtype=np.float32)
        carb_events_mg = carb_events_g * 1000.0
        
        # Causal convolution: distribute each meal over future window
        carb_rate = np.convolve(carb_events_mg, k, mode="full")[:len(carb_events_mg)]
        
        # Overwrite original spike carb column with appearance rate profile D(t)
        resampled["carb"] = carb_rate.astype(np.float32)

        # insulin column already stores exogenous rate I_ext(t) in IU/min

        return resampled.reset_index()


    # =============================================================================
    # 5. Tạo sliding windows
    # =============================================================================
    def _create_windows(self, df: pd.DataFrame, subject_id: str) -> List[dict]:
        samples = []
        T = self.window_length
        horizons = [h // self.sampling_interval for h in self.prediction_horizons]
        max_h = max(horizons)
        n = len(df)

        for i in range(n - T - max_h):
            win = df.iloc[i:i+T]

            # continuity
            diffs = win["timestamp"].diff().dt.total_seconds().dropna() / 60.0
            if len(diffs) and diffs.max() > self.sampling_interval * 2:
                continue

            gl = win["glucose"].to_numpy()
            carb_rate = win["carb"].to_numpy()  # Already converted to absorption rate
            ins_rate = win["insulin"].to_numpy()  # Already converted to absorption rate
            iob = win["IOB"].to_numpy()  # IOB values
            
            # Delta-glucose (rate of change) - useful for trend prediction
            # dgl[0] = 0, dgl[i] = gl[i] - gl[i-1]
            dgl = np.concatenate([[0.0], np.diff(gl)]).astype(np.float32)
            
            # Input sequence layout (5 features):
            #   0: glucose
            #   1: delta-glucose (rate of change)
            #   2: carb_rate (absorption profile)
            #   3: insulin_rate (raw insulin rate)
            #   4: IOB (Insulin on Board)
            inp = np.stack([gl, dgl, carb_rate, ins_rate, iob], axis=1)
            
            # Check for NaN values
            if np.isnan(inp).any():
                print(f"⚠ WARNING: NaN detected in input for subject {subject_id}, window starting at index {i}")
                print(f"  Glucose NaN: {np.isnan(gl).sum()}")
                print(f"  Delta glucose NaN: {np.isnan(dgl).sum()}")
                print(f"  Carb rate NaN: {np.isnan(carb_rate).sum()}")
                print(f"  Insulin rate NaN: {np.isnan(ins_rate).sum()}")
                print(f"  IOB NaN: {np.isnan(iob).sum()}")
                continue  # Skip this window

            # Input sequence layout (5 features - SIMPLIFIED):
            #   0: glucose
            #   1: delta-glucose (rate of change)
            #   2: carb_rate (absorption profile)
            #   3: insulin_rate (raw insulin rate)
            #   4: IOB (Insulin on Board)
            inp = np.stack([gl, dgl, carb_rate, ins_rate, iob], axis=1)
            
            # Check for NaN values
            if np.isnan(inp).any():
                print(f"⚠ WARNING: NaN detected in input for subject {subject_id}, window starting at index {i}")
                print(f"  Glucose NaN: {np.isnan(gl).sum()}")
                print(f"  Delta glucose NaN: {np.isnan(dgl).sum()}")
                print(f"  Carb rate NaN: {np.isnan(carb_rate).sum()}")
                print(f"  Insulin rate NaN: {np.isnan(ins_rate).sum()}")
                print(f"  IOB NaN: {np.isnan(iob).sum()}")
                continue  # Skip this window

            last_t = win["timestamp"].iloc[-1]

            # ========================================
            # DENSE TARGETS: All time points up to max horizon
            # ========================================
            targets_dense = []
            ok = True
            
            # Check continuity for all future points
            for step in range(1, max_h + 1):
                idx = i + T + step
                if idx >= n:
                    ok = False
                    break
                    
                row = df.iloc[idx]
                td = (row["timestamp"] - last_t).total_seconds() / 60
                expected = step * self.sampling_interval
                
                # Check time continuity
                if abs(td - expected) > self.sampling_interval:
                    ok = False
                    break
                    
                targets_dense.append(row["glucose"])

            if not ok:
                continue
            
            # Convert to array
            targets_dense = np.array(targets_dense, np.float32)  # shape (max_h,)
            
            # Store horizon indices for evaluation
            horizon_indices = [h - 1 for h in horizons]  # Convert to 0-indexed

            time_grid = np.arange(T, dtype=np.float32) * self.sampling_interval
            samples.append({
                "time_grid": time_grid,
                "input_sequence": inp.astype(np.float32),
                "targets": targets_dense,  # Absolute glucose targets
                "horizon_indices": horizon_indices,  # [1, 3, 5] for 30/60/90 min
                "subject_id": subject_id,  # Track for Phase 2 subject-wise training
            })

        return samples


    # =============================================================================
    # 6. Subject-wise split (8 train / 2 val / 2 test subjects)
    # =============================================================================
    def _load_all(self):
        print(f"Loading data from: {self.data_dir}")
        print(f"Mode: Subject-wise split (8-2-2)")

        raw = self._load_raw_files()
        df_all = self._normalize_columns(raw)

        subjects = sorted(df_all["subject_id"].unique())
        print(f"Found {len(subjects)} subjects: {subjects}")

        # Fixed split for reproducibility
        np.random.seed(self.seed)
        shuffled = np.random.permutation(subjects)

        # 8-2-2 split for 12 subjects
        train_s = shuffled[:8]
        val_s = shuffled[8:10]
        test_s = shuffled[10:12]

        if self.split == "train":
            chosen = train_s
        elif self.split == "val":
            chosen = val_s
        else:
            chosen = test_s

        print(f"\n[SUBJECT SPLIT 8-2-2] - {self.split}")
        print(f"  Chosen subjects: {list(chosen)}")

        all_samples = []
        min_req = self.window_length + max(h//self.sampling_interval for h in self.prediction_horizons)

        for sid in chosen:
            sdf = df_all[df_all["subject_id"] == sid]
            proc = self._preprocess_subject(sdf)

            if len(proc) < min_req:
                print(f"Skip {sid}: too short ({len(proc)})")
                continue
            
            sw = self._create_windows(proc, sid)
            all_samples.extend(sw)

        print(f"=> Total samples ({self.split}) = {len(all_samples)}")
        self.samples = all_samples
        
        # Build subject_ids list (parallel to samples)
        self.subject_ids = [s["subject_id"] for s in self.samples]
        print(f"Unique subjects in {self.split}: {sorted(set(self.subject_ids))}")

        # normalization (train only)
        if self.normalize and self.split == "train":
            gl_all = []
            tgt_all = []
            carb_rate_all = []
            ins_rate_all = []
            
            for s in self.samples:
                gl_all.append(s["input_sequence"][:, 0])  # glucose in window
                tgt_all.append(s["targets"])              # targets
                carb_rate_all.append(s["input_sequence"][:, 2])  # carb_rate
                ins_rate_all.append(s["input_sequence"][:, 3])   # ins_rate

            gl = np.concatenate(gl_all)
            tgt = np.concatenate(tgt_all)
            
            # Glucose normalization stats
            self.glucose_mean = float(gl.mean())
            self.glucose_std = float(gl.std() + 1e-8)
            
            # Normalize carb_rate and ins_rate (z-score)
            carb_rate = np.concatenate(carb_rate_all)
            ins_rate = np.concatenate(ins_rate_all)
            self.carb_rate_mean = float(carb_rate.mean())
            self.carb_rate_std = float(carb_rate.std() + 1e-8)
            self.ins_rate_mean = float(ins_rate.mean())
            self.ins_rate_std = float(ins_rate.std() + 1e-8)

            print(f"Normalization: glucose mean={self.glucose_mean:.2f}, std={self.glucose_std:.2f}")
            print(f"               carb_rate mean={self.carb_rate_mean:.4f}, std={self.carb_rate_std:.4f}")
            print(f"               ins_rate mean={self.ins_rate_mean:.4f}, std={self.ins_rate_std:.4f}")
            print(f"               targets range: [{tgt.min():.1f}, {tgt.max():.1f}]")


    # =============================================================================
    # 7. Normalization + __getitem__
    # =============================================================================
    def set_normalization(self, mean: float, std: float, 
                          carb_rate_mean: float = 0.0, carb_rate_std: float = 1.0,
                          ins_rate_mean: float = 0.0, ins_rate_std: float = 1.0):
        self.glucose_mean = mean
        self.glucose_std = std if std > 0 else 1.0
        self.carb_rate_mean = carb_rate_mean
        self.carb_rate_std = carb_rate_std if carb_rate_std > 0 else 1.0
        self.ins_rate_mean = ins_rate_mean
        self.ins_rate_std = ins_rate_std if ins_rate_std > 0 else 1.0

    def _norm(self, g: np.ndarray):
        """Normalize glucose values using global mean/std."""
        return (g - self.glucose_mean) / self.glucose_std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        time_grid = torch.tensor(s["time_grid"], dtype=torch.float32)
        seq = torch.tensor(s["input_sequence"], dtype=torch.float32)
        tgt = torch.tensor(s["targets"], dtype=torch.float32)  # Absolute glucose targets

        # =====================================================================
        # Data Augmentation (train only) - DISABLED
        # =====================================================================
        # Augmentation code preserved but disabled

        return time_grid, seq, tgt


# =============================================================================
# 8. Convenient dataloader builder (COMPATIBLE WITH YOUR ORIGINAL MAIN.PY)
# =============================================================================
def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    window_length: int = 24,
    prediction_horizons: List[int] = [30, 60, 90],
    sampling_interval: int = 15,
    num_workers: int = 0,
    seed: int = 42,
): 
    """
    Create train, val, test dataloaders.
    
    Args:
        data_dir: Path to dataset
    
    Returns:
        train_loader, val_loader, test_loader, (mean, std)
    """
    # Train: compute normalization
    train_dataset = ShanghaiT1DMDataset(
        data_dir=data_dir,
        window_length=window_length,
        prediction_horizons=prediction_horizons,
        sampling_interval=sampling_interval,
        split="train",
        normalize=True,
        seed=seed,
    )

    mean = train_dataset.glucose_mean
    std = train_dataset.glucose_std
    carb_rate_mean = train_dataset.carb_rate_mean
    carb_rate_std = train_dataset.carb_rate_std
    ins_rate_mean = train_dataset.ins_rate_mean
    ins_rate_std = train_dataset.ins_rate_std

    # Validation
    val_dataset = ShanghaiT1DMDataset(
        data_dir=data_dir,
        window_length=window_length,
        prediction_horizons=prediction_horizons,
        sampling_interval=sampling_interval,
        split="val",
        normalize=True,
        seed=seed,
    )
    val_dataset.set_normalization(mean, std, carb_rate_mean, carb_rate_std, ins_rate_mean, ins_rate_std)

    # Test
    test_dataset = ShanghaiT1DMDataset(
        data_dir=data_dir,
        window_length=window_length,
        prediction_horizons=prediction_horizons,
        sampling_interval=sampling_interval,
        split="test",
        normalize=True,
        seed=seed,
    )
    test_dataset.set_normalization(mean, std, carb_rate_mean, carb_rate_std, ins_rate_mean, ins_rate_std)

    # Build DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, (mean, std)


# =============================================================================
# 9. Subject-wise BatchSampler for Phase 2 Fine-Tuning
# =============================================================================
class SubjectBatchSampler(Sampler):
    """
    BatchSampler that ensures each batch contains samples from only one subject.
    Used for Phase 2 subject-wise fine-tuning.
    
    Each epoch:
    1. Shuffle subject order
    2. For each subject, shuffle its samples and split into batches
    """
    
    def __init__(self, dataset: ShanghaiT1DMDataset, batch_size: int):
        self.dataset = dataset
        self.batch_size = batch_size
        
        # Build index mapping: subject_id -> list of sample indices
        self.by_subject = defaultdict(list)
        for idx, sid in enumerate(dataset.subject_ids):
            self.by_subject[sid].append(idx)
        
        self.subject_list = list(self.by_subject.keys())
        print(f"SubjectBatchSampler: {len(self.subject_list)} subjects, {len(dataset)} total samples")
        for sid in self.subject_list:
            print(f"  Subject {sid}: {len(self.by_subject[sid])} samples")
    
    def __iter__(self):
        """Generate batches where each batch contains only one subject's samples."""
        # Shuffle subject order each epoch
        subjects_shuffled = self.subject_list.copy()
        random.shuffle(subjects_shuffled)
        
        batches = []
        for sid in subjects_shuffled:
            idxs = self.by_subject[sid].copy()
            random.shuffle(idxs)
            
            # Split subject's samples into batches
            for i in range(0, len(idxs), self.batch_size):
                batch = idxs[i:i + self.batch_size]
                batches.append(batch)
        
        # Return batches in order (subjects already shuffled)
        for batch in batches:
            yield batch
    
    def __len__(self):
        """Total number of batches per epoch."""
        total_batches = 0
        for sid in self.subject_list:
            n_samples = len(self.by_subject[sid])
            total_batches += (n_samples + self.batch_size - 1) // self.batch_size
        return total_batches


def create_subjectwise_loader(
    train_dataset: ShanghaiT1DMDataset,
    batch_size: int = 32,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a DataLoader for Phase 2 subject-wise fine-tuning.
    Each batch contains samples from only one subject.
    
    Args:
        train_dataset: The training dataset (must have subject_ids attribute)
        batch_size: Batch size per subject
        num_workers: Number of data loading workers
    
    Returns:
        DataLoader with subject-wise batching
    """
    sampler = SubjectBatchSampler(train_dataset, batch_size)
    
    loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    
    print(f"\nPhase 2 Subject-wise Loader created:")
    print(f"  Batch size: {batch_size}")
    print(f"  Batches per epoch: {len(sampler)}")
    
    return loader