"""
UVa/Pandova Simulator Pre-training for Neural ODE Glucose Prediction
Transfer Learning Pipeline: UVa → ShanghaiT1DM

This script:
1. Loads UVa/Pandova simulator data
2. Pre-processes data to match 5-feature format
3. Pre-trains the Neural ODE model
4. Saves pretrained weights for transfer learning
"""

import argparse
import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import create_dataloaders, ShanghaiT1DMDataset
from model import NeuralODEGlucoseControl
from train import create_trainer


# =============================================================================
# 1. UVa Simulator Data Loader
# =============================================================================
def load_uva_simulator_data(data_dir: str, sampling_interval: int = 15):
    """
    Load and preprocess UVa/Pandova simulator data.
    
    Expected CSV format columns:
    ['Time', 'BG', 'CGM', 'CHO', 'insulin', 'LBGI', 'HBGI', 'Risk', 'IOB', 'S_ID']
    
    Args:
        data_dir: Path to directory containing UVa simulator CSV files
        sampling_interval: Sampling interval in minutes (default: 15)
        
    Returns:
        List of processed patient dataframes ready for model training
    """
    print(f"Loading UVa simulator data from: {data_dir}")
    
    # Find all CSV files (handle adult#, adolescent#, child# prefixes)
    csv_files = list(Path(data_dir).glob("*.csv"))
    # Filter out any non-patient files (like dataset_summary.json, uva_padova_complete.csv)
    csv_files = [f for f in csv_files if '#' in f.name and f.name.count('#') == 1]
    if not csv_files:
        raise ValueError(f"No patient CSV files found in {data_dir}")
    
    print(f"Found {len(csv_files)} simulator files")
    
    processed_patients = []
    
    for i, csv_file in enumerate(csv_files):
        try:
            print(f"[{i+1}/{len(csv_files)}] Processing {csv_file.name}")
            
            # Load data
            df = pd.read_csv(csv_file)
            
            # Parse time column (handle both 'Time' and 'time')
            time_col = 'Time' if 'Time' in df.columns else 'time'
            df[time_col] = pd.to_datetime(df[time_col])
            df = df.sort_values(time_col).reset_index(drop=True)
            
            # Extract patient ID from filename (e.g., adult#001.csv -> uva_adult_001)
            patient_base = csv_file.stem  # removes .csv extension
            subject_id = f"uva_{patient_base.replace('#', '_')}"
            
            # Validate required columns (adapted for actual simglucose output format)
            required_cols = ['cgm_mg_dl', 'cho_g', 'insulin_u']  # IOB will be calculated
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"  ⚠ Skipping {csv_file.name}: missing columns {missing_cols}")
                continue
            
            # Handle missing CGM data (similar to ShanghaiT1DM preprocessing)
            df['cgm_mg_dl'] = df['cgm_mg_dl'].replace(0, np.nan)
            df['cgm_mg_dl'] = df['cgm_mg_dl'].interpolate(method='cubic')
            df.loc[df['cgm_mg_dl'] < 40, 'cgm_mg_dl'] = 40
            df.loc[df['cgm_mg_dl'] > 400, 'cgm_mg_dl'] = 400
            
            # Add subject_id for compatibility
            df['subject_id'] = subject_id
            
            # Rename columns to match ShanghaiT1DM format
            df = df.rename(columns={
                'cgm_mg_dl': 'glucose',
                'cho_g': 'carb',
                'insulin_u': 'insulin_total'  # Will be split later
            })
            
            processed_patients.append(df)
            print(f"  ✓ Processed {len(df)} time points for {subject_id}")
            
        except Exception as e:
            print(f"  ✗ Error processing {csv_file.name}: {e}")
            continue
    
    print(f"\nSuccessfully loaded {len(processed_patients)} patients from UVa simulator")
    return processed_patients


# =============================================================================
# 2. UVa Data to Model Format Converter
# =============================================================================
def convert_uva_to_model_format(patients_data, window_length: int = 24, 
                               prediction_horizons: list = [30, 60, 90]):
    """
    Convert UVa simulator data to the same format as ShanghaiT1DM dataset.
    
    Creates sliding windows with 5 features: [glucose, dgl, carb_rate, ins_rate, IOB]
    """
    from data import make_exp_kernel, calculate_iob  # Import IOB calculation function
    
    print("Converting UVa data to model training format...")
    
    all_windows = []
    
    for patient_df in patients_data:
        # Sort by time (handle both 'Time' and 'time' columns)
        time_col = 'Time' if 'Time' in patient_df.columns else 'time'
        df = patient_df.sort_values(time_col).reset_index(drop=True)
        
        # Calculate delta glucose
        glucose = df['glucose'].to_numpy()
        dgl = np.concatenate([[0.0], np.diff(glucose)]).astype(np.float32)
        
        # Process carbohydrates through exponential kernel (same as data.py)
        carb_events = df['carb'].to_numpy()
        carb_events_mg = carb_events * 1000.0  # Convert grams to mg
        k = make_exp_kernel(hours=2.0, tau_hours=2.0, dt_min=15)
        carb_rate = np.convolve(carb_events_mg, k, mode="full")[:len(carb_events_mg)]
        
        # Get insulin and calculate IOB
        ins_rate = df['insulin_total'].to_numpy()
        iob = calculate_iob(ins_rate, sampling_interval=15, tau_hours=5.0)
        
        # Create input sequences (5 features)
        input_seq = np.stack([glucose, dgl, carb_rate, ins_rate, iob], axis=1)
        
        # Create sliding windows
        T = window_length
        max_horizon = max(prediction_horizons) // 15  # Convert to steps
        
        for i in range(len(df) - T - max_horizon):
            # Check continuity (use time index difference since data is regularly sampled)
            # For 15-min interval data, we can skip detailed time checking
            pass  # Data is already regularly sampled from simulator
                
            window_input = input_seq[i:i+T]
            target_glucose = df['glucose'].iloc[i+T:i+T+max_horizon].to_numpy()
            
            if len(target_glucose) == max_horizon:
                all_windows.append({
                    'input_sequence': window_input.astype(np.float32),
                    'targets': target_glucose.astype(np.float32),
                    'subject_id': df['subject_id'].iloc[i]
                })
    
    print(f"Created {len(all_windows)} training windows from UVa data")
    return all_windows


# =============================================================================
# 3. Custom Dataset for UVa Data
# =============================================================================
class UvaSimulatorDataset(torch.utils.data.Dataset):
    """Dataset class for UVa simulator data in the same format as ShanghaiT1DM"""
    
    def __init__(self, windows_data, normalize: bool = True):
        self.windows = windows_data
        self.normalize = normalize
        
        # Calculate normalization statistics if needed
        if normalize:
            self._compute_normalization_stats()
    
    def _compute_normalization_stats(self):
        """Compute mean/std for normalization"""
        all_glucose = []
        all_targets = []
        
        for window in self.windows:
            all_glucose.append(window['input_sequence'][:, 0])  # glucose
            all_targets.append(window['targets'])
        
        glucose_flat = np.concatenate(all_glucose)
        targets_flat = np.concatenate(all_targets)
        
        self.glucose_mean = float(glucose_flat.mean())
        self.glucose_std = float(glucose_flat.std() + 1e-8)
        self.target_min = float(targets_flat.min())
        self.target_max = float(targets_flat.max())
        
        print(f"Normalization stats:")
        print(f"  Glucose: mean={self.glucose_mean:.2f}, std={self.glucose_std:.2f}")
        print(f"  Targets: range=[{self.target_min:.1f}, {self.target_max:.1f}]")
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        window = self.windows[idx]
        
        # Create time grid (15-minute intervals)
        T = window['input_sequence'].shape[0]
        time_grid = torch.arange(T, dtype=torch.float32) * 15.0
        
        # Convert to tensors
        input_seq = torch.tensor(window['input_sequence'], dtype=torch.float32)
        targets = torch.tensor(window['targets'], dtype=torch.float32)
        
        # Normalize if requested
        if self.normalize:
            input_seq[:, 0] = (input_seq[:, 0] - self.glucose_mean) / self.glucose_std
            # Note: Other features (dgl, carb_rate, etc.) typically don't need normalization
            # in this physics-informed approach
        
        return time_grid, input_seq, targets


# =============================================================================
# 4. Main Pre-training Pipeline
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Pre-train Neural ODE on UVa Simulator Data")
    
    # Data arguments
    parser.add_argument('--uva_data_dir', type=str, default='uva_data',
                       help='Path to UVa/Pandova simulator data directory')
    parser.add_argument('--save_dir', type=str, default='pretrained_models',
                       help='Directory to save pretrained model weights')
    
    # Model arguments
    parser.add_argument('--window_length', type=int, default=24,
                       help='Input window length in time steps (default: 24 = 6 hours)')
    parser.add_argument('--prediction_horizons', type=int, nargs='+', default=[30, 60, 90],
                       help='Prediction horizons in minutes')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of pre-training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=3e-4,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cuda, cpu)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # =============================================================================
    # STEP 1: Load and Process UVa Data
    # =============================================================================
    print("\n" + "="*80)
    print("STEP 1: LOADING AND PROCESSING UVA SIMULATOR DATA")
    print("="*80)
    
    uva_patients = load_uva_simulator_data(args.uva_data_dir)
    uva_windows = convert_uva_to_model_format(
        uva_patients, 
        window_length=args.window_length,
        prediction_horizons=args.prediction_horizons
    )
    
    # Create dataset
    dataset = UvaSimulatorDataset(uva_windows, normalize=True)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"Dataset size: {len(dataset)} windows")
    print(f"Batch size: {args.batch_size}")
    print(f"Batches per epoch: {len(dataloader)}")
    
    # =============================================================================
    # STEP 2: Initialize Model
    # =============================================================================
    print("\n" + "="*80)
    print("STEP 2: INITIALIZING NEURAL ODE MODEL")
    print("="*80)
    
    model = NeuralODEGlucoseControl(
        input_dim=5,           # glucose, dgl, carb_rate, ins_rate, IOB
        latent_dim=32,
        augment_dim=0,
        encoder_hidden=64,
        prediction_horizons=args.prediction_horizons,
        sampling_interval=15,
        max_prediction_steps=max(args.prediction_horizons) // 15,
        encoder_type="lstm",
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # =============================================================================
    # STEP 3: Pre-training
    # =============================================================================
    print("\n" + "="*80)
    print("STEP 3: PRE-TRAINING ON UVA SIMULATOR DATA")
    print("="*80)
    
    # Create trainer
    trainer = create_trainer(
        model=model,
        learning_rate=args.lr,
        weight_decay=1e-5,
        device=device,
        checkpoint_dir=os.path.join(args.save_dir, 'checkpoints'),
        use_early_stopping=True,
        early_stopping_patience=20,
        early_stopping_min_delta=0.0,
        phys_weight=1,  # Physics loss weight
    )
    
    # Training loop
    history = trainer.fit(
        train_loader=dataloader,
        val_loader=dataloader,  # Use same data for simplicity in pre-training
        n_epochs=args.epochs,
    )
    
    # =============================================================================
    # STEP 4: Save Pretrained Model
    # =============================================================================
    print("\n" + "="*80)
    print("STEP 4: SAVING PRETRAINED MODEL")
    print("="*80)
    
    # Save model weights
    pretrained_path = os.path.join(args.save_dir, 'uva_pretrained_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_dim': 5,
            'latent_dim': 32,
            'augment_dim': 0,
            'encoder_hidden': 64,
            'prediction_horizons': args.prediction_horizons,
            'sampling_interval': 15,
            'max_prediction_steps': max(args.prediction_horizons) // 15,
            'encoder_type': "lstm",
        },
        'normalization_stats': {
            'glucose_mean': dataset.glucose_mean,
            'glucose_std': dataset.glucose_std,
        },
        'training_history': history,
        'source_data': 'uva_simulator',
        'pretraining_epochs': args.epochs,
    }, pretrained_path)
    
    print(f"✓ Pretrained model saved to: {pretrained_path}")
    
    # Save training history
    import json
    history_path = os.path.join(args.save_dir, 'pretraining_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"✓ Training history saved to: {history_path}")
    
    # Print final results
    print("\n" + "="*80)
    print("PRE-TRAINING SUMMARY")
    print("="*80)
    print(f"Epochs completed: {len(history['train_loss'])}")
    print(f"Best train loss: {min(history['train_loss']):.4f}")
    print(f"Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"Best val loss: {min(history['val_loss']):.4f}")
    print(f"Final val loss: {history['val_loss'][-1]:.4f}")
    print("="*80)
    print("✓ UVa pre-training completed successfully!")
    print("Ready for transfer learning on ShanghaiT1DM data")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"\nERROR: {e}")
        raise