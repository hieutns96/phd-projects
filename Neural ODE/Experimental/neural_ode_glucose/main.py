"""
Main script for training Neural ODE Glucose Prediction (Model B)

Usage:
    python main.py --data_dir DATA_FOLDER
"""

import argparse
import torch
import numpy as np
import random
import os
import sys

from data import create_dataloaders
from model import NeuralODEGlucoseControl
from train import create_trainer
from evaluate import evaluate_model, plot_training_history


# ----------------------------------------------------------
# Utility
# ----------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_str):
    if device_str == "auto":
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)

    print(f"Using device: {device}")
    if device.type == 'cuda':
        print("GPU:", torch.cuda.get_device_name(0))

    return device


# ----------------------------------------------------------
# Main Pipeline
# ----------------------------------------------------------
def main():

    # -------------------------------
    # Arguments
    # -------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--load_weights', type=str, default=None,
                       help='Path to pretrained model weights (.pt file) for transfer learning')
    parser.add_argument('--phys_weight', type=float, default=1)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--batch_size', type=int, default=48)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--save_plots', action='store_true')

    args = parser.parse_args()

    # ================================
    # TEST MULTIPLE WINDOW LENGTHS
    # ================================
    window_list = {
        "1h": 4,      # 1 giờ = 4 steps
        #"2h": 8,      # 2 giờ = 8 steps
        # "3h": 12,     # 3 giờ = 12 steps
        # "4h": 16      # 4 giờ = 16 steps
    }

    # -------------------------------
    # Seed + Device
    # -------------------------------
    set_seed()
    device = get_device(args.device)
    
    # ================================
    # RUN EXPERIMENTS
    # ================================
    all_results = {}  # Store results for final summary
    
    for tag, win_len in window_list.items():

        print("\n" + "="*80)
        print(f"RUNNING EXPERIMENT WITH WINDOW = {tag} ({win_len} steps)")
        print("="*80)

        # -------------------------------
        # Load dataset for this window
        # -------------------------------
        print("\n" + "="*80)
        print(f"STEP 1: LOADING DATA (window={tag})")
        print("="*80)

        train_loader, val_loader, test_loader, (g_mean, g_std) = create_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            window_length=win_len,
            prediction_horizons=[30, 60, 90],
            sampling_interval=15,
            num_workers=4,  # Parallel data loading (adjust based on CPU cores)
            seed=42,
        )

        print(f"Train: {len(train_loader.dataset)}")
        print(f"Val:   {len(val_loader.dataset)}")
        print(f"Test:  {len(test_loader.dataset)}")

        def denorm(x, fpg_values=None):
            """Identity denormalization: data is already in physical units (mg/dL)."""
            return x

        # -------------------------------
        # Build Model
        # -------------------------------
        print("\n" + "="*80)
        print(f"STEP 2: BUILDING MODEL (window={tag})")
        print("="*80)

        model = NeuralODEGlucoseControl(
            input_dim=5,      # glucose, dgl, carb_rate, insulin_rate, IOB
            latent_dim=32,
            augment_dim=0,    # no ANODE augmentation (simpler model)
            encoder_hidden=64,
            prediction_horizons=[30, 60, 90],
            sampling_interval=15,
            max_prediction_steps=6,
            encoder_type="lstm",
        )

        print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

        # Load pretrained weights if specified
        if args.load_weights:
            print(f"\nLoading pretrained weights from: {args.load_weights}")
            try:
                checkpoint = torch.load(args.load_weights, map_location=device)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                    print("✓ Pretrained weights loaded successfully")
                else:
                    model.load_state_dict(checkpoint, strict=False)
                    print("✓ Pretrained weights loaded successfully")
            except Exception as e:
                print(f"✗ Failed to load pretrained weights: {e}")
                print("Continuing with random initialization...")

        # -------------------------------
        # Trainer
        # -------------------------------
        print("\n" + "="*80)
        print(f"STEP 3: TRAINING (window={tag})")
        print("="*80)

        # Val-loss based early stopping
        es_patience = 35
        es_min_delta = 0.0
        n_epochs = args.epochs

        trainer = create_trainer(
            model=model,
            learning_rate=args.lr,
            weight_decay=1e-5,
            device=device,
            checkpoint_dir=f'checkpoints_{tag}',
            use_early_stopping=True,
            early_stopping_patience=es_patience,
            early_stopping_min_delta=es_min_delta,
            phys_weight=args.phys_weight,  # Pass physics weight from CLI
        )

        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            n_epochs=n_epochs,
        )

        # Save training history plot
        os.makedirs(f'results_{tag}', exist_ok=True)
        plot_training_history(history, save_path=f"results_{tag}/training_history.png")

        # -------------------------------
        # Load Best Model for Testing
        # -------------------------------
        print("\n" + "="*80)
        print(f"LOADING BEST MODEL FOR EVALUATION (window={tag})")
        print("="*80)

        best_model_path = f'checkpoints_{tag}/best_model.pt'
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded best model from epoch {checkpoint['epoch']}")
            print(f"  Validation loss: {checkpoint['val_loss']:.4f}")
        else:
            print("⚠ Warning: Best model checkpoint not found, using current model")

        # Move model to device
        model = model.to(device)

        # -------------------------------
        # Evaluation
        # -------------------------------
        print("\n" + "="*80)
        print(f"STEP 4: TESTING (window={tag})")
        print("="*80)

        preds, targs = evaluate_model(
            model=model,
            test_loader=test_loader,
            device=device,
            denormalize=denorm,
            horizons=[30, 60, 90],
            sampling_interval=15,
            save_plots=True,
            results_dir=f'results_{tag}',
        )
        
        # Store results for summary
        all_results[tag] = {'preds': preds, 'targs': targs, 'history': history}

        # -------------------------------
        # Save Final Model
        # -------------------------------
        print("\n" + "="*80)
        print(f"SAVING FINAL MODEL (window={tag})")
        print("="*80)

        final_model_path = f'checkpoints_{tag}/final_model.pt'
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_config': {
                'input_dim': 5,
                'latent_dim': 32,
                'augment_dim': 0,
                'encoder_hidden': 64,
                'prediction_horizons': [30, 60, 90],
                'sampling_interval': 15,
                'max_prediction_steps': 6,
                'encoder_type': "lstm",
            },
            'window_length': win_len,
            'normalization': {
                'mean': g_mean,
                'std': g_std,
            },
            'test_results': (preds, targs),
            'training_history': history,
        }, final_model_path)


        print(f"✓ Saved final model to: {final_model_path}")
        
        # -------------------------------
        # Print Window Summary
        # -------------------------------
        print("\n" + "="*80)
        print(f"SUMMARY FOR WINDOW = {tag} ({win_len} steps)")
        print("="*80)
        print(f"Training epochs: {len(history['train_loss'])}")
        
        print(f"Best val loss: {min(history['val_loss']):.4f}")
        print(f"Final val loss: {history['val_loss'][-1]:.4f}")
        print(f"Best train loss: {min(history['train_loss']):.4f}")
        print(f"Final train loss: {history['train_loss'][-1]:.4f}")
        print("\nTest Set Performance:")
        print(f"{'Horizon':<10} {'MAE':<10} {'RMSE':<10}")
        print("-"*40)
        
        from evaluate import mae, rmse
        for i, h in enumerate([30, 60, 90]):
            P = preds[:, i]
            T = targs[:, i]
            print(f"{h:<10} {mae(P,T):<10.2f} {rmse(P,T):<10.2f}")
        
        print("="*80)
        print(f"✓ Finished experiment for WINDOW = {tag}\n")

    # ================================
    # FINAL SUMMARY TABLE
    # ================================
    print("\n" + "="*80)
    print("FINAL SUMMARY - ALL WINDOW EXPERIMENTS")
    print("="*80)
    
    from evaluate import mae, rmse
    import math
    
    print(f"\n{'Window':<10} {'Horizon':<10} {'MAE':<10} {'RMSE':<10} {'Best Loss':<12}")
    print("-"*55)
    
    for tag, data in all_results.items():
        preds = data['preds']
        targs = data['targs']
        history = data['history']
        
        best_loss = min(history['val_loss'])
        
        for i, h in enumerate([30, 60, 90]):
            P = preds[:, i]
            T = targs[:, i]
            window_display = tag if i == 0 else ""
            val_display = f"{best_loss:.4f}" if i == 0 else ""
            print(f"{window_display:<10} {h:<10} {mae(P,T):<10.2f} {rmse(P,T):<10.2f} {val_display:<12}")
    
    print("="*80)
    print("\n✓ All window experiments finished successfully!")



if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print("\nERROR:", e)
        raise
