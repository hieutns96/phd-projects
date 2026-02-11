"""
Training utilities for Neural ODE glucose prediction model.

Includes:
- Training loop with validation
- Early stopping
- Learning rate scheduling
- Checkpointing
"""

import os
import time
from typing import Optional, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
import math

class EarlyStopping:
    """
    Early stopping to stop training when validation loss doesn't improve.
    
    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change in monitored value to qualify as improvement
        mode: 'min' for metrics that should decrease, 'max' for metrics that should increase
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        self.compare = lambda x, y: x < y - min_delta if mode == 'min' else x > y + min_delta
    
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation metric value
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.compare(score, self.best_score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False
    
    def reset(self):
        """Reset early stopping state."""
        self.counter = 0
        self.best_score = None
        self.early_stop = False


class Trainer:
    """
    Trainer class for Neural ODE glucose prediction model.
    
    Args:
        model: The neural network model
        optimizer: PyTorch optimizer
        criterion: Loss function
        device: Device to train on ('cuda' or 'cpu')
        scheduler: Optional learning rate scheduler
        early_stopping: Optional early stopping object
        checkpoint_dir: Directory to save model checkpoints
        horizon_weights: Optional weights for each prediction horizon
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: torch.device,
        scheduler: Optional[ReduceLROnPlateau] = None,
        early_stopping: Optional[EarlyStopping] = None,
        checkpoint_dir: Optional[str] = None,
        horizon_weights: Optional[list] = None,
        phys_weight: float = 1e-6,  # Physics loss weight multiplier
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler
        self.early_stopping = early_stopping
        self.checkpoint_dir = checkpoint_dir
        
        # Store physics weight
        self.phys_weight = phys_weight
        
        # Weights for each prediction step (15, 30, 45, 60, 75, 90 min)
        # Default: Equal weight (1.0) for all 6 points
        if horizon_weights is None:
            self.horizon_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device=device)
        else:
            self.horizon_weights = torch.tensor(horizon_weights, device=device)

        # Composite loss weights
        self.alpha = 1.0   # value loss weight
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0

        # Time-step (minutes) for finite-difference derivatives in PINN loss
        self.dt_min = float(getattr(model, 'sampling_interval', 15.0))
        
        # Create checkpoint directory if specified
        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)

    def _compute_loss(self, pred_mean, targets, input_seq, z_traj=None,
                      time_grid=None, physics_outputs=None):
        """
        Composite loss with mandatory supervised fitting and optional Bergman PINN.
        """
        # 1. Supervised loss (MAE only)
        mae_loss = F.l1_loss(pred_mean, targets)
        sup_loss = mae_loss  # Pure MAE loss
        
        phys_loss = torch.tensor(0.0, device=pred_mean.device)

        # 2. Bergman residual loss when available
        if physics_outputs is not None and all(
            k in physics_outputs for k in ("G_seq", "X_seq", "D_seq", "I_ext_seq")
        ):
            G_seq = physics_outputs["G_seq"]  # (B, steps)
            X_seq = physics_outputs["X_seq"]  # (B, steps)
            D_seq = physics_outputs["D_seq"]  # (B, steps)
            I_ext_seq = physics_outputs["I_ext_seq"]  # (B, steps)

            # Finite-difference time derivatives
            dt = float(getattr(self, "dt_min", 15.0))
            G_dot = (G_seq[:, 1:] - G_seq[:, :-1]) / dt
            X_dot = (X_seq[:, 1:] - X_seq[:, :-1]) / dt

            # Use values at step k for RHS
            G_mid = G_seq[:, :-1]
            X_mid = X_seq[:, :-1]
            D_mid = D_seq[:, :-1]
            I_mid = I_ext_seq[:, :-1]

            # Ensure Bergman parameters stay in a valid range
            p1 = torch.clamp(torch.relu(self.model.p1), min=1e-6, max=1.0)
            p2 = torch.clamp(torch.relu(self.model.p2), min=1e-6, max=1.0)
            p3 = torch.clamp(torch.relu(self.model.p3), min=1e-6, max=1e-3)
            Gb = self.model.Gb
            Vg = torch.clamp(torch.relu(self.model.Vg), min=1.0, max=50.0)

            # Residuals of simplified Bergman model
            r_G = G_dot - (-p1 * (G_mid - Gb) - X_mid * G_mid + D_mid / Vg)
            r_X = X_dot - (-p2 * X_mid + p3 * I_mid)

            phys_loss = r_G.pow(2).mean() + r_X.pow(2).mean()
            
            # Combine losses
            # Use configurable physics weight
            lambda_phys = self.phys_weight
            total_loss = sup_loss + lambda_phys * phys_loss
        else:
            total_loss = sup_loss
        
        return total_loss, mae_loss, phys_loss
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0          # total loss (sup + phys)
        total_mae = 0.0           # glucose error
        total_phys = 0.0          # bergman residual
        n_batches = 0
        
        for batch in train_loader:
            # Unpack batch (standard 3-element format)
            time_grid, input_sequence, targets = batch
            
            # Move to device
            time_grid = time_grid.to(self.device)
            input_sequence = input_sequence.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(time_grid, input_sequence)

            physics_outputs = None
            if isinstance(outputs, dict):
                pred_mean = outputs.get("y_pred_mean")
                z_traj = outputs.get("z_traj")
                physics_outputs = outputs
            elif isinstance(outputs, (list, tuple)) and len(outputs) == 2:
                pred_mean, z_traj = outputs
            else:
                pred_mean = outputs
                z_traj = None
            
            # Loss: compute on normalized glucose values / PINN residuals
            loss, mae_val, phys_val = self._compute_loss(
                pred_mean,
                targets,
                input_sequence,
                z_traj,
                time_grid=time_grid,
                physics_outputs=physics_outputs,
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            total_mae += mae_val.item()
            total_phys += phys_val.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        avg_mae = total_mae / n_batches
        avg_phys = total_phys / n_batches

        # Log per-epoch breakdown for later printing
        self.last_train_total_loss = avg_loss
        self.last_train_mae = avg_mae
        self.last_train_phys = avg_phys

        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Average validation loss and per-horizon losses
        """
        self.model.eval()
        total_loss = 0.0          # total loss (sup + phys)
        total_mae = 0.0           # glucose error
        total_phys = 0.0          # bergman residual
        n_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Unpack batch (standard 3-element format)
                time_grid, input_sequence, targets = batch
                
                # Move to device
                time_grid = time_grid.to(self.device)
                input_sequence = input_sequence.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                outputs = self.model(time_grid, input_sequence)
                
                physics_outputs = None
                if isinstance(outputs, dict):
                    pred_mean = outputs.get("y_pred_mean")
                    z_traj = outputs.get("z_traj")
                    physics_outputs = outputs
                elif isinstance(outputs, (list, tuple)) and len(outputs) == 2:
                    pred_mean, z_traj = outputs
                else:
                    pred_mean = outputs
                    z_traj = None
                                
                # Loss: compute on normalized glucose values / PINN residuals
                loss, mae_val, phys_val = self._compute_loss(
                    pred_mean,
                    targets,
                    input_sequence,
                    z_traj,
                    time_grid=time_grid,
                    physics_outputs=physics_outputs,
                )
                
                total_loss += loss.item()
                total_mae += mae_val.item()
                total_phys += phys_val.item()
                n_batches += 1
        
        avg_loss = total_loss / n_batches
        avg_mae = total_mae / n_batches
        avg_phys = total_phys / n_batches
        avg_horizon_losses = {}  # Not used for dense targets

        # Log per-epoch breakdown for later printing
        self.last_val_total_loss = avg_loss
        self.last_val_mae = avg_mae
        self.last_val_phys = avg_phys

        return avg_loss, avg_horizon_losses
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        n_epochs: int,
        verbose: bool = True,
    ) -> Dict:
        """
        Train the model for multiple epochs.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (can be None for 8-2 mode)
            n_epochs: Number of epochs to train
            verbose: Whether to print progress
        
        Returns:
            Training history dictionary
        """
        has_val = val_loader is not None
        
        if verbose:
            print(f"Starting training for {n_epochs} epochs...")
            print(f"Device: {self.device}")
            print(f"Training samples: {len(train_loader.dataset)}")
            if has_val:
                print(f"Validation samples: {len(val_loader.dataset)}")
            else:
                print("No validation set - using train loss for early stopping")
            print("-" * 80)
        
        for epoch in range(1, n_epochs + 1):
            epoch_start_time = time.time()
            
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate (if available)
            if has_val:
                val_loss, horizon_losses = self.validate(val_loader)
                monitor_loss = val_loss
            else:
                val_loss = float("nan")
                monitor_loss = train_loss  # Use train loss for early stopping
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                self.scheduler.step(monitor_loss)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Save history
            self.history['train_loss'].append(train_loss)  # total loss
            self.history['val_loss'].append(val_loss)      # total loss (nan if no val)
            self.history['learning_rate'].append(current_lr)
            
            # Check if this is the best model (use monitor_loss)
            if monitor_loss < self.best_val_loss:
                self.best_val_loss = monitor_loss
                self.best_epoch = epoch
                
                # Save best model
                if self.checkpoint_dir is not None:
                    self.save_checkpoint('best_model.pt', epoch, monitor_loss)
            
            # Print progress
            if verbose:
                epoch_time = time.time() - epoch_start_time
                t_mae = getattr(self, 'last_train_mae', float('nan'))
                t_phys = getattr(self, 'last_train_phys', float('nan'))
                
                if has_val:
                    v_mae = getattr(self, 'last_val_mae', float('nan'))
                    v_phys = getattr(self, 'last_val_phys', float('nan'))
                    print(f"Epoch {epoch:3d}/{n_epochs} | "
                          f"Time: {epoch_time:.1f}s | "
                          f"LR: {current_lr:.2e} | "
                          f"Train Total: {train_loss:.4f} (MAE: {t_mae:.2f}, Phys: {t_phys:.4f}) | "
                          f"Val Total: {val_loss:.4f} (MAE: {v_mae:.2f}, Phys: {v_phys:.4f}) | "
                          f"Best: {self.best_val_loss:.4f} (epoch {self.best_epoch})")
                else:
                    print(f"Epoch {epoch:3d}/{n_epochs} | "
                          f"Time: {epoch_time:.1f}s | "
                          f"LR: {current_lr:.2e} | "
                          f"Train Total: {train_loss:.4f} (MAE: {t_mae:.2f}, Phys: {t_phys:.4f}) | "
                          f"Best: {self.best_val_loss:.4f} (epoch {self.best_epoch})")
            
            # Early stopping check (monitor_loss = val_loss or train_loss)
            if self.early_stopping is not None:
                if self.early_stopping(monitor_loss):
                    if verbose:
                        monitor_type = "validation" if has_val else "train"
                        print(f"\nEarly stopping triggered after {epoch} epochs!")
                        print(f"Best {monitor_type} loss: {self.best_val_loss:.4f} at epoch {self.best_epoch}")
                    break
            
            # Save periodic checkpoint
            if self.checkpoint_dir is not None and epoch % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt', epoch, monitor_loss)
        
        if verbose:
            print("-" * 80)
            print(f"Training completed!")
            monitor_type = "validation" if has_val else "train"
            print(f"Best {monitor_type} loss: {self.best_val_loss:.4f} at epoch {self.best_epoch}")
        
        return self.history
    
    def save_checkpoint(self, filename: str, epoch: int, val_loss: float):
        """Save model checkpoint."""
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'history': self.history,
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
              f"with validation loss {checkpoint['val_loss']:.4f}")
        
        return checkpoint['epoch']


def create_trainer(
    model: nn.Module,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-5,
    device: Optional[torch.device] = None,
    use_scheduler: bool = True,
    scheduler_patience: int = 15,
    scheduler_factor: float = 0.5,
    use_early_stopping: bool = True,
    early_stopping_patience: int = 25,
    early_stopping_min_delta: float = 0.0,
    checkpoint_dir: Optional[str] = None,
    horizon_weights: Optional[list] = None,
    phys_weight: float = 1e-6,  # Physics loss weight multiplier
) -> Trainer:
    """
    Factory function to create a Trainer with standard configuration.
    
    Args:
        model: The neural network model
        learning_rate: Initial learning rate
        weight_decay: L2 regularization weight
        device: Device to train on (defaults to GPU if available)
        use_scheduler: Whether to use learning rate scheduler
        scheduler_patience: Patience for ReduceLROnPlateau
        scheduler_factor: Factor to reduce LR by
        use_early_stopping: Whether to use early stopping
        early_stopping_patience: Patience for early stopping
        early_stopping_min_delta: Minimum change for early stopping (0.0 for val, 1e-4 for train)
        checkpoint_dir: Directory to save checkpoints
        horizon_weights: Weights for each prediction horizon
    
    Returns:
        Configured Trainer object
    """
    # Set device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    
    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    
    # Create loss function (MAE only)
    criterion = nn.L1Loss()  # L1Loss = MAE
    
    # Create scheduler
    scheduler = None
    if use_scheduler:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            verbose=True,
        )
    
    # Create early stopping
    early_stopping = None
    if use_early_stopping:
        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            mode='min',
        )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
        early_stopping=early_stopping,
        checkpoint_dir=checkpoint_dir,
        horizon_weights=horizon_weights,
        phys_weight=phys_weight,  # Pass physics weight parameter
    )
    
    return trainer
