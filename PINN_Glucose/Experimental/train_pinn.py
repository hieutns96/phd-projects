"""
Training Script for PINN Bergman Minimal Model

Implements two-stage training:
1. Adam optimizer for initial convergence
2. Optional LBFGS for fine-tuning
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Callable, Tuple, Optional
import time
from pinn_model import PureBergmanPINN, ode_forecast


class PINNTrainer:
    """Trainer for PINN Bergman Minimal Model."""
    
    def __init__(
        self,
        model: nn.Module,
        tdata: np.ndarray,
        Gdata: np.ndarray,
        CHO_data: np.ndarray,
        I_data: np.ndarray = None,
        device: str = 'cpu',
        lambda_phys: float = 1.0,
        event_beta: float = 10.0,
        event_eps: float = 1e-6,
        n_collocation: int = None,
        collocation_resolution: float = None,
        use_normalization: bool = False,
        norm_params: dict = None,
    ):
        """
        Args:
            model: BergmanPINN model instance
            tdata: Time array (N,) - measurement points
            Gdata: Glucose measurements (N,)
            CHO_data: Carbohydrate input array (N,) in grams
            I_data: Insulin measurements (N,) in μU/mL - optional
            device: 'cpu' or 'cuda'
            lambda_phys: Weight for physics loss
            n_collocation: Number of collocation points (if None, calculated from collocation_resolution)
            collocation_resolution: Minutes per collocation point (e.g., 5.0 or 1.0)
        """
        self.model = model.to(device)
        self.device = device
        self.lambda_phys = lambda_phys
        self.event_beta = float(event_beta)
        self.event_eps = float(event_eps)
        self.use_normalization = use_normalization
        self.norm_params = norm_params
        
        # Calculate n_collocation dynamically if resolution is provided
        if collocation_resolution is not None:
            t_min, t_max = tdata.min(), tdata.max()
            time_span = t_max - t_min  # in minutes
            n_collocation = max(int(time_span / collocation_resolution), 100)  # minimum 100 points
            print(f"[INFO] Dynamic collocation: {time_span:.1f} min / {collocation_resolution} min/point = {n_collocation} points")
        elif n_collocation is None:
            # Default fallback
            n_collocation = 200
            print(f"[WARN] No collocation settings provided, using default n_collocation={n_collocation}")
        
        self.n_collocation = n_collocation
        
        # Apply normalization if enabled
        if self.use_normalization:
            from data_loader import normalize_data
            tdata_norm, Gdata_norm, CHO_norm, I_norm, self.norm_params = normalize_data(
                tdata, Gdata, CHO_data, I_data
            )
            # Use normalized data
            tdata = tdata_norm
            Gdata = Gdata_norm
            CHO_data = CHO_norm
            I_data = I_norm if I_data is not None else None
            print(f"[INFO] Data normalization enabled (G: [{self.norm_params['G_min']:.1f}, {self.norm_params['G_max']:.1f}])")
        
        # Data tensors
        self.tdata = torch.tensor(tdata, dtype=torch.float32, device=device).view(-1, 1)
        self.Gdata = torch.tensor(Gdata, dtype=torch.float32, device=device).view(-1, 1)
        
        # Create CHO interpolator (carbohydrate input)
        from pinn_model import create_CHO_interpolator, create_u_in_interpolator
        self.CHO_func = create_CHO_interpolator(tdata, CHO_data, device)
        
        # Create u interpolator (InsulinInput)
        self.u_func = create_u_in_interpolator(tdata, I_data, device) if I_data is not None else None
        
        # Collocation points (uniform over time domain + add measurement points)
        t_min, t_max = tdata.min(), tdata.max()
        t_colloc_uniform = np.linspace(t_min, t_max, self.n_collocation)
        
        # Combine with measurement points for better coverage
        t_colloc = np.concatenate([t_colloc_uniform, tdata])
        t_colloc = np.unique(t_colloc)  # Remove duplicates
        
        self.t_colloc = torch.tensor(
            t_colloc, dtype=torch.float32, device=device, requires_grad=True
        ).view(-1, 1)
        
        # Loss history
        self.history = {
            'loss_total': [],
            'loss_data': [],
            'loss_phys': [],
            'loss_G': [],
            'loss_X': [],
            'loss_Ra1': [],
            'loss_Ra': [],
            'loss_u': [],
        }

        # Track best model across all training steps (Adam + LBFGS)
        self.best_loss = float('inf')
        self.best_state_dict = None
        self.best_step = None

    def _maybe_update_best(self, loss_total_value: float, step: Optional[int] = None):
        """Snapshot model weights if total loss improves."""
        if loss_total_value < self.best_loss:
            self.best_loss = loss_total_value
            # Store on CPU to reduce GPU memory pressure
            state = self.model.state_dict()
            self.best_state_dict = {k: v.detach().cpu().clone() for k, v in state.items()}
            self.best_step = step
    
    def compute_losses(self) -> Tuple[torch.Tensor, dict]:
        """
        Compute total loss and individual components.
        
        Returns:
            loss_total: Combined loss
            losses_dict: Dictionary with loss components
        """
        # =====================================================================
        # Data Loss: MSE on glucose measurements
        # =====================================================================
        CHO_data = self.CHO_func(self.tdata.detach())
        u_data = self.u_func(self.tdata.detach()) if self.u_func is not None else None
        G_pred, X_pred, Ra1_pred, Ra_pred, u_tilde_pred = self.model(self.tdata, CHO=CHO_data, u=u_data)

        if self.event_beta > 0:
            eps = self.event_eps
            u_data_for_mask = u_data if u_data is not None else torch.zeros_like(self.tdata)
            event_mask_data = (CHO_data.abs() > eps) | (u_data_for_mask.abs() > eps) | (u_tilde_pred.detach().abs() > eps)
            w_data = 1.0 + self.event_beta * event_mask_data.float()
        else:
            w_data = 1.0

        # At EVENT -> data >> physics (weight data higher at events)
        loss_data = torch.mean(w_data * ((G_pred - self.Gdata) ** 2))

        # =====================================================================
        # Physics Loss: ODE residuals at collocation points
        # =====================================================================
        # Need to recreate tensor with requires_grad for autograd
        t_colloc = self.t_colloc.detach().clone().requires_grad_(True)

        r_G, r_X, r_Ra1, r_Ra, r_u = self.model.ode_residual(t_colloc, self.CHO_func, self.u_func)

        # Event-aware weighting:
        # - At EVENT -> data >> physics  => downweight physics at events
        # - Outside EVENT -> physics >> data => upweight physics outside events
        if self.event_beta > 0:
            t_exo = t_colloc.detach()
            CHO_c = self.CHO_func(t_exo).detach()
            u_c = self.u_func(t_exo).detach() if self.u_func is not None else torch.zeros_like(t_exo)
            with torch.no_grad():
                u_tilde_c = self.model(t_exo, CHO=CHO_c, u=u_c)[4].detach()

            eps = self.event_eps
            event_mask = (CHO_c.abs() > eps) | (u_c.abs() > eps) | (u_tilde_c.abs() > eps)
            w = 1.0 + self.event_beta * (~event_mask).float()
        else:
            w = 1.0

        loss_G = torch.mean(w * (r_G ** 2))
        loss_X = torch.mean(w * (r_X ** 2))
        loss_Ra1 = torch.mean(w * (r_Ra1 ** 2))
        loss_Ra = torch.mean(w * (r_Ra ** 2))
        loss_u = torch.mean(w * (r_u ** 2))
        loss_phys = loss_G + loss_X + loss_Ra1 + loss_Ra + loss_u
        
        # =====================================================================
        # Total Loss
        # =====================================================================
        loss_total = loss_data + self.lambda_phys * loss_phys
        
        losses = {
            'loss_total': loss_total.item(),
            'loss_data': loss_data.item(),
            'loss_phys': loss_phys.item(),
            'loss_G': loss_G.item(),
            'loss_X': loss_X.item(),
            'loss_Ra1': loss_Ra1.item(),
            'loss_Ra': loss_Ra.item(),
            'loss_u': loss_u.item(),
        }
        
        return loss_total, losses
    
    def train_adam(
        self,
        epochs: int = 5000,
        lr: float = 1e-3,
        print_every: int = 500,
        early_stopping_patience: int = 1000,
        early_stopping_delta: float = 1e-6,
    ):
        """
        Train with Adam optimizer.
        
        Args:
            epochs: Number of training epochs
            lr: Learning rate
            print_every: Print frequency
            early_stopping_patience: Epochs without improvement before stopping
            early_stopping_delta: Minimum change to qualify as improvement
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        print("\n" + "="*80)
        print("ADAM OPTIMIZATION")
        print("="*80)
        print(f"Epochs: {epochs}, LR: {lr}, lambda_phys: {self.lambda_phys}")
        print(f"Data points: {len(self.tdata)}, Collocation points: {len(self.t_colloc)}")
        
        best_loss = float('inf')
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            
            loss_total, losses = self.compute_losses()

            # Track global best BEFORE optimizer step (weights match this loss)
            self._maybe_update_best(loss_total.item(), step=len(self.history['loss_total']))

            loss_total.backward()
            optimizer.step()
            
            # Record history
            for key, val in losses.items():
                self.history[key].append(val)
            
            # Early stopping check
            if loss_total.item() < best_loss - early_stopping_delta:
                best_loss = loss_total.item()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % print_every == 0 or epoch == 0:
                elapsed = time.time() - start_time
                print(f"Epoch {epoch+1:5d} | "
                      f"Loss: {losses['loss_total']:.4e} | "
                      f"Data: {losses['loss_data']:.4e} | "
                      f"Phys: {losses['loss_phys']:.4e} | "
                      f"Time: {elapsed:.1f}s")
                
                # Print ODE parameters
                params = self.model.get_params()
                print(f"  Params: SG={params['SG']:.6f}, p2={params['p2']:.6f}, "
                      f"tau_m={params['tau_m']:.2f}, alpha={params['alpha']:.6f}, tau_I={params['tau_I']:.2f}")
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\n[OK] Early stopping at epoch {epoch+1} (no improvement for {patience_counter} epochs)")
                break
        
        elapsed = time.time() - start_time
        print(f"\n[OK] Adam training completed in {elapsed:.1f}s")
        print(f"  Final loss: {self.history['loss_total'][-1]:.4e}")

        # Restore best weights seen so far
        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
            print(f"  Restored BEST loss: {self.best_loss:.4e} (step={self.best_step})")
    
    def train_lbfgs(
        self,
        max_iter: int = 500,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        history_size: int = 100,
    ):
        """
        Fine-tune with LBFGS optimizer (second-order method).
        
        Args:
            max_iter: Maximum iterations
            tolerance_grad: Gradient tolerance for convergence
            tolerance_change: Function value tolerance
            history_size: LBFGS history size
        """
        optimizer = torch.optim.LBFGS(
            self.model.parameters(),
            lr=1.0,
            max_iter=max_iter,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            history_size=history_size,
            line_search_fn='strong_wolfe',
        )
        
        print("\n" + "="*80)
        print("LBFGS FINE-TUNING")
        print("="*80)
        print(f"Max iterations: {max_iter}")
        
        start_time = time.time()
        
        def closure():
            optimizer.zero_grad()
            loss_total, losses = self.compute_losses()

            # Track global best during LBFGS line search steps as well (weights match this loss)
            self._maybe_update_best(loss_total.item(), step=len(self.history['loss_total']))

            loss_total.backward()
            
            # Record history
            for key, val in losses.items():
                self.history[key].append(val)
            
            return loss_total
        
        self.model.train()
        optimizer.step(closure)
        
        elapsed = time.time() - start_time
        print(f"\n[OK] LBFGS training completed in {elapsed:.1f}s")
        print(f"  Final loss: {self.history['loss_total'][-1]:.4e}")

        # Restore best weights seen across Adam + LBFGS
        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
            print(f"  Restored BEST loss: {self.best_loss:.4e} (step={self.best_step})")
    
    def predict(
        self, 
        t: np.ndarray,
        CHO_data: np.ndarray = None,
        I_data: np.ndarray = None,
        history_t: np.ndarray = None,
        history_G: np.ndarray = None,
        history_CHO: np.ndarray = None,
        history_I: np.ndarray = None,
        history_window_hours: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict glucose and meal absorption states at given times.
        
        Args:
            t: Time array (M,) in original scale for prediction period
            CHO_data: Carbohydrate data (M,) for prediction period (REQUIRED for accurate prediction)
            I_data: Insulin data (M,) for prediction period (optional, uses zeros if None)
            history_t: Historical time array for context (optional)
            history_G: Historical glucose for context (optional)
            history_CHO: Historical CHO data for context (optional)
            history_I: Historical insulin data for context (optional)
            history_window_hours: Maximum hours of history to use (default: 2.0 hours)
                                  Typical range: 1-4 hours for glucose dynamics
        
        Returns:
            G_pred: Predicted glucose (M,) in original scale (denormalized if needed)
            X_pred: Predicted remote insulin action (M,)
            Ra1_pred: Predicted meal absorption compartment 1 (M,)
            Ra_pred: Predicted meal absorption compartment 2 (M,)
        
        Note:
            If CHO_data and I_data are not provided, falls back to using the training interpolators
            (which may not have data for the prediction period - this is the OLD INCORRECT behavior).
            For correct predictions, always provide CHO_data and I_data for the prediction period.
            
            History window is LIMITED to recent data only (default 2 hours) to match physiological
            glucose dynamics (meal absorption ~40-120 min, insulin action ~2-4 hours).
        """
        self.model.eval()
        
        # ==================================================================
        # Create interpolators that include prediction period data
        # ==================================================================
        from pinn_model import create_CHO_interpolator, create_u_in_interpolator
        
        if CHO_data is not None or I_data is not None:
            # Limit history to recent window only (e.g., 1-4 hours)
            if history_t is not None and history_CHO is not None:
                # Calculate time threshold (in minutes)
                history_window_minutes = history_window_hours * 60.0
                
                # Find the cutoff time: t[0] - history_window_hours
                cutoff_time = t[0] - history_window_minutes
                
                # Filter history to only include recent data within window
                valid_history_mask = history_t >= cutoff_time
                
                if np.any(valid_history_mask):
                    # Use limited history
                    history_t_limited = history_t[valid_history_mask]
                    history_CHO_limited = history_CHO[valid_history_mask]
                    history_I_limited = history_I[valid_history_mask] if history_I is not None else None
                    
                    # Combine limited history + prediction period
                    full_t = np.concatenate([history_t_limited, t])
                    full_CHO = np.concatenate([history_CHO_limited, CHO_data if CHO_data is not None else np.zeros_like(t)])
                    
                    if history_I_limited is not None:
                        full_I = np.concatenate([history_I_limited, I_data if I_data is not None else np.zeros_like(t)])
                    else:
                        full_I = I_data if I_data is not None else None
                else:
                    # No history within window, use only prediction period
                    full_t = t
                    full_CHO = CHO_data if CHO_data is not None else np.zeros_like(t)
                    full_I = I_data if I_data is not None else None
            else:
                # No history provided, use only prediction period
                full_t = t
                full_CHO = CHO_data if CHO_data is not None else np.zeros_like(t)
                full_I = I_data if I_data is not None else None
            
            # Normalize if needed
            if self.use_normalization and self.norm_params is not None:
                full_CHO_norm = (full_CHO - self.norm_params['G_in_min']) / (self.norm_params['G_in_max'] - self.norm_params['G_in_min'] + 1e-8)
                if full_I is not None:
                    full_I_norm = (full_I - self.norm_params['I_in_min']) / (self.norm_params['I_in_max'] - self.norm_params['I_in_min'] + 1e-8)
                else:
                    full_I_norm = None
                
                # Time axis stays in minutes (not normalized); only values are normalized.
                CHO_func = create_CHO_interpolator(full_t, full_CHO_norm, self.device)
                u_func = create_u_in_interpolator(full_t, full_I_norm, self.device) if full_I_norm is not None else None
            else:
                CHO_func = create_CHO_interpolator(full_t, full_CHO, self.device)
                u_func = create_u_in_interpolator(full_t, full_I, self.device) if full_I is not None else None
        else:
            # Fallback to training interpolators (may be incomplete for prediction period)
            CHO_func = self.CHO_func
            u_func = self.u_func
        
        # ==================================================================
        # Predict at target times
        # ==================================================================
        with torch.no_grad():
            t_tensor = torch.tensor(t, dtype=torch.float32, device=self.device).view(-1, 1)
            CHO = CHO_func(t_tensor.detach())
            u = u_func(t_tensor.detach()) if u_func is not None else None
            G_pred, X_pred, Ra1_pred, Ra_pred, u_tilde_pred = self.model(t_tensor, CHO=CHO, u=u)
        
        # Denormalize glucose predictions if normalization was used
        G_pred_np = G_pred.cpu().numpy().flatten()
        if self.use_normalization and self.norm_params is not None:
            from data_loader import denormalize_glucose
            G_pred_np = denormalize_glucose(G_pred_np, self.norm_params)
        
        return (G_pred_np, 
                X_pred.cpu().numpy().flatten(), 
                Ra1_pred.cpu().numpy().flatten(), 
                Ra_pred.cpu().numpy().flatten())
    
    def get_ode_params(self) -> dict:
        """Get learned ODE parameters."""
        return self.model.get_params()
    
    def fine_tune_from_meta(
        self,
        meta_state_dict: dict,
        gb: float = None,
        epochs: int = 100,
        lr: float = 1e-4,
        print_every: int = 20
    ):
        """
        Fine-tune model initialized from meta-learned weights θ₀.
        
        Args:
            meta_state_dict: State dict from meta-training
            epochs: Fine-tuning epochs
            lr: Learning rate (typically smaller than meta-training)
            print_every: Print frequency
        """
        # Load meta-learned initialization
        self.model.load_state_dict(meta_state_dict)
        # If provided, override basal glucose after loading meta weights
        if gb is not None and hasattr(self.model, 'Gb'):
            try:
                gb_tensor = torch.tensor(float(gb), dtype=self.model.Gb.dtype, device=self.model.Gb.device)
                self.model.Gb.copy_(gb_tensor)
            except Exception:
                # If Gb isn't a mutable tensor buffer for some reason, ignore silently
                pass

        print(f"\n[OK] Loaded meta-learned initialization theta0")
        
        # Fine-tune with Adam
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        print(f"\n{'='*80}")
        print(f"FINE-TUNING FROM META-INITIALIZATION")
        print(f"{'='*80}")
        print(f"Epochs: {epochs}, LR: {lr}")
        print(f"Data points: {len(self.tdata)}")
        
        import time
        start_time = time.time()
        
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            
            loss_total, losses = self.compute_losses()
            
            # Track best
            self._maybe_update_best(loss_total.item(), step=len(self.history['loss_total']))
            
            loss_total.backward()
            optimizer.step()
            
            # Record
            for key, val in losses.items():
                self.history[key].append(val)
            
            # Print
            if (epoch + 1) % print_every == 0 or epoch == 0:
                elapsed = time.time() - start_time
                print(f"Epoch {epoch+1:3d} | "
                      f"Loss: {losses['loss_total']:.4e} | "
                      f"Data: {losses['loss_data']:.4e} | "
                      f"Time: {elapsed:.1f}s")
        
        elapsed = time.time() - start_time
        print(f"\n[OK] Fine-tuning completed in {elapsed:.1f}s")
        print(f" Final loss: {self.history['loss_total'][-1]:.4e}")
        
        # Restore best
        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
            print(f" Restored BEST loss: {self.best_loss:.4e}")






class PurePINNTrainer:
    """
    Trainer for pure PINN where NN approximates solution.
    """
    def __init__(
        self,
        model: PureBergmanPINN,
        t_data: np.ndarray,
        G_data: np.ndarray,
        CHO_data: np.ndarray,
        I_data: np.ndarray,
        device: str = 'cuda',
        lambda_phys: float = 1.0,
        n_collocation: int = 100,
        preserve_t_max: bool = False
    ):
        """
        Args:
            model: PureBergmanPINN instance
            t_data: [T] - time points (data)
            G_data: [T] - glucose measurements
            CHO_data: [T] - carbohydrate inputs
            I_data: [T] - insulin inputs
            lambda_phys: physics loss weight
            n_collocation: number of collocation points
            preserve_t_max: If True, do not overwrite model.t_max with data max
        """
        self.model = model.to(device)
        self.device = device
        self.lambda_phys = lambda_phys
        self.n_collocation = n_collocation
        
        # Convert data to tensors
        self.t_data = torch.tensor(t_data, dtype=torch.float32, device=device).view(-1, 1)
        self.G_data = torch.tensor(G_data, dtype=torch.float32, device=device).view(-1, 1)
        self.CHO_data = torch.tensor(CHO_data, dtype=torch.float32, device=device).view(-1, 1)
        self.I_data = torch.tensor(I_data, dtype=torch.float32, device=device).view(-1, 1)
        
        # Set time normalization
        if not preserve_t_max:
            self.model.t_max = self.t_data.max()
        else:
            print(f"[INFO] Preserving model.t_max = {self.model.t_max.item():.2f}")
        
        # Sample collocation points
        t_min = self.t_data.min().item()
        t_max = self.t_data.max().item()
        self.t_colloc = torch.linspace(t_min, t_max, n_collocation, device=device).view(-1, 1)
        self.t_colloc.requires_grad_(True)
        
        # Interpolate CHO and I at collocation points
        self.CHO_colloc = self._interpolate(self.t_data, self.CHO_data, self.t_colloc)
        self.I_colloc = self._interpolate(self.t_data, self.I_data, self.t_colloc)
        
        # History
        self.history = {
            'loss_total': [],
            'loss_data': [],
            'loss_phys': []
        }
    
    def _interpolate(self, t_data, y_data, t_query):
        """Linear interpolation for CHO/I at collocation points."""
        t_data_np = t_data.cpu().numpy().flatten()
        y_data_np = y_data.cpu().numpy().flatten()
        t_query_np = t_query.detach().cpu().numpy().flatten()
        
        y_interp = np.interp(t_query_np, t_data_np, y_data_np)
        return torch.tensor(y_interp, dtype=torch.float32, device=self.device).view(-1, 1)
    
    def compute_loss(self):
        """
        Compute total loss = data loss + physics loss.
        
        Returns:
            loss_total, loss_data, loss_phys
        """
        # Data loss: fit glucose measurements
        x_pred = self.model(self.t_data)  # [N_data, 4]
        G_pred = x_pred[:, 0:1]  # [N_data, 1]
        loss_data = torch.mean((G_pred - self.G_data) ** 2)
        
        # Physics loss: satisfy ODE at collocation points
        residual = self.model.physics_residual(
            self.t_colloc, self.CHO_colloc, self.I_colloc
        )  # [N_colloc, 4]
        loss_phys = torch.mean(residual ** 2)
        
        # Total loss
        loss_total = loss_data + self.lambda_phys * loss_phys
        
        return loss_total, loss_data, loss_phys
    
    def train_adam(
        self,
        epochs: int = 2000,
        lr: float = 1e-3,
        print_every: int = 100
    ):
        """
        Train with Adam optimizer.
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        print(f"\n{'='*80}")
        print("PURE PINN TRAINING")
        print(f"{'='*80}")
        print(f"Epochs: {epochs}, LR: {lr}, lambda_phys: {self.lambda_phys}")
        print(f"Data points: {len(self.t_data)}, Collocation points: {self.n_collocation}")
        
        import time
        start_time = time.time()
        
        best_loss = float('inf')
        best_state = None
        
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            
            # Compute loss
            loss_total, loss_data, loss_phys = self.compute_loss()
            
            # Backward
            loss_total.backward()
            optimizer.step()
            
            # Record
            self.history['loss_total'].append(loss_total.item())
            self.history['loss_data'].append(loss_data.item())
            self.history['loss_phys'].append(loss_phys.item())
            
            # Track best
            if loss_total.item() < best_loss:
                best_loss = loss_total.item()
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            
            # Print
            if (epoch + 1) % print_every == 0 or epoch == 0:
                elapsed = time.time() - start_time
                print(f"Epoch {epoch+1:4d} | "
                      f"Loss: {loss_total.item():.4e} | "
                      f"Data: {loss_data.item():.4e} | "
                      f"Phys: {loss_phys.item():.4e} | "
                      f"Time: {elapsed:.1f}s")
                
                # Print Bergman parameters
                print(f"  Params: SG={self.model.SG.item():.6f}, "
                      f"p2={self.model.p2.item():.6f}, "
                      f"tau_m={self.model.tau_m.item():.2f}, "
                      f"alpha={self.model.alpha.item():.6f}, "
                      f"tau_I={self.model.tau_I.item():.2f}")
        
        # Restore best
        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            print(f"\n[OK] Restored best loss: {best_loss:.4e}")
        
        elapsed = time.time() - start_time
        print(f"\n[OK] Training completed in {elapsed:.1f}s")
        print(f"  Final loss: {self.history['loss_total'][-1]:.4e}")
    
    def predict_nn(self):
        """
        Predict using NN (for visualization during training).
        
        Returns:
            G_pred: [T] - glucose predictions
            x_pred: [T, 4] - state predictions
        """
        self.model.eval()
        
        with torch.no_grad():
            x_pred = self.model(self.t_data)  # [T, 4]
            G_pred = x_pred[:, 0].cpu().numpy()
            x_pred = x_pred.cpu().numpy()
        
        return G_pred, x_pred
    
    def forecast_ode(self, x0=None, CHO_seq=None, I_seq=None, dt=None):
        """
        Forecast using ODE solver only (no NN).
        
        Args:
            x0: [4] - initial state (optional). If None, use last training point.
            CHO_seq: [T_forecast] - future CHO
            I_seq: [T_forecast] - future insulin
            dt: time step (minutes)
        
        Returns:
            G_pred: [T_forecast+1] - glucose trajectory
            x_pred: [T_forecast+1, 4] - state trajectory
        """
        self.model.eval()
        
        # Determine initial state
        if x0 is None:
            # Get last state from NN
            with torch.no_grad():
                x_last = self.model(self.t_data[-1:]).cpu().numpy()[0]  # [4]
        else:
            x_last = x0
            
        # Extract learned parameters
        params = {
            'SG': self.model.SG.item(),
            'p2': self.model.p2.item(),
            'tau_m': self.model.tau_m.item(),
            'alpha': self.model.alpha.item(),
            'tau_I': self.model.tau_I.item(),
            'Gb': self.model.Gb.item(),
            'Ag': self.model.Ag.item(),
            'BW': self.model.BW.item(),
            'SI': self.model.SI.item(),
            'Ib': self.model.Ib.item()
        }
        
        # ODE forecast
        x_traj = ode_forecast(x_last, CHO_seq, I_seq, dt, params)
        G_pred = x_traj[:, 0]
        
        return G_pred, x_traj
