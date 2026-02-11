"""
Neural ODE with external forcing (carb + insulin) — Model B

This implements:
- Encoder (LSTM) → z0
- Control interpolator u(t)
- Controlled ODE: dz/dt = f(z, u(t))
- Multi-horizon glucose prediction
"""

import torch
import torch.nn as nn
from torchdiffeq import odeint
import math


# ==========================================================
# 1. Interpolator for external control signals (carb, insulin)
# ==========================================================

class BatchLinearInterpolator:
    """
    Batch-aware linear interpolation for u(t) = [carb(t), insulin(t)].
    Each sample in batch has its own control signal.
    
    Inputs:
        times: (T,) float - shared time grid
        values: (B, T, control_dim) - per-sample control values
    
    After init, calling u(t) gives interpolated control for each sample.
    """
    def __init__(self, times: torch.Tensor, values: torch.Tensor):
        """
        times: (T,)
        values: (B, T, 2)  # batch of carb, insulin sequences
        """
        self.times = times
        self.values = values  # (B, T, 2)
        self.B = values.shape[0]
    
    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: scalar tensor
        Return u(t): (B, control_dim) - per-sample control at time t
        """
        # Fast path for future prediction or history end
        # For t beyond the last observed time, assume no further external input
        # so that meal and insulin rates decay to 0 in the Bergman PINN.
        if t >= self.times[-1]:
            return torch.zeros_like(self.values[:, -1, :])
        
        if t <= self.times[0]:
            return self.values[:, 0, :]

        # Find interval index i with times[i] <= t < times[i+1]
        i = torch.searchsorted(self.times, t) - 1
        i = i.clamp(0, len(self.times)-2)

        t0, t1 = self.times[i], self.times[i+1]
        v0, v1 = self.values[:, i, :], self.values[:, i+1, :]

        # Linear interpolation
        w = (t - t0) / (t1 - t0)
        return v0 * (1 - w) + v1 * w



# ==========================================================
# 2. ODE Function with control (ultra-simplified)
# ==========================================================

class PowerfulODEFunc(nn.Module):
    """
    Controlled ODE dynamics (ultra-simplified):
      dz/dt = tanh( Linear( SiLU( Linear([z, u]) ) ) )
    where u = [carb_rate, insulin_rate, IOB].
    """
    def __init__(self, latent_dim: int = 16, control_dim: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim + control_dim, latent_dim)
        self.act1 = nn.SiLU()
        self.fc2 = nn.Linear(latent_dim, latent_dim)
        self.act2 = nn.Tanh()

        self.control = None  # assigned externally (interpolator)

    def set_control(self, control):
        """control: an interpolator object u(t)"""
        self.control = control

    def forward(self, t, z):
        """
        z: (B, latent_dim)
        Returns dz/dt using control u(t) and time t
        """
        # Get control signal for this time
        u_t = self.control(t)  # (B, control_dim)

        x = torch.cat([z, u_t], dim=-1)  # (B, latent + control_dim)
        dzdt = self.act2(self.fc2(self.act1(self.fc1(x))))
        return dzdt




# ==========================================================
# 3. Minimal Encoder: lightweight preprocessing (ODE does the heavy lifting)
# ==========================================================

class LSTMEncoder(nn.Module):
    """
    LSTM encoder with projection network.
    Input: seq (B, T, F) with F = [glucose, dgl, carb_rate, insulin_rate, IOB]
    Output: z0 (B, latent_dim) - current dynamical state for ODE
    
    Projection: h_T → z0 via:
        Linear(H→H) → ReLU → Linear(H→latent_dim) → LayerNorm
    """
    def __init__(self, input_dim=4, hidden_dim=32, latent_dim=16, num_layers=1):
        super().__init__()
        self.input_dim = input_dim  # Store for reference
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        
        # Projection: h_T → z0
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, seq):
        # seq: (B, T, F)
        _, (h_n, _) = self.lstm(seq)   # h_n: (num_layers, B, H)
        h_last = h_n[-1]               # (B, H)
        z0 = self.proj(h_last)         # (B, latent_dim)
        return z0


# ==========================================================
# 4. Minimal Decoder: direct mapping from latent to output
#    Architecture: 1 LSTM Encoder + ODE Solver + Linear Decoder
# ==========================================================



# ==========================================================
# 5. Complete Neural ODE Model with control forcing
# ==========================================================

class NeuralODEGlucoseControl(nn.Module):
    def __init__(
        self,
        input_dim=5,     # glucose, dgl, carb_rate, insulin_rate, IOB
        latent_dim=16,
        augment_dim=0,
        encoder_hidden=32,
        sampling_interval=15,
        prediction_horizons=[30, 60, 90],
        max_prediction_steps=6,
        encoder_type: str = "lstm",
    ):
        super().__init__()

        # Store core dims
        self.latent_dim = latent_dim
        self.augment_dim = augment_dim
        self.ode_latent_dim = latent_dim + augment_dim

        # Simple LSTM encoder
        self.encoder = LSTMEncoder(
            input_dim=input_dim,
            hidden_dim=encoder_hidden,
            latent_dim=latent_dim,
            num_layers=1,
        )

        # Linear decoder from latent state to physical Bergman states [G, X]
        # G is also used as the predicted glucose trajectory.
        self.state_decoder = nn.Linear(latent_dim, 2)
        
        # Initialize bias to help model start in physiological range (G ~ 110)
        with torch.no_grad():
            self.state_decoder.bias[0].fill_(110.0)
            self.state_decoder.bias[1].fill_(0.01) # Small initial insulin action

        # Learnable Bergman model parameters (shared across batch)
        self.p1 = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.p2 = nn.Parameter(torch.tensor(0.02, dtype=torch.float32))
        self.p3 = nn.Parameter(torch.tensor(1e-4, dtype=torch.float32))
        self.Gb = nn.Parameter(torch.tensor(110.0, dtype=torch.float32))
        self.Vg = nn.Parameter(torch.tensor(10.0, dtype=torch.float32))

        # ODE function: pure neural dynamics; physics is enforced via PINN loss
        self.ode_func = PowerfulODEFunc(
            latent_dim=self.ode_latent_dim,
            control_dim=3,  # D(t), I_ext(t), and IOB(t)
        )

        self.sampling_interval = sampling_interval
        self.prediction_horizons = prediction_horizons
        self.max_prediction_steps = max_prediction_steps

    def forward(self, time_grid, input_seq):
        """
        time_grid: (B, T) or (T,) relative time of history
        input_seq: (batch, T, F) with layout:
            [glucose, dgl, carb_rate, insulin_rate]
        
        Returns:
            y_pred_mean: (B, max_prediction_steps) - Predicted glucose means
            z_pred: (B, max_steps, ode_latent_dim) - Latent trajectory
        """
        B, T, F = input_seq.shape

        # Handle both (B, T) and (T,) time_grid shapes
        if time_grid.dim() == 2:
            times = time_grid[0].to(input_seq.device)  # (T,)
        else:
            times = time_grid.to(input_seq.device)  # (T,)

        # 1. z0 from LSTM encoder
        z0 = self.encoder(input_seq)  # (B, latent_dim)

        # 1b. ANODE augmentation: concat augment_dim zero-dims for ODE state
        if self.augment_dim > 0:
            aug = torch.zeros(B, self.augment_dim, device=z0.device, dtype=z0.dtype)
            z0_ode = torch.cat([z0, aug], dim=-1)  # (B, ode_latent_dim)
        else:
            z0_ode = z0  # (B, latent_dim)

        # 2. Build batch-aware control interpolator
        # Input layout: [glucose, dgl, carb_rate, insulin_rate, IOB]
        # carb_rate, insulin_rate, and IOB are the control signals
        carb_ins_iob = input_seq[:, :, 2:5]  # (B, T, 3) - carb_rate, insulin_rate, IOB
        control = BatchLinearInterpolator(times, carb_ins_iob)
        self.ode_func.set_control(control)

        # 3. Build ODE eval times for DENSE predictions (ABSOLUTE TIME)
        # Optimization: Use linspace/arange instead of list comprehension for speed
        t_start = times[-1]
        eval_times = torch.linspace(
            0, 
            self.max_prediction_steps * self.sampling_interval, 
            self.max_prediction_steps + 1, 
            device=z0.device
        ) + t_start

        # 4. Solve controlled ODE (Euler, fixed 15-min steps via eval_times grid)
        # z_sol: (len(eval_times), batch, latent_dim)
        z_sol = odeint(
            self.ode_func,
            z0_ode,
            eval_times,
            method="euler",
        )

        # exclude initial time
        z_pred = z_sol[1:]                     # (max_steps, B, ode_latent_dim)
        z_pred = z_pred.permute(1, 0, 2)       # (B, max_steps, ode_latent_dim)

        # 5. Decode latent trajectory into physical Bergman states
        #    ANODE: only use original latent part for decoder, drop augment dims
        if self.augment_dim > 0:
            z_dec = z_pred[:, :, :self.latent_dim]  # (B, max_steps, latent_dim)
        else:
            z_dec = z_pred  # (B, max_steps, latent_dim)

        # Map latent states to [G, X]
        state = self.state_decoder(z_dec)  # (B, max_steps, 2)
        G_seq = state[..., 0]
        X_seq = state[..., 1]

        # Use G trajectory as the supervised glucose prediction
        y_pred_mean = G_seq  # (B, max_steps)

        # Build control trajectories D(t) and I_ext(t) at ODE evaluation points
        u_seq = torch.stack(
            [control(t) for t in eval_times[1:]],
            dim=1,  # (B, max_steps, 2)
        )
        D_seq = u_seq[..., 0]
        I_ext_seq = u_seq[..., 1]

        return {
            "y_pred_mean": y_pred_mean,
            "z_traj": z_pred,
            "G_seq": G_seq,
            "X_seq": X_seq,
            "D_seq": D_seq,
            "I_ext_seq": I_ext_seq,
        }
        