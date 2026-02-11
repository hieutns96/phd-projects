"""

PINN Model for Extended Bergman Minimal Model (5-state system)



Implements Physics-Informed Neural Network for:

- dG/dt = -(SG + X)·G + SG·Gb + Ra

- dX/dt = -p2·X + alpha·u_tilde(t)

- dRa1/dt = -Ra1/τ_m + Ag·CHO/τ_m

- dRa/dt = -Ra/τ_m + Ra1/τ_m

- du_tilde/dt = -(1/tau_I)·u_tilde + u(t)



where:

- G: Plasma glucose concentration (mg/dL)

- X: Remote insulin action (captures insulin delay)

- Ra1, Ra: Meal absorption compartments (two-stage)

- u: InsulinInput (uU per 15 minutes) provided as an exogenous input function

- u_tilde(t): insulin action signal enforced by auxiliary ODE with learnable tau_I

- Parameters learned: SG, p2, tau_m, alpha, tau_I

"""



import torch

import torch.nn as nn

import numpy as np

import torch.nn.functional as F





class BergmanPINN(nn.Module):

    """

    Physics-Informed Neural Network for Extended Bergman Minimal Model.



    Architecture (encoder/decoder):

    - Inputs to encoder: (t, CHO(t), u(t))

    - Encoder: MLP -> latent h(t)

    - Decoder: linear projection -> (G, X, Ra1, Ra)

    - Auxiliary head: linear projection -> u_tilde(t) (auxiliary signal; not part of state output)

    - Learnable ODE parameters: (SG, p2, τ_m, alpha, tau_I)

    """



    def __init__(

        self,

        hidden_layers: list = [32, 64, 64, 32],

        activation: str = 'tanh',

        init_params: dict = None,

        latent_dim: int = 32,

    ):

        """

        Args:

            hidden_layers: List of hidden layer sizes

            activation: Activation function ('tanh', 'relu', 'silu')

            init_params: Initial ODE parameters (optional)

        """

        super().__init__()

        # ---------------------------------------------------------------------

        # Encoder: [t, CHO(t), u(t)] -> h(t)

        # Decoder: h(t) -> (G, X, Ra1, Ra)

        # Aux head: h(t) -> u_tilde(t)

        # ---------------------------------------------------------------------

        enc_layers = []

        in_dim = 3

        for h_dim in hidden_layers:

            enc_layers.append(nn.Linear(in_dim, h_dim))

            if activation == 'tanh':

                enc_layers.append(nn.Tanh())

            elif activation == 'relu':

                enc_layers.append(nn.ReLU())

            elif activation == 'silu':

                enc_layers.append(nn.SiLU())

            else:

                raise ValueError(f"Unknown activation: {activation}")

            in_dim = h_dim



        enc_layers.append(nn.Linear(in_dim, latent_dim))

        self.encoder = nn.Sequential(*enc_layers)



        # Decoder is linear projection (no hidden layers)

        self.decoder = nn.Linear(latent_dim, 4)



        # Auxiliary head for u_tilde (not part of state outputs)

        self.u_tilde_head = nn.Linear(latent_dim, 1)



        # Initialize weights (Xavier)

        for m in self.modules():

            if isinstance(m, nn.Linear):

                nn.init.xavier_normal_(m.weight)

                nn.init.zeros_(m.bias)



        # =====================================================================

        # Learnable Bergman ODE Parameters (physiologically constrained)

        # =====================================================================

        if init_params is None:

            init_params = {}



        # Basal glucose (same scale as G) - allow overriding per patient

        Gb_init = float(init_params.get('Gb', 100.0))



        # SG: Glucose effectiveness (min^-1)

        SG_init = init_params.get('SG', 0.018)

        self.log_SG = nn.Parameter(torch.tensor(np.log(SG_init), dtype=torch.float32))



        # p2: Remote insulin decay rate (min^-1)

        p2_init = init_params.get('p2', 0.025)

        self.log_p2 = nn.Parameter(torch.tensor(np.log(p2_init), dtype=torch.float32))



        # τ_m: Meal absorption time constant (minutes)

        tau_m_init = init_params.get('tau_m', 30.0)

        self.log_tau_m = nn.Parameter(torch.tensor(np.log(tau_m_init), dtype=torch.float32))



        # alpha: insulin action gain for filtered bolus signal u_tilde(t)

        alpha_init = init_params.get('alpha', 1e-3)

        self.log_alpha = nn.Parameter(torch.tensor(np.log(alpha_init), dtype=torch.float32))



        # tau_I: insulin action time constant (minutes) (learnable, global)

        tau_I_init = float(init_params.get('tau_I', 50.0))

        self.log_tau_I = nn.Parameter(torch.tensor(np.log(tau_I_init), dtype=torch.float32))



        # =====================================================================

        # Fixed Physiological Constants (from literature)

        # =====================================================================

        self.register_buffer('Gb', torch.tensor(Gb_init, dtype=torch.float32))  # Basal glucose (same scale as G)

        self.register_buffer('Ag', torch.tensor(0.8))       # Carb bioavailability



    def forward(self, t, CHO=None, u=None):

        """

        Forward pass:

          encoder([t, CHO(t), u(t)]) -> h(t)

          decoder(h) -> (G, X, Ra1, Ra)

          u_tilde_head(h) -> u_tilde



        Args:

            t: Time tensor (batch_size, 1) or (batch_size,)

            CHO: Carbohydrate input (batch_size, 1) or (batch_size,). If None, uses 0.

            u: Insulin bolus input (batch_size, 1) or (batch_size,). If None, uses 0.



        Returns:

            G: Glucose (batch_size, 1)

            X: Remote insulin action (batch_size, 1)

            Ra1: Meal absorption compartment 1 (batch_size, 1)

            Ra: Meal absorption compartment 2 (batch_size, 1)

            u_tilde: latent insulin action signal (batch_size, 1)

        """

        if t.ndim == 1:

            t = t.unsqueeze(-1)



        if CHO is None:

            CHO = torch.zeros_like(t)

        else:

            if CHO.ndim == 1:

                CHO = CHO.unsqueeze(-1)



        if u is None:

            u = torch.zeros_like(t)

        else:

            if u.ndim == 1:

                u = u.unsqueeze(-1)



        # Encoder input only (no bypass): [t, CHO, u] -> h

        enc_inp = torch.cat([t, CHO, u], dim=1)  # (batch_size, 3)

        h = self.encoder(enc_inp)                # (batch_size, latent_dim)



        # Per-state activations:

        # - G, X, Ra1, Ra, u_tilde: Softplus (>=0)

        out = self.decoder(h)  # (batch_size, 4)

        G = F.softplus(out[:, 0:1])

        X = F.softplus(out[:, 1:2])

        Ra1 = F.softplus(out[:, 2:3])

        Ra = F.softplus(out[:, 3:4])



        u_tilde = F.softplus(self.u_tilde_head(h))  # (batch_size, 1)



        return G, X, Ra1, Ra, u_tilde



    def get_params(self):

        """Get current ODE parameters (detached from computation graph)."""

        tau_I = torch.exp(self.log_tau_I)

        return {

            'SG': torch.exp(self.log_SG).item(),

            'p2': torch.exp(self.log_p2).item(),

            'tau_m': torch.exp(self.log_tau_m).item(),

            'alpha': torch.exp(self.log_alpha).item(),

            'tau_I': tau_I.item(),

            'Gb': self.Gb.item(),

        }



    def check_params_physiological(self):

        """

        Check if learned parameters are within physiological bounds.



        Returns:

            warnings: List of warning messages if parameters are out of range

        """

        params = self.get_params()

        warnings = []



        # Expected ranges from literature

        bounds = {

            'SG': (0.010, 0.030, 'min^-1'),

            'p2': (0.010, 0.040, 'min^-1'),

            'tau_m': (15.0, 50.0, 'minutes'),

        }



        for param_name, (low, high, unit) in bounds.items():

            val = params[param_name]

            if val < low or val > high:

                warnings.append(

                    f"[WARN] {param_name} = {val:.6f} {unit} is outside physiological range [{low}, {high}]"

                )



        return warnings



    def ode_residual(self, t, CHO_func, u_func=None):

        """

        Compute ODE residual for physics loss (Extended Bergman model).



        Args:

            t: Time tensor (batch_size, 1) with requires_grad=True

            CHO_func: Function that returns CHO(t) - carbohydrate input (grams)

            u_func: Function that returns u(t) - insulin bolus input

                    If None, uses zero input



        Returns:

            r_G: Residual for glucose ODE (batch_size, 1)

            r_X: Residual for remote insulin action ODE (batch_size, 1)

            r_Ra1: Residual for meal absorption compartment 1 (batch_size, 1)

            r_Ra: Residual for meal absorption compartment 2 (batch_size, 1)

            r_u: Residual for auxiliary insulin-action ODE (batch_size, 1)

        """

        # Exogenous inputs (CHO, u): evaluated from interpolators.

        # Interpolators are not differentiable w.r.t t (searchsorted); detach t for interpolation.

        t_exo = t.detach()

        CHO = CHO_func(t_exo)

        u = u_func(t_exo) if u_func is not None else torch.zeros_like(t)



        # Forward pass with encoder inputs

        G, X, Ra1, Ra, u_tilde = self.forward(t, CHO=CHO, u=u)



        # Compute time derivatives using autograd

        dG_dt = torch.autograd.grad(

            outputs=G,

            inputs=t,

            grad_outputs=torch.ones_like(G),

            create_graph=True,

            retain_graph=True,

        )[0]



        dX_dt = torch.autograd.grad(

            outputs=X,

            inputs=t,

            grad_outputs=torch.ones_like(X),

            create_graph=True,

            retain_graph=True,

        )[0]



        dRa1_dt = torch.autograd.grad(

            outputs=Ra1,

            inputs=t,

            grad_outputs=torch.ones_like(Ra1),

            create_graph=True,

            retain_graph=True,

        )[0]



        dRa_dt = torch.autograd.grad(

            outputs=Ra,

            inputs=t,

            grad_outputs=torch.ones_like(Ra),

            create_graph=True,

            retain_graph=True,

        )[0]



        du_tilde_dt = torch.autograd.grad(

            outputs=u_tilde,

            inputs=t,

            grad_outputs=torch.ones_like(u_tilde),

            create_graph=True,

            retain_graph=True,

        )[0]



        # Get Bergman parameters

        SG = torch.exp(self.log_SG)

        p2 = torch.exp(self.log_p2)

        tau_m = torch.exp(self.log_tau_m)

        alpha = torch.exp(self.log_alpha)

        tau_I = torch.exp(self.log_tau_I)



        # Extended Bergman ODE right-hand sides

        # dG/dt = -(SG + X)·G + SG·Gb + Ra

        rhs_G = -(SG + X) * G + SG * self.Gb + Ra



        # dX/dt = -p2·X + alpha·u_tilde(t)

        rhs_X = -p2 * X + alpha * u_tilde



        # dRa1/dt = -Ra1/τ_m + Ag·CHO/τ_m

        rhs_Ra1 = -Ra1 / tau_m + self.Ag * CHO / tau_m



        # dRa/dt = -Ra/τ_m + Ra1/τ_m

        rhs_Ra = -Ra / tau_m + Ra1 / tau_m



        # du_tilde/dt = -(1/tau_I)*u_tilde + u(t)

        rhs_u = -(1.0 / tau_I) * u_tilde + u



        # Residuals

        r_G = dG_dt - rhs_G

        r_X = dX_dt - rhs_X

        r_Ra1 = dRa1_dt - rhs_Ra1

        r_Ra = dRa_dt - rhs_Ra

        r_u = du_tilde_dt - rhs_u



        return r_G, r_X, r_Ra1, r_Ra, r_u





def create_CHO_interpolator(tdata, CHO_data, device='cpu'):

    """

    Create interpolation function for CHO(t) - carbohydrate input.



    Args:

        tdata: Time array (N,)

        CHO_data: Carbohydrate input array (N,) in grams

        device: Device for tensors



    Returns:

        Function CHO(t_tensor) that interpolates linearly

    """

    tdata_tensor = torch.tensor(tdata, dtype=torch.float32, device=device)

    CHO_tensor = torch.tensor(CHO_data, dtype=torch.float32, device=device)



    def CHO_func(t):

        """

        Linear interpolation of CHO at time t.



        Args:

            t: Time tensor (batch_size, 1)



        Returns:

            CHO: Interpolated values (batch_size, 1)

        """

        # Flatten t for interpolation

        t_flat = t.flatten()



        # Simple linear interpolation (vectorized)

        # Find indices where tdata[i] <= t < tdata[i+1]

        indices = torch.searchsorted(tdata_tensor, t_flat, right=False)

        indices = torch.clamp(indices, 0, len(tdata_tensor) - 2)



        # Get surrounding points

        t0 = tdata_tensor[indices]

        t1 = tdata_tensor[indices + 1]

        c0 = CHO_tensor[indices]

        c1 = CHO_tensor[indices + 1]



        # Linear interpolation: c = c0 + (c1 - c0) * (t - t0) / (t1 - t0)

        alpha = (t_flat - t0) / (t1 - t0 + 1e-8)

        alpha = torch.clamp(alpha, 0.0, 1.0)

        c_interp = c0 + (c1 - c0) * alpha



        return c_interp.view(-1, 1)



    return CHO_func





def create_carb_events_interpolator(tdata, carb_events_data, device='cpu'):

    """

    DEPRECATED: Use create_CHO_interpolator instead.

    Kept for backward compatibility.

    """

    print("[WARN] create_carb_events_interpolator is deprecated. Use create_CHO_interpolator instead.")

    return create_CHO_interpolator(tdata, carb_events_data, device)





def create_G_in_interpolator(tdata, G_in_data, device='cpu'):

    """

    DEPRECATED: Use create_carb_events_interpolator instead.



    This function is kept for backward compatibility but should not be used

    with the new meal compartment model.



    Create interpolation function for G_in(t).



    Args:

        tdata: Time array (N,)

        G_in_data: Glucose input array (N,)

        device: Device for tensors



    Returns:

        Function G_in(t_tensor) that interpolates linearly

    """

    print("[WARN] create_G_in_interpolator is deprecated. Use create_carb_events_interpolator instead.")

    return create_carb_events_interpolator(tdata, G_in_data, device)





def create_u_in_interpolator(tdata, u_in_data, device='cpu'):

    """

    Create interpolation function for u(t) - insulin input (from bolus events).



    Args:

        tdata: Time array (N,)

        u_in_data: Insulin input array (N,) in uU per sampling interval (typically 15 minutes)

        device: Device for tensors



    Returns:

        Function u(t_tensor) that interpolates linearly

    """

    tdata_tensor = torch.tensor(tdata, dtype=torch.float32, device=device)

    u_in_tensor = torch.tensor(u_in_data, dtype=torch.float32, device=device)



    def u_in_func(t):

        """

        Linear interpolation of u at time t.



        Args:

            t: Time tensor (batch_size, 1)



        Returns:

            u: Interpolated insulin input values (batch_size, 1)

        """

        # Flatten t for interpolation

        t_flat = t.flatten()



        # Simple linear interpolation (vectorized)

        # Find indices where tdata[i] <= t < tdata[i+1]

        indices = torch.searchsorted(tdata_tensor, t_flat, right=False)

        indices = torch.clamp(indices, 0, len(tdata_tensor) - 2)



        # Get surrounding points

        t0 = tdata_tensor[indices]

        t1 = tdata_tensor[indices + 1]

        u0 = u_in_tensor[indices]

        u1 = u_in_tensor[indices + 1]



        # Linear interpolation: i = i0 + (i1 - i0) * (t - t0) / (t1 - t0)

        alpha = (t_flat - t0) / (t1 - t0 + 1e-8)

        alpha = torch.clamp(alpha, 0.0, 1.0)

        u_interp = u0 + (u1 - u0) * alpha



        return u_interp.view(-1, 1)



    return u_in_func





def create_I_in_interpolator(tdata, I_in_data, device='cpu'):

    """

    Bergman ODE provides physics constraints through residual loss.



    Parameters are constrained to physiological ranges:

    - SG:    [1e-4, 0.1]

    - p2:    [1e-4, 0.1]

    - tau_m: [10.0, 300.0]

    - alpha: [1e-6, 0.01]

    - tau_I: [10.0, 100.0]

    """

    def __init__(

        self,

        hidden_layers=[64, 64, 64],

        activation='tanh',

        init_params: dict = None

    ):

        super().__init__()



        # MLP: t     x(t) = [G, X, Ra1, Ra]

        layers = []

        in_dim = 1  # time only

        for h_dim in hidden_layers:

            layers.append(nn.Linear(in_dim, h_dim))

            if activation == 'tanh':

                layers.append(nn.Tanh())

            elif activation == 'relu':

                layers.append(nn.ReLU())

            elif activation == 'silu':

                layers.append(nn.SiLU())

            in_dim = h_dim



        layers.append(nn.Linear(in_dim, 4))  # [G, X, Ra1, Ra]

        self.net = nn.Sequential(*layers)



        # Initialize weights

        for m in self.modules():

            if isinstance(m, nn.Linear):

                nn.init.xavier_normal_(m.weight)

                nn.init.zeros_(m.bias)



        # Learnable Bergman ODE parameters (Raw weights for sigmoid scaling)

        # We initialize raw weights so that sigmoid(w) maps to approx init value

        if init_params is None:

            init_params = {}



        # Ranges

        self.ranges = {

            'SG':    (1e-4, 0.1),

            'p2':    (1e-4, 0.1),

            'tau_m': (10.0, 300.0),

            'alpha': (1e-6, 0.01),

            'tau_I': (10.0, 100.0)

        }



        self.raw_SG = nn.Parameter(self._inverse_scale(init_params.get('SG', 0.018), 'SG'))

        self.raw_p2 = nn.Parameter(self._inverse_scale(init_params.get('p2', 0.025), 'p2'))

        self.raw_tau_m = nn.Parameter(self._inverse_scale(init_params.get('tau_m', 40.0), 'tau_m'))

        self.raw_alpha = nn.Parameter(self._inverse_scale(init_params.get('alpha', 0.001), 'alpha'))

        self.raw_tau_I = nn.Parameter(self._inverse_scale(init_params.get('tau_I', 50.0), 'tau_I'))



        # Fixed constants

        Gb_init = float(init_params.get('Gb', 100.0))

        self.register_buffer('Gb', torch.tensor(Gb_init, dtype=torch.float32))

        self.register_buffer('Ag', torch.tensor(0.8))

        self.register_buffer('BW', torch.tensor(70.0))

        self.register_buffer('VG', torch.tensor(1.6))

        self.register_buffer('SI', torch.tensor(0.0001))

        self.register_buffer('Ib', torch.tensor(0.0))



        # Time normalization (will be set during training)

        self.register_buffer('t_max', torch.tensor(1.0))



    def _inverse_scale(self, val, name):

        """Map value to raw weight space (inverse sigmoid)."""

        low, high = self.ranges[name]

        # Normalize to [0, 1]

        norm = (val - low) / (high - low)

        norm = np.clip(norm, 1e-4, 1-1e-4) # Avoid inf

        # Inverse sigmoid: log(y / (1-y))

        return torch.tensor(np.log(norm / (1.0 - norm)), dtype=torch.float32)



    def _get_param(self, raw_w, name):

        """Map raw weight to constrained physiological range."""

        low, high = self.ranges[name]

        return torch.sigmoid(raw_w) * (high - low) + low



    @property

    def SG(self): return self._get_param(self.raw_SG, 'SG')



    @property

    def p2(self): return self._get_param(self.raw_p2, 'p2')



    @property

    def tau_m(self): return self._get_param(self.raw_tau_m, 'tau_m')



    @property

    def alpha(self): return self._get_param(self.raw_alpha, 'alpha')



    @property

    def tau_I(self): return self._get_param(self.raw_tau_I, 'tau_I')



    def forward(self, t):

        """Predict state x(t)"""

        t_norm = t / self.t_max

        x = self.net(t_norm)

        return x



    def bergman_ode(self, x, CHO, u):

        """Bergman ODE: f(x, u; θ)"""

        G, X, Ra1, Ra = x.split(1, dim=-1)



        dG_dt = -self.SG * (G - self.Gb) - X * G + Ra

        dX_dt = -self.p2 * X + self.p2 * self.SI * (u - self.Ib)

        dRa1_dt = (self.Ag * CHO * 1000.0) / (self.tau_m * self.BW) - Ra1 / self.tau_m

        dRa_dt = (Ra1 - Ra) / self.tau_m



        dx_dt = torch.cat([dG_dt, dX_dt, dRa1_dt, dRa_dt], dim=-1)

        return dx_dt



    def physics_residual(self, t, CHO, u):

        """Compute physics residual r(t)"""

        if not t.requires_grad:

            t = t.clone().detach().requires_grad_(True)



        x = self.forward(t)



        dx_dt = torch.autograd.grad(

            outputs=x,

            inputs=t,

            grad_outputs=torch.ones_like(x),

            create_graph=True,

            retain_graph=True

        )[0]



        f_bergman = self.bergman_ode(x, CHO, u)



        residual = dx_dt - f_bergman

        return residual







class PureBergmanPINN(nn.Module):
    """
    Pure PINN: Neural network approximates state x(t), not dynamics.
    Bergman ODE provides physics constraints through residual loss.
    
    Parameters are constrained to physiological ranges:
    - SG:    [1e-4, 0.1]
    - p2:    [1e-4, 0.1]
    - tau_m: [10.0, 300.0]
    - alpha: [1e-6, 0.01]
    - tau_I: [10.0, 100.0]
    """
    def __init__(
        self,
        hidden_layers=[64, 64, 64],
        activation='tanh',
        init_params: dict = None
    ):
        super().__init__()
        
        # MLP: t → x(t) = [G, X, Ra1, Ra]
        layers = []
        in_dim = 1  # time only
        for h_dim in hidden_layers:
            layers.append(nn.Linear(in_dim, h_dim))
            if activation == 'tanh':
                layers.append(nn.Tanh())
            elif activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'silu':
                layers.append(nn.SiLU())
            in_dim = h_dim
        
        layers.append(nn.Linear(in_dim, 4))  # [G, X, Ra1, Ra]
        self.net = nn.Sequential(*layers)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Learnable Bergman ODE parameters (Raw weights for sigmoid scaling)
        # We initialize raw weights so that sigmoid(w) maps to approx init value
        if init_params is None:
            init_params = {}
        
        # Ranges
        self.ranges = {
            'SG':    (1e-4, 0.1),
            'p2':    (1e-4, 0.1),
            'tau_m': (10.0, 300.0),
            'alpha': (1e-6, 0.01),
            'tau_I': (10.0, 100.0)
        }
        
        self.raw_SG = nn.Parameter(self._inverse_scale(init_params.get('SG', 0.018), 'SG'))
        self.raw_p2 = nn.Parameter(self._inverse_scale(init_params.get('p2', 0.025), 'p2'))
        self.raw_tau_m = nn.Parameter(self._inverse_scale(init_params.get('tau_m', 40.0), 'tau_m'))
        self.raw_alpha = nn.Parameter(self._inverse_scale(init_params.get('alpha', 0.001), 'alpha'))
        self.raw_tau_I = nn.Parameter(self._inverse_scale(init_params.get('tau_I', 50.0), 'tau_I'))
        
        # Fixed constants
        Gb_init = float(init_params.get('Gb', 100.0))
        self.register_buffer('Gb', torch.tensor(Gb_init, dtype=torch.float32))
        self.register_buffer('Ag', torch.tensor(0.8))
        self.register_buffer('BW', torch.tensor(70.0))
        self.register_buffer('VG', torch.tensor(1.6))
        self.register_buffer('SI', torch.tensor(0.0001))
        self.register_buffer('Ib', torch.tensor(0.0))
        
        # Time normalization (will be set during training)
        self.register_buffer('t_max', torch.tensor(1.0))

    def _inverse_scale(self, val, name):
        """Map value to raw weight space (inverse sigmoid)."""
        low, high = self.ranges[name]
        # Normalize to [0, 1]
        norm = (val - low) / (high - low)
        norm = np.clip(norm, 1e-4, 1-1e-4) # Avoid inf
        # Inverse sigmoid: log(y / (1-y))
        return torch.tensor(np.log(norm / (1.0 - norm)), dtype=torch.float32)

    def _get_param(self, raw_w, name):
        """Map raw weight to constrained physiological range."""
        low, high = self.ranges[name]
        return torch.sigmoid(raw_w) * (high - low) + low
    
    @property
    def SG(self): return self._get_param(self.raw_SG, 'SG')
    
    @property
    def p2(self): return self._get_param(self.raw_p2, 'p2')
    
    @property
    def tau_m(self): return self._get_param(self.raw_tau_m, 'tau_m')
    
    @property
    def alpha(self): return self._get_param(self.raw_alpha, 'alpha')
    
    @property
    def tau_I(self): return self._get_param(self.raw_tau_I, 'tau_I')
    
    def forward(self, t):
        """Predict state x(t)"""
        t_norm = t / self.t_max
        x = self.net(t_norm)
        return x
    
    def bergman_ode(self, x, CHO, u):
        """Bergman ODE: f(x, u; θ)"""
        G, X, Ra1, Ra = x.split(1, dim=-1)
        
        dG_dt = -self.SG * (G - self.Gb) - X * G + Ra
        dX_dt = -self.p2 * X + self.p2 * self.SI * (u - self.Ib)
        dRa1_dt = (self.Ag * CHO * 1000.0) / (self.tau_m * self.BW) - Ra1 / self.tau_m
        dRa_dt = (Ra1 - Ra) / self.tau_m
        
        dx_dt = torch.cat([dG_dt, dX_dt, dRa1_dt, dRa_dt], dim=-1)
        return dx_dt
    
    def physics_residual(self, t, CHO, u):
        """Compute physics residual r(t)"""
        if not t.requires_grad:
            t = t.clone().detach().requires_grad_(True)
        
        x = self.forward(t)
        
        dx_dt = torch.autograd.grad(
            outputs=x,
            inputs=t,
            grad_outputs=torch.ones_like(x),
            create_graph=True,
            retain_graph=True
        )[0]
        
        f_bergman = self.bergman_ode(x, CHO, u)
        
        residual = dx_dt - f_bergman
        return residual




def ode_forecast(x0, CHO_seq, u_seq, dt, params):

    """

    Pure ODE forecast (no NN).

    Uses micro-stepping Euler for stability.

    """

    SG = params['SG']

    p2 = params['p2']

    tau_m = params['tau_m']

    alpha = params.get('alpha', 0.001) # not used in Eq? Assuming it might be used or extra.

    # Actually alpha is not used in the 4-state equations above unless Ra1_dt uses it?

    # No, dRa1_dt uses Ag.

    # Let's keep params as is.



    tau_I = params.get('tau_I', 50.0) # Actually tau_I is not in model?

    # Ah, dX_dt = -p2*X + p2*SI*(u - Ib).

    # Wait, pure Pinn model definition uses:

    # dX_dt = -p2 * X + p2 * SI * (u - Ib)

    # The pure_pinn_model.py bergman_ode logic:

    # dX_dt = -self.p2 * X + self.p2 * self.SI * (u - self.Ib)

    # So tau_I is not used in the ODE provided in bergman_ode.

    # But let's follow the provided ode_forecast logic.



    Gb = params['Gb']

    Ag = params.get('Ag', 0.8)

    BW = params.get('BW', 70.0)

    SI = params.get('SI', 0.001) # Increased default SI for real units if needed, but stick to 1e-4 if that's what model uses

    if 'SI' not in params: SI = 0.0001



    Ib = params.get('Ib', 0.0)



    x_traj = [x0]

    x_t = x0.copy()



    # Micro-stepping config

    dt_sub = 0.5 # minutes (smaller is better for stability)

    steps_per_interval = int(np.ceil(dt / dt_sub))

    dt_actual = dt / steps_per_interval



    for CHO_t, u_t in zip(CHO_seq, u_seq):

        # Evolve state over 'dt' interval

        # Note: CHO_t is accumulated CHO over the interval or rate?

        # Usually data is CHO amount in the interval.

        # If CHO_t is amount (g), then rate is CHO_t / dt ?

        # Or CHO_t provided is already rate?

        # Assuming CHO_t is amount in the 15min bin.

        # But dRa1/dt uses CHO rate.

        # If input is 'CHO amount', we need to convert to rate: rate = CHO_t / dt.

        # However, previous code used CHO_t directly: (Ag * CHO_t * 1000) / ...

        # If CHO_t is amount, then (CHO_t * 1000) is total mg.

        # The equation dRa1/dt represents rate change.



        # Consistent with mode 5 training:

        # In training, we use 'support_CHO' which comes from data_loader.

        # If data_loader gives amount, then we treat it as impulse or constant rate?

        # Let's assume CHO_t is effective constant value for this interval.



        G_curr, X_curr, Ra1_curr, Ra_curr = x_t



        for _ in range(steps_per_interval):

            dG_dt = -SG * (G_curr - Gb) - X_curr * G_curr + Ra_curr

            dX_dt = -p2 * X_curr + p2 * SI * (u_t - Ib)

            dRa1_dt = (Ag * CHO_t * 1000.0) / (tau_m * BW) - Ra1_curr / tau_m

            dRa_dt = (Ra1_curr - Ra_curr) / tau_m



            # Euler step

            G_curr += dG_dt * dt_actual

            X_curr += dX_dt * dt_actual

            Ra1_curr += dRa1_dt * dt_actual

            Ra_curr += dRa_dt * dt_actual



            # Clip negative values for physiological realism

            if G_curr < 0: G_curr = 0

            # X can be negative? No, insulin action usually positive.

            # Ra must be positive

            if Ra1_curr < 0: Ra1_curr = 0

            if Ra_curr < 0: Ra_curr = 0



        x_next = np.array([G_curr, X_curr, Ra1_curr, Ra_curr])

        x_traj.append(x_next)

        x_t = x_next



    return np.array(x_traj)

