"""
hyperparameter_tuning.py
----------------------------------------
Hyperparameter tuning script for inverse estimation.
Automatically searches for optimal lam and penalty_weight values.
----------------------------------------
Author: Hieu
"""
import time
import numpy as np
from scipy.optimize import minimize
from datetime import datetime
from multiprocessing import Pool, cpu_count
from inverse_estimation import loss_L2_TV, patien_name, simulate_model, t_data, G_data, G_input
from evaluation_metrics import calculate_metrics

# === Configuration ===
# Initial parameter values
x0 = [0.0013, 0.00018, 0.05, 0.05, 0.0005, 6.27, 2, 150, 0.015, 0.2]

# Lambda values to test (fixed to best-known value for Phase 2 rerun)
lam_values = [0.1]

# Physiological penalty weight (fixed for constraints on G and I)
phys_penalty_weight = 1e5


# Log file
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = f"results/hyperparameter_tuning_{patien_name}_{timestamp}.txt"

# Create results directory if needed
import os
os.makedirs("results", exist_ok=True)

def log_message(message, print_to_console=True):
    """Log message to file and optionally print to console"""
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(message + '\n')
    if print_to_console:
        print(message)

def optimize_and_evaluate(lam, penalty_weight, trial_name):
    """Run optimization and return result with success status and time."""
    start_time = time.time()
    
    def loss_func(params_vec):
        return loss_L2_TV(params_vec, lam=lam, penalty_weight=penalty_weight)
    
    try:
        res = minimize(
            loss_func,
            x0,
            method='Nelder-Mead',
            options={'xatol': 1e-4, 'fatol': 1e-4, 'maxfev': 6000, 'maxiter': 3500, 'adaptive': True}
        )
        
        elapsed_time = time.time() - start_time
        success = res.success
        theta = res.x
        
        # Calculate metrics
        try:
            G_fit, _ = simulate_model(theta, t_data, G_input)
            metrics = calculate_metrics(G_data, G_fit)
        except Exception as e:
            log_message(f"ERROR calculating metrics: {str(e)}")
            metrics = None
        
        # Log results
        log_message(f"Trial: {trial_name}")
        log_message(f"Status: {'SUCCESS' if success else 'FAILED'}")
        log_message(f"Time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        
        # Log parameters
        log_message(f"\nOptimized Parameters:")
        param_names = ['d_G', 'd_I', 'v_G', 'v_I', 'c', 'a', 'n', 'm', 'mu_G', 'mu_I']
        for name, val, init_val in zip(param_names, theta, x0):
            change_pct = ((val - init_val) / (init_val + 1e-10)) * 100
            log_message(f"  {name:6s}: {val:12.6e}  (init: {init_val:12.6e}, change: {change_pct:7.2f}%)")
        
        # Log metrics
        if metrics:
            log_message(f"\nMetrics:")
            log_message(f"  R²:          {metrics['R²']:.6f}")
            log_message(f"  MAE:         {metrics['MAE']:.4f} mg/dL")
            log_message(f"  RMSE:        {metrics['RMSE']:.4f} mg/dL")
            log_message(f"  MAPE:        {metrics['MAPE']:.4f} %")
            log_message(f"  Correlation: {metrics['Correlation']:.6f}")
            log_message(f"  Max Error:   {metrics['Max Error']:.4f} mg/dL")
        else:
            log_message("\nMetrics: ERROR - Could not calculate metrics")
        
        return {
            'theta': theta,
            'metrics': metrics,
            'success': success,
            'elapsed_time': elapsed_time
        }
        
    except Exception as e:
        elapsed_time = time.time() - start_time
        log_message(f"Trial: {trial_name}")
        log_message(f"Status: FAILED - {str(e)}")
        log_message(f"Time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        return {
            'theta': None,
            'success': False,
            'elapsed_time': elapsed_time
        }

# === Wrapper functions for parallel execution ===
def run_lambda_trial(lam):
    """Wrapper function for parallel lambda testing"""
    return optimize_and_evaluate(
        lam=lam,
        penalty_weight=phys_penalty_weight,
        trial_name=f"Lam_{lam}"
    )

# === Main hyperparameter tuning ===
if __name__ == "__main__":
    log_message("="*80)
    log_message("HYPERPARAMETER TUNING FOR INVERSE ESTIMATION")
    log_message(f"Patient: {patien_name}")
    log_message(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_message("="*80)
    
    # Run optimization
    if len(lam_values) == 1:
        best_lam = lam_values[0]
        result = optimize_and_evaluate(
            lam=best_lam,
            penalty_weight=phys_penalty_weight,
            trial_name=f"Lam_{best_lam}"
        )
    else:
        # Run lambda trials in parallel
        with Pool(processes=min(len(lam_values), cpu_count())) as pool:
            results = pool.map(run_lambda_trial, lam_values)
        # Just use first successful result or first result
        result = next((r for r in results if r.get('success')), results[0] if results else None)
    
    log_message("\n" + "="*80)
    log_message("TUNING COMPLETED")
    log_message("="*80)

