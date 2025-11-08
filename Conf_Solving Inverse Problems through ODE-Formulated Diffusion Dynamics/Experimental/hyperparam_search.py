import os
import time
import numpy as np

from inverse_estimation import (
    loss_L2_TV,
    estimate_parameters,
    simulate_model,
    t_data,
    G_data,
    G_input,
)
from evaluation_metrics import calculate_metrics


def format_params(params):
    arr = np.asarray(params, dtype=float)
    return "[" + ", ".join(f"{v:.8g}" for v in arr) + "]"


def _write_and_sync(log_f, text: str):
    log_f.write(text)
    log_f.flush()
    try:
        os.fsync(log_f.fileno())
    except OSError:
        pass


def evaluate_and_log(log_f, tag, theta, lam, penalty_weight, lower_penalty_weight):
    start_eval = time.time()
    G_fit = simulate_model(theta, t_data, G_input)
    metrics = calculate_metrics(G_data, G_fit)
    eval_time = time.time() - start_eval

    mae = metrics.get('MAE', np.inf)
    r2 = metrics.get('R²', -np.inf)

    _write_and_sync(log_f, f"\n=== {tag} ===\n")
    _write_and_sync(log_f, f"lambda: {lam}\n")
    _write_and_sync(log_f, f"penalty_weight: {penalty_weight}\n")
    _write_and_sync(log_f, f"lower_penalty_weight: {lower_penalty_weight}\n")
    _write_and_sync(log_f, f"Estimated params: {format_params(theta)}\n")
    _write_and_sync(log_f, f"MAE: {mae:.6f}, R²: {r2:.6f}\n")
    _write_and_sync(log_f, f"Eval time (s): {eval_time:.3f}\n")

    return mae, r2, metrics


def run():
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, 'fine_tune_log.txt')

    lam_grid = [0.5, 0.3, 0.2, 0.1, 0.05, 0.01, 0.03, 0.005]
    penalty_grid = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]

    # Initial parameter values: [d_G, d_I, v_G, v_I, c, a, n, m, mu_G, mu_I]
    x0 = [0.0013, 0.00018, 0.05, 0.05, 0.0005, 6.27, 2.0, 150.0, 0.015, 0.2]
    bounds = [(1e-8, None)] * len(x0)

    with open(log_path, 'a', encoding='utf-8') as log_f:
        _write_and_sync(log_f, "\n\n#############################\n")
        _write_and_sync(log_f, "Hyperparameter Fine-Tuning Run\n")
        _write_and_sync(log_f, "#############################\n")

        # Phase 1: sweep lambda
        best_record = None  # (mae, -r2, lam, theta)
        for lam in lam_grid:
            start = time.time()
            theta = estimate_parameters(
                lambda p: loss_L2_TV(p, lam=lam),
                x0,
                method='L-BFGS-B',
                name=f'L2_TV_lam={lam}',
                bounds=bounds,
            )
            opt_time = time.time() - start

            _write_and_sync(log_f, f"\n--- Lambda sweep: lam={lam} ---\n")
            _write_and_sync(log_f, f"Optimize time (s): {opt_time:.3f}\n")
            mae, r2, _ = evaluate_and_log(
                log_f,
                tag='LambdaResult',
                theta=theta,
                lam=lam,
                penalty_weight=1e6,
                lower_penalty_weight=1e6,
            )

            key = (mae, -r2)
            if best_record is None or key < best_record[:2]:
                best_record = (mae, -r2, lam, theta)

        best_lam = best_record[2]
        best_theta_for_lam = best_record[3]
        _write_and_sync(log_f, f"\nBest lambda by (MAE asc, R² desc): lam={best_lam}\n")
        # Log and print best lambda parameters and metrics
        mae_bl, r2_bl, _ = evaluate_and_log(
            log_f,
            tag='BestLambdaSummary',
            theta=best_theta_for_lam,
            lam=best_lam,
            penalty_weight=1e6,
            lower_penalty_weight=1e6,
        )
        print(f"Best lambda: {best_lam} | MAE: {mae_bl:.6f} | R²: {r2_bl:.6f}")
        print(f"Best lambda params: {format_params(best_theta_for_lam)}")

        # Phase 2: sweep penalty weights together (same value for both)
        best_pen_record = None  # (mae, -r2, pen_val, theta)
        for val in penalty_grid:
            start = time.time()
            theta = estimate_parameters(
                lambda p: loss_L2_TV(p, lam=best_lam, penalty_weight=val, lower_penalty_weight=val),
                best_theta_for_lam,
                method='L-BFGS-B',
                name=f'L2_TV_lam={best_lam}_pen={val}',
                bounds=bounds,
            )
            opt_time = time.time() - start

            _write_and_sync(log_f, f"\n--- Penalty sweep: pen={val} ---\n")
            _write_and_sync(log_f, f"Optimize time (s): {opt_time:.3f}\n")
            mae_p, r2_p, _ = evaluate_and_log(
                log_f,
                tag='PenaltyResult',
                theta=theta,
                lam=best_lam,
                penalty_weight=val,
                lower_penalty_weight=val,
            )

            key_p = (mae_p, -r2_p)
            if best_pen_record is None or key_p < best_pen_record[:2]:
                best_pen_record = (mae_p, -r2_p, val, theta)

        # Summary for best penalties
        if best_pen_record is not None:
            best_pen = best_pen_record[2]
            best_theta_pen = best_pen_record[3]
            _write_and_sync(log_f, f"\nBest penalties (same for upper/lower): {best_pen}\n")
            mae_bp, r2_bp, _ = evaluate_and_log(
                log_f,
                tag='BestPenaltySummary',
                theta=best_theta_pen,
                lam=best_lam,
                penalty_weight=best_pen,
                lower_penalty_weight=best_pen,
            )
            print(f"Best penalties: {best_pen} | MAE: {mae_bp:.6f} | R²: {r2_bp:.6f}")
            print(f"Best penalty params: {format_params(best_theta_pen)}")


if __name__ == '__main__':
    run()


