"""
Patch file to add visualization capabilities to evaluate_personalize.py
"""

# ADD THESE IMPORTS after line 30:
"""
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
"""

# ADD THESE FUNCTIONS after line 367 (after evaluate_patient_model function):

"""
# =============================================================================
# Step 3.5: Visualization Functions for Paper
# =============================================================================
def plot_patient_mae_analysis(
    patient_id: str,
    preds: np.ndarray,
    targets: np.ndarray,
    horizons: List[int],
    patient_dir: str,
    figsize: Tuple[int, int] = (15, 12)
):
    ""
    Create comprehensive MAE analysis plots for a patient.
    
    Args:
        patient_id: Patient identifier
        preds: Predictions array (N, len(horizons))
        targets: Ground truth array (N, len(horizons))
        horizons: Prediction horizons in minutes
        patient_dir: Directory to save plots
        figsize: Figure size
    ""
    n_horizons = len(horizons)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl", n_horizons)
    
    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    
    # 1. MAE bar chart
    ax1 = plt.subplot(2, 3, 1)
    mae_values = [mae(preds[:, i], targets[:, i]) for i in range(n_horizons)]
    bars = ax1.bar([f'{h}min' for h in horizons], mae_values, color=sns.color_palette("husl", n_horizons))
    ax1.set_title(f'MAE by Horizon - Patient {patient_id}', fontsize=14, fontweight='bold')
    ax1.set_ylabel('MAE (mg/dL)', fontsize=12)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, mae_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Scatter plots for key horizons (15, 30, 60, 90 min)
    key_horizons = [15, 30, 60, 90]
    plot_positions = [(0, 1), (0, 2), (1, 1), (1, 2)]  # subplot positions
    
    for i, h in enumerate(key_horizons):
        if h in horizons:
            idx = horizons.index(h)
            ax = plt.subplot2grid((2, 3), plot_positions[i])
            
            pred_vals = preds[:, idx]
            targ_vals = targets[:, idx]
            
            # Scatter plot
            ax.scatter(targ_vals, pred_vals, alpha=0.6, s=20, label=f'{h}min')
            
            # Perfect prediction line
            min_val = min(pred_vals.min(), targ_vals.min())
            max_val = max(pred_vals.max(), targ_vals.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1, label='Perfect prediction')
            
            # Best fit line
            slope, intercept, r_value, _, _ = linregress(targ_vals, pred_vals)
            fit_line = slope * np.array([min_val, max_val]) + intercept
            ax.plot([min_val, max_val], fit_line, 'g-', linewidth=1, 
                   label=f'Best fit (R²={r_value**2:.3f})')
            
            ax.set_xlabel('Ground Truth (mg/dL)', fontsize=10)
            ax.set_ylabel('Prediction (mg/dL)', fontsize=10)
            ax.set_title(f'Scatter Plot - {h} min Horizon', fontsize=12, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
    
    # 3. MAE distribution histogram (aggregated across all horizons)
    ax5 = plt.subplot(2, 3, 6)
    all_errors = np.abs(preds - targets).flatten()
    ax5.hist(all_errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax5.axvline(np.mean(all_errors), color='red', linestyle='--', linewidth=2, 
                label=f'Mean MAE: {np.mean(all_errors):.1f}')
    ax5.set_xlabel('Absolute Error (mg/dL)', fontsize=10)
    ax5.set_ylabel('Frequency', fontsize=10)
    ax5.set_title('MAE Distribution (All Horizons)', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(patient_dir, f'mae_analysis_{patient_id}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_aggregate_mae_comparison(
    all_metrics: List[Dict],
    horizons: List[int],
    results_dir: str
):
    ""
    Create aggregate MAE comparison plots across all patients.
    
    Args:
        all_metrics: List of metrics dictionaries for each patient
        horizons: Prediction horizons
        results_dir: Directory to save plots
    ""
    # Extract MAE data
    patient_ids = [m['patient_id'] for m in all_metrics]
    mae_data = {h: [m[f'mae_{h}min'] for m in all_metrics] for h in horizons}
    
    # Set style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Box plot of MAE by horizon
    ax1 = axes[0]
    box_data = [mae_data[h] for h in horizons]
    bp = ax1.boxplot(box_data, labels=[f'{h}min' for h in horizons], patch_artist=True)
    
    # Color boxes
    colors = sns.color_palette("husl", len(horizons))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.set_title('MAE Distribution by Horizon (All Patients)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('MAE (mg/dL)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # 2. Patient-wise MAE comparison
    ax2 = axes[1]
    x_pos = np.arange(len(patient_ids))
    width = 0.8 / len(horizons)
    
    for i, h in enumerate(horizons):
        ax2.bar(x_pos + i*width, mae_data[h], width, 
               label=f'{h}min', color=colors[i], alpha=0.8)
    
    ax2.set_xlabel('Patients', fontsize=12)
    ax2.set_ylabel('MAE (mg/dL)', fontsize=12)
    ax2.set_title('Per-Patient MAE Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_pos + width * (len(horizons)-1) / 2)
    ax2.set_xticklabels(patient_ids, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'aggregate_mae_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
"""

# MODIFY MAIN FUNCTION - Add these lines after line 544 (after printing patient metrics):

"""
        # Generate visualization for this patient
        print(f"  Generating MAE analysis plots...")
        plot_patient_mae_analysis(
            patient_id=patient_id,
            preds=preds,
            targets=targs,
            horizons=window_params['prediction_horizons'],
            patient_dir=patient_dir
        )
        print(f"  ✓ Plots saved to {patient_dir}")
"""

# ADD THESE LINES at the end of main function (before final print statements):

"""
    # Generate aggregate visualization
    print(f"\nGenerating aggregate MAE comparison plots...")
    plot_aggregate_mae_comparison(
        all_metrics=all_metrics,
        horizons=window_params['prediction_horizons'],
        results_dir=args.results_dir
    )
    print(f"✓ Aggregate plots saved to {args.results_dir}")
"""