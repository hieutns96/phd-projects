"""
evaluation_metrics.py
----------------------------------------
Evaluation metrics for comparing model predictions with real data.
Common metrics used in glucose-insulin modeling and inverse problems.
----------------------------------------
Author: Hieu
"""
import numpy as np


def calculate_metrics(y_true, y_pred):
    """
    Calculate various metrics to evaluate model fit quality.
    
    Parameters:
    -----------
    y_true : array-like
        True/observed values
    y_pred : array-like
        Predicted/model values
    
    Returns:
    --------
    dict : Dictionary containing all calculated metrics
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # Remove any NaN or Inf values for calculation
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return {'error': 'No valid data points for calculation'}
    
    # Mean Absolute Error (MAE)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # Mean Squared Error (MSE)
    mse = np.mean((y_true - y_pred)**2)
    
    # Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mse)
    
    # Mean Absolute Percentage Error (MAPE) - handle division by zero
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    
    # R-squared (Coefficient of Determination)
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1 - (ss_res / (ss_tot + 1e-10))
    
    # Pearson Correlation Coefficient
    correlation = np.corrcoef(y_true, y_pred)[0, 1]
    
    # Maximum Absolute Error
    max_error = np.max(np.abs(y_true - y_pred))
    
    # Median Absolute Error
    median_ae = np.median(np.abs(y_true - y_pred))
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'R²': r2,
        'Correlation': correlation,
        'Max Error': max_error,
        'Median AE': median_ae,
        'Mean True': np.mean(y_true),
        'Mean Pred': np.mean(y_pred),
        'Std True': np.std(y_true),
        'Std Pred': np.std(y_pred)
    }


def print_metrics(metrics, title="MODEL EVALUATION METRICS"):
    """
    Print metrics in a formatted table.
    
    Parameters:
    -----------
    metrics : dict
        Dictionary returned by calculate_metrics()
    title : str
        Title for the metrics table
    """
    if 'error' in metrics:
        print(f"Error: {metrics['error']}")
        return
    
    print("\n" + "="*60)
    print(title)
    print("="*60)
    print(f"Mean Absolute Error (MAE):        {metrics['MAE']:.2f} mg/dL")
    print(f"Mean Squared Error (MSE):          {metrics['MSE']:.2f} (mg/dL)²")
    print(f"Root Mean Squared Error (RMSE):    {metrics['RMSE']:.2f} mg/dL")
    print(f"Mean Absolute Percentage Error:    {metrics['MAPE']:.2f} %")
    print(f"R-squared (R²):                    {metrics['R²']:.4f}")
    print(f"Pearson Correlation Coefficient:   {metrics['Correlation']:.4f}")
    print(f"Maximum Absolute Error:            {metrics['Max Error']:.2f} mg/dL")
    print(f"Median Absolute Error:             {metrics['Median AE']:.2f} mg/dL")
    print(f"\nSummary Statistics:")
    print(f"  Mean (True):  {metrics['Mean True']:.2f} mg/dL")
    print(f"  Mean (Pred):  {metrics['Mean Pred']:.2f} mg/dL")
    print(f"  Std (True):   {metrics['Std True']:.2f} mg/dL")
    print(f"  Std (Pred):   {metrics['Std Pred']:.2f} mg/dL")
    print("="*60)

