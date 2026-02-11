"""
Evaluation Module
Model evaluation and comparison utilities
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(y_true, y_pred):
    """
    Calculate evaluation metrics: RMSE, MAE, MAPE, R2
    """
    # Ensure inputs are numpy arrays
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # Remove any NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100  # Add small epsilon to avoid division by zero
    r2 = r2_score(y_true, y_pred)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2
    }


def evaluate_all_models(models_dict, X_test, y_test):
    """
    Evaluate all models and return comparison dataframe
    
    Parameters:
    -----------
    models_dict : dict
        Dictionary of model_name: model_instance
    X_test : array-like
        Test features
    y_test : array-like
        Test targets
    
    Returns:
    --------
    pd.DataFrame : Comparison of all models
    """
    results = []
    predictions = {}
    
    for model_name, model in models_dict.items():
        y_pred = model.predict(X_test)
        predictions[model_name] = y_pred
        
        metrics = calculate_metrics(y_test, y_pred)
        metrics['Model'] = model_name
        results.append(metrics)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.set_index('Model')
    
    return results_df, predictions


def compare_models_table(results_df, output_path='results/tables/model_comparison.csv'):
    """
    Save model comparison table to CSV
    """
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path)
    print(f"Saved model comparison to {output_path}")
    return results_df


def paired_t_test(y_true, pred1, pred2):
    """
    Perform paired t-test to compare two models' predictions
    """
    from scipy import stats
    
    # Calculate errors
    errors1 = np.abs(y_true - pred1)
    errors2 = np.abs(y_true - pred2)
    
    # Paired t-test
    t_stat, p_value = stats.ttest_rel(errors1, errors2)
    
    return t_stat, p_value


def diebold_mariano_test(y_true, pred1, pred2, loss='squared'):
    """
    Diebold-Mariano test for comparing forecast accuracy
    
    Parameters:
    -----------
    y_true : array-like
        True values
    pred1, pred2 : array-like
        Predictions from two models
    loss : str
        Loss function ('squared' for MSE, 'absolute' for MAE)
    
    Returns:
    --------
    dm_stat : float
        DM test statistic
    p_value : float
        P-value
    """
    from scipy import stats
    
    # Calculate loss differential
    if loss == 'squared':
        d = (y_true - pred1)**2 - (y_true - pred2)**2
    else:  # absolute
        d = np.abs(y_true - pred1) - np.abs(y_true - pred2)
    
    # Mean and variance of differential
    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1) / len(d)
    
    # DM statistic
    dm_stat = mean_d / np.sqrt(var_d)
    
    # Two-tailed test
    p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
    
    return dm_stat, p_value


def residual_analysis(y_true, y_pred):
    """
    Perform residual analysis
    
    Returns:
    --------
    dict : Dictionary containing residual statistics
    """
    residuals = y_true - y_pred
    
    # Normality test (Shapiro-Wilk for small samples, Anderson-Darling for larger)
    from scipy import stats
    
    if len(residuals) <= 50:
        shapiro_stat, shapiro_p = stats.shapiro(residuals)
        normality_test = 'Shapiro-Wilk'
        normality_stat = shapiro_stat
        normality_p = shapiro_p
    else:
        anderson_result = stats.anderson(residuals, dist='norm')
        normality_test = 'Anderson-Darling'
        normality_stat = anderson_result.statistic
        normality_p = None  # Anderson-Darling requires critical values comparison
    
    # Autocorrelation test (Durbin-Watson)
    durbin_watson = np.sum(np.diff(residuals) ** 2) / np.sum(residuals ** 2)
    
    # Heteroscedasticity test (Breusch-Pagan)
    # Simple version: correlation between residuals and fitted values
    bp_corr = np.corrcoef(np.abs(residuals), y_pred)[0, 1]
    
    return {
        'residuals': residuals,
        'mean_residual': np.mean(residuals),
        'std_residual': np.std(residuals),
        'normality_test': normality_test,
        'normality_statistic': normality_stat,
        'normality_pvalue': normality_p,
        'durbin_watson': durbin_watson,
        'heteroscedasticity_corr': bp_corr
    }


if __name__ == '__main__':
    # Test evaluation functions
    y_true = np.array([1, 2, 3, 4, 5])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1])
    
    metrics = calculate_metrics(y_true, y_pred)
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test residual analysis
    res_stats = residual_analysis(y_true, y_pred)
    print("\nResidual Analysis:")
    print(f"  Mean residual: {res_stats['mean_residual']:.4f}")
    print(f"  Durbin-Watson: {res_stats['durbin_watson']:.4f}")
