"""
Main Entry Point
Carbon Emission Prediction Analysis
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_preprocessing import (
    load_annual_data, load_monthly_data, clean_data, 
    normalize_data, split_train_test, prepare_features,
    save_processed_data
)
from src.feature_engineering import (
    rank_features, get_top_features, check_multicollinearity,
    calculate_feature_correlation_matrix
)
from src.models.bp_model import BPModel
from src.models.pso_bp import PSOBPModel
from src.models.soa_bp import SOABPModel
from src.evaluation import (
    evaluate_all_models, compare_models_table, 
    paired_t_test, diebold_mariano_test
)
from src.visualization import (
    fig1_spatiotemporal_heatmap, fig2_trends_small_multiples,
    fig3_boxplot_by_zone, fig4_feature_importance,
    fig5_scatter_matrix, fig6_correlation_heatmap,
    fig10_predicted_vs_actual, fig11_time_series_comparison,
    fig12_metrics_comparison
)


def main():
    """
    Main execution pipeline
    """
    print("=" * 60)
    print("Carbon Emission Prediction Analysis")
    print("=" * 60)
    
    # =========================================================================
    # Phase 1: Data Loading and Preprocessing
    # =========================================================================
    print("\n[Phase 1] Data Loading and Preprocessing...")
    
    # Load annual data
    df_annual = load_annual_data('data/dataset1')
    print(f"  Loaded annual data: {df_annual.shape}")
    
    # Clean data
    df_clean = clean_data(df_annual)
    print(f"  Cleaned data: {df_clean.shape}")
    
    # Save processed data
    save_processed_data(df_clean)
    
    # Display data info
    print(f"  Provinces: {df_clean['Province'].unique()}")
    print(f"  Years: {df_clean['Year'].min()} - {df_clean['Year'].max()}")
    print(f"  Columns: {df_clean.columns.tolist()}")
    
    # =========================================================================
    # Phase 2: Feature Engineering
    # =========================================================================
    print("\n[Phase 2] Feature Engineering...")
    
    feature_cols = ['Construction_Area', 'Industrial_Structure', 
                   'Industrial_Value_Added', 'Energy_Intensity']
    
    # Rank features
    ranking_df = rank_features(df_clean, feature_cols, 'Carbon_Emissions')
    print("\n  Feature Importance Ranking:")
    print(ranking_df[['Feature', 'Pearson_Corr', 'RF_Importance', 'Mutual_Info', 'Average_Score']].to_string())
    
    # Get top features
    top_features, _ = get_top_features(df_clean, top_n=4)
    print(f"\n  Selected Top-4 Features: {top_features}")
    
    # Check multicollinearity
    multicol = check_multicollinearity(df_clean, feature_cols, threshold=0.8)
    if not multicol.empty:
        print(f"\n  Warning: High correlation detected:")
        print(multicol.to_string())
    else:
        print("\n  No significant multicollinearity issues found.")
    
    # =========================================================================
    # Phase 3: Data Preparation for Modeling
    # =========================================================================
    print("\n[Phase 3] Data Preparation...")
    
    # Split train/test
    train_df, test_df = split_train_test(df_clean)
    print(f"  Training set: {train_df.shape[0]} samples ({train_df['Year'].min()}-{train_df['Year'].max()})")
    print(f"  Test set: {test_df.shape[0]} samples ({test_df['Year'].min()}-{test_df['Year'].max()})")
    
    # Normalize data
    all_numeric_cols = feature_cols + ['Carbon_Emissions']
    train_norm, scaler = normalize_data(train_df, all_numeric_cols, method='minmax')
    
    # Apply same normalization to test set
    test_norm = test_df.copy()
    test_norm[all_numeric_cols] = scaler.transform(test_df[all_numeric_cols])
    
    # Prepare features and target
    X_train, y_train, _ = prepare_features(train_norm, top_features, 'Carbon_Emissions')
    X_test, y_test, _ = prepare_features(test_norm, top_features, 'Carbon_Emissions')
    
    print(f"  Feature matrix shape: X_train={X_train.shape}, X_test={X_test.shape}")
    
    # =========================================================================
    # Phase 4: Model Training
    # =========================================================================
    print("\n[Phase 4] Model Training...")
    
    # Model 1: BP (Baseline)
    print("\n  Training BP Neural Network...")
    bp_model = BPModel(
        hidden_layer_sizes=(10,),
        activation='relu',
        max_iter=1000,
        random_state=42
    )
    bp_model.fit(X_train, y_train)
    
    # Model 2: PSO-BP
    print("\n  Training PSO-BP (this may take a while)...")
    pso_bp_model = PSOBPModel(
        hidden_layer_sizes=(10,),
        n_particles=20,
        max_iter=50,
        random_state=42
    )
    pso_bp_model.fit(X_train, y_train, verbose=True)
    
    # Model 3: SOA-BP
    print("\n  Training SOA-BP (this may take a while)...")
    soa_bp_model = SOABPModel(
        hidden_layer_sizes=(10,),
        n_seagulls=20,
        max_iter=50,
        random_state=42
    )
    soa_bp_model.fit(X_train, y_train, verbose=True)
    
    # Store models
    models_dict = {
        'BP': bp_model,
        'PSO-BP': pso_bp_model,
        'SOA-BP': soa_bp_model
    }
    
    # =========================================================================
    # Phase 5: Model Evaluation
    # =========================================================================
    print("\n[Phase 5] Model Evaluation...")
    
    # Evaluate all models
    results_df, predictions = evaluate_all_models(models_dict, X_test, y_test)
    
    print("\n  Model Performance Comparison:")
    print(results_df.to_string())
    
    # Save results
    compare_models_table(results_df)
    
    # Statistical tests
    print("\n  Statistical Tests:")
    
    # Paired t-test between SOA-BP and BP
    t_stat, p_val = paired_t_test(y_test, predictions['SOA-BP'], predictions['BP'])
    print(f"    SOA-BP vs BP - Paired t-test: t={t_stat:.4f}, p={p_val:.4f}")
    
    # Diebold-Mariano test
    dm_stat, dm_p = diebold_mariano_test(y_test, predictions['SOA-BP'], predictions['BP'])
    print(f"    SOA-BP vs BP - DM test: DM={dm_stat:.4f}, p={dm_p:.4f}")
    
    # =========================================================================
    # Phase 6: Generate Visualizations
    # =========================================================================
    print("\n[Phase 6] Generating Visualizations...")
    
    # Data overview figures
    print("  Generating Figure 1: Spatiotemporal Heatmap...")
    fig1_spatiotemporal_heatmap(df_clean)
    
    print("  Generating Figure 2: Trends by Province...")
    fig2_trends_small_multiples(df_clean)
    
    print("  Generating Figure 3: Boxplot by Economic Zone...")
    fig3_boxplot_by_zone(df_clean)
    
    # Feature analysis figures
    print("  Generating Figure 4: Feature Importance...")
    fig4_feature_importance(ranking_df)
    
    print("  Generating Figure 5: Scatter Matrix...")
    fig5_scatter_matrix(df_clean, top_features)
    
    print("  Generating Figure 6: Correlation Heatmap...")
    fig6_correlation_heatmap(df_clean, feature_cols)
    
    # Model validation figures
    print("  Generating Figure 10: Predicted vs Actual...")
    fig10_predicted_vs_actual(y_test, predictions)
    
    print("  Generating Figure 11: Time Series Comparison...")
    fig11_time_series_comparison(train_df, test_df, predictions)
    
    print("  Generating Figure 12: Metrics Comparison...")
    metrics_dict = results_df.to_dict('index')
    fig12_metrics_comparison(metrics_dict)
    
    # =========================================================================
    # Phase 7: Save Models
    # =========================================================================
    print("\n[Phase 7] Saving Models...")
    
    import pickle
    
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    for model_name, model in models_dict.items():
        model_path = os.path.join(models_dir, f'{model_name.lower().replace("-", "_")}_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"  Saved {model_name} to {model_path}")
    
    # Save scaler
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  Saved scaler to {scaler_path}")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("Analysis Completed Successfully!")
    print("=" * 60)
    print("\nGenerated Outputs:")
    print("  - Processed data: data/processed/")
    print("  - Figures: results/figures/")
    print("  - Tables: results/tables/")
    print("  - Models: models/")
    
    # Best model
    best_model = results_df['RMSE'].idxmin()
    print(f"\nBest Model (by RMSE): {best_model}")
    print(f"  RMSE: {results_df.loc[best_model, 'RMSE']:.4f}")
    print(f"  MAE: {results_df.loc[best_model, 'MAE']:.4f}")
    print(f"  MAPE: {results_df.loc[best_model, 'MAPE']:.2f}%")
    print(f"  R2: {results_df.loc[best_model, 'R2']:.4f}")


if __name__ == '__main__':
    main()
