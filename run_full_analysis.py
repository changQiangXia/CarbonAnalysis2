#!/usr/bin/env python
"""
完整碳排放分析流程 - 重新运行生成正确结果
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

from src.data_preprocessing import load_annual_data, clean_data, normalize_data, split_train_test, prepare_features
from src.feature_engineering import rank_features, get_top_features
from src.models.bp_model import BPModel
from src.models.pso_bp import PSOBPModel
from src.models.soa_bp import SOABPModel
from src.evaluation import evaluate_all_models
from src.visualization import (
    fig1_spatiotemporal_heatmap, fig2_trends_small_multiples,
    fig4_feature_importance, fig5_scatter_matrix,
    fig10_predicted_vs_actual, fig12_metrics_comparison
)

# ============================================================================
# 配置参数
# ============================================================================

# PSO参数配置
PSO_CONFIG = {
    'n_particles': 50,
    'max_iter': 200,
    'w_max': 0.9,
    'w_min': 0.4,
    'c1': 2.0,
    'c2': 2.0
}

# SOA参数配置
SOA_CONFIG = {
    'n_seagulls': 50,
    'max_iter': 200,
    'fc': 2.0
}

# BP神经网络参数配置
BP_CONFIG = {
    'hidden_layer_sizes': (10,),
    'activation': 'relu',
    'max_iter': 2000,
    'learning_rate_init': 0.001
}

# 数据分割配置
SPLIT_CONFIG = {
    'train_years': range(2006, 2020),
    'test_years': range(2020, 2023)
}

# 特征选择配置
FEATURE_CONFIG = {
    'top_n': 4,
    'feature_cols': ['Construction_Area', 'Industrial_Structure', 
                     'Industrial_Value_Added', 'Energy_Intensity']
}

# 输出配置
OUTPUT_DIR = 'results'

# ============================================================================
# 主分析流程
# ============================================================================

def main():
    print("=" * 70)
    print("Carbon Emission Prediction Analysis - Full Run")
    print("=" * 70)
    
    # 创建输出目录
    figures_dir = os.path.join(OUTPUT_DIR, 'figures')
    tables_dir = os.path.join(OUTPUT_DIR, 'tables')
    models_dir = os.path.join(OUTPUT_DIR, 'models')
    
    for d in [figures_dir, tables_dir, models_dir]:
        os.makedirs(d, exist_ok=True)
    
    # =========================================================================
    # Phase 1: 数据加载
    # =========================================================================
    print("\n[Phase 1] Loading Data...")
    df = load_annual_data('data/dataset1')
    print(f"  Raw data shape: {df.shape}")
    print(f"  Raw NaN count: {df[FEATURE_CONFIG['feature_cols']].isna().sum().sum()}")
    
    df = clean_data(df, remove_outliers=False)
    print(f"  Cleaned data shape: {df.shape}")
    print(f"  Cleaned NaN count: {df[FEATURE_CONFIG['feature_cols']].isna().sum().sum()}")
    print(f"  Provinces: {df['Province'].nunique()}")
    print(f"  Years: {df['Year'].min()}-{df['Year'].max()}")
    
    # =========================================================================
    # Phase 2: 特征工程
    # =========================================================================
    print("\n[Phase 2] Feature Engineering...")
    ranking_df = rank_features(df, FEATURE_CONFIG['feature_cols'], 'Carbon_Emissions')
    print("\n  Feature Ranking:")
    print(ranking_df[['Feature', 'Pearson_Corr', 'RF_Importance', 'Mutual_Info']].to_string(index=False))
    
    top_features, _ = get_top_features(df, FEATURE_CONFIG['top_n'])
    print(f"\n  Selected Features: {top_features}")
    
    # =========================================================================
    # Phase 3: 数据准备
    # =========================================================================
    print("\n[Phase 3] Data Preparation...")
    train_df, test_df = split_train_test(df, 
                                         SPLIT_CONFIG['train_years'], 
                                         SPLIT_CONFIG['test_years'])
    print(f"  Training: {len(train_df)} samples")
    print(f"  Testing: {len(test_df)} samples")
    
    # 检查是否有 NaN
    train_nan = train_df[top_features].isna().sum().sum()
    test_nan = test_df[top_features].isna().sum().sum()
    if train_nan > 0 or test_nan > 0:
        print(f"  WARNING: Found NaN values! Train: {train_nan}, Test: {test_nan}")
        train_df = train_df.dropna(subset=top_features + ['Carbon_Emissions'])
        test_df = test_df.dropna(subset=top_features + ['Carbon_Emissions'])
        print(f"  After removing NaN - Training: {len(train_df)}, Testing: {len(test_df)}")
    
    # Normalize
    all_cols = top_features + ['Carbon_Emissions']
    train_norm, scaler = normalize_data(train_df, all_cols, method='minmax')
    test_norm = test_df.copy()
    test_norm[all_cols] = scaler.transform(test_df[all_cols])
    
    X_train, y_train, _ = prepare_features(train_norm, top_features, 'Carbon_Emissions')
    X_test, y_test, _ = prepare_features(test_norm, top_features, 'Carbon_Emissions')
    
    print(f"  X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"  X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    
    # =========================================================================
    # Phase 4: 模型训练
    # =========================================================================
    print("\n[Phase 4] Model Training...")
    
    # Model 1: BP
    print("\n  [1/3] Training BP Neural Network...")
    bp_model = BPModel(
        hidden_layer_sizes=BP_CONFIG['hidden_layer_sizes'],
        activation=BP_CONFIG['activation'],
        max_iter=BP_CONFIG['max_iter'],
        learning_rate_init=BP_CONFIG['learning_rate_init'],
        random_state=42
    )
    bp_model.fit(X_train, y_train)
    print(f"      BP training completed. Final loss: {bp_model.model.loss_:.6f}")
    
    # Model 2: PSO-BP
    print("\n  [2/3] Training PSO-BP...")
    print(f"      Particles: {PSO_CONFIG['n_particles']}, Max Iter: {PSO_CONFIG['max_iter']}")
    pso_bp_model = PSOBPModel(
        hidden_layer_sizes=BP_CONFIG['hidden_layer_sizes'],
        n_particles=PSO_CONFIG['n_particles'],
        max_iter=PSO_CONFIG['max_iter'],
        w_max=PSO_CONFIG['w_max'],
        w_min=PSO_CONFIG['w_min'],
        c1=PSO_CONFIG['c1'],
        c2=PSO_CONFIG['c2'],
        random_state=42
    )
    pso_bp_model.fit(X_train, y_train, verbose=True)
    
    # Model 3: SOA-BP
    print("\n  [3/3] Training SOA-BP...")
    print(f"      Seagulls: {SOA_CONFIG['n_seagulls']}, Max Iter: {SOA_CONFIG['max_iter']}")
    soa_bp_model = SOABPModel(
        hidden_layer_sizes=BP_CONFIG['hidden_layer_sizes'],
        n_seagulls=SOA_CONFIG['n_seagulls'],
        max_iter=SOA_CONFIG['max_iter'],
        fc=SOA_CONFIG['fc'],
        random_state=42
    )
    soa_bp_model.fit(X_train, y_train, verbose=True)
    
    models_dict = {'BP': bp_model, 'PSO-BP': pso_bp_model, 'SOA-BP': soa_bp_model}
    
    # =========================================================================
    # Phase 5: 评估
    # =========================================================================
    print("\n[Phase 5] Model Evaluation...")
    results_df, predictions = evaluate_all_models(models_dict, X_test, y_test)
    
    print("\n  Performance Comparison:")
    print(results_df.to_string())
    
    # 验证预测结果不同
    print("\n  Prediction Verification:")
    for model_name, y_pred in predictions.items():
        print(f"    {model_name}: sum={y_pred.sum():.6f}, mean={y_pred.mean():.6f}")
    
    # 计算预测差异
    bp_pred = predictions['BP']
    pso_pred = predictions['PSO-BP']
    soa_pred = predictions['SOA-BP']
    print(f"\n    BP vs PSO-BP max diff: {np.abs(bp_pred - pso_pred).max():.6f}")
    print(f"    BP vs SOA-BP max diff: {np.abs(bp_pred - soa_pred).max():.6f}")
    print(f"    PSO-BP vs SOA-BP max diff: {np.abs(pso_pred - soa_pred).max():.6f}")
    
    # Save results
    results_path = os.path.join(tables_dir, 'model_comparison.csv')
    results_df.to_csv(results_path)
    print(f"\n  Saved results to {results_path}")
    
    # =========================================================================
    # Phase 6: 可视化
    # =========================================================================
    print("\n[Phase 6] Generating Visualizations...")
    
    print("  Fig 1: Heatmap...")
    fig1_spatiotemporal_heatmap(df, figures_dir)
    
    print("  Fig 2: Trends...")
    fig2_trends_small_multiples(df, figures_dir)
    
    print("  Fig 4: Feature Importance...")
    fig4_feature_importance(ranking_df, figures_dir)
    
    print("  Fig 5: Scatter Matrix...")
    fig5_scatter_matrix(df, top_features, figures_dir)
    
    print("  Fig 10: Predicted vs Actual...")
    fig10_predicted_vs_actual(y_test, predictions, figures_dir)
    
    print("  Fig 12: Metrics Comparison...")
    fig12_metrics_comparison(results_df.to_dict('index'), figures_dir)
    
    # =========================================================================
    # Phase 7: 保存模型
    # =========================================================================
    print("\n[Phase 7] Saving Models...")
    for name, model in models_dict.items():
        model_path = os.path.join(models_dir, f"{name.lower().replace('-', '_')}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"  Saved {name}")
    
    # Save scaler
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("Analysis Completed!")
    print("=" * 70)
    
    best_model = results_df['RMSE'].idxmin()
    print(f"\nBest Model: {best_model}")
    print(f"  RMSE: {results_df.loc[best_model, 'RMSE']:.4f}")
    print(f"  MAE: {results_df.loc[best_model, 'MAE']:.4f}")
    print(f"  MAPE: {results_df.loc[best_model, 'MAPE']:.2f}%")
    print(f"  R2: {results_df.loc[best_model, 'R2']:.4f}")
    
    print(f"\nOutput Directory: {OUTPUT_DIR}")
    print(f"  Figures: {figures_dir}")
    print(f"  Tables: {tables_dir}")
    print(f"  Models: {models_dir}")


if __name__ == '__main__':
    main()
