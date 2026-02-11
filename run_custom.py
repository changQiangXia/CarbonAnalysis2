#!/usr/bin/env python
"""
Customizable Carbon Emission Analysis
用户可以手动修改参数后运行此脚本
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import pickle
from src.data_preprocessing import load_annual_data, clean_data, normalize_data, split_train_test, prepare_features
from src.feature_engineering import rank_features, get_top_features
from src.models.bp_model import BPModel
from src.models.pso_bp import PSOBPModel
from src.models.soa_bp import SOABPModel
from src.evaluation import evaluate_all_models, compare_models_table
from src.visualization import (
    fig1_spatiotemporal_heatmap, fig2_trends_small_multiples,
    fig3_boxplot_by_zone, fig4_feature_importance,
    fig5_scatter_matrix, fig6_correlation_heatmap,
    fig10_predicted_vs_actual, fig11_time_series_comparison,
    fig12_metrics_comparison
)

# ============================================================================
# USER CONFIGURATION AREA - 用户可以修改以下参数
# ============================================================================

# PSO参数配置
PSO_CONFIG = {
    'n_particles': 50,      # 粒子数量 (建议: 30-50)
    'max_iter': 200,        # 最大迭代次数 (建议: 100-200)
    'w_max': 0.9,           # 最大惯性权重
    'w_min': 0.4,           # 最小惯性权重
    'c1': 2.0,              # 认知系数
    'c2': 2.0               # 社会系数
}

# SOA参数配置
SOA_CONFIG = {
    'n_seagulls': 50,       # 海鸥数量 (建议: 30-50)
    'max_iter': 200,        # 最大迭代次数 (建议: 100-200)
    'fc': 2.0               # 控制参数
}

# BP神经网络参数配置
BP_CONFIG = {
    'hidden_layer_sizes': (10,),  # 隐藏层结构 (建议: (10,) 或 (10, 5))
    'activation': 'relu',         # 激活函数 ('relu', 'tanh', 'logistic')
    'max_iter': 2000,             # BP训练最大迭代次数
    'learning_rate_init': 0.001   # 初始学习率
}

# 数据分割配置
SPLIT_CONFIG = {
    'train_years': range(2006, 2020),  # 训练集年份 (2006-2019)
    'test_years': range(2020, 2023)    # 测试集年份 (2020-2022)
}

# 特征选择配置
FEATURE_CONFIG = {
    'top_n': 4,  # 选择Top-N特征
    'feature_cols': ['Construction_Area', 'Industrial_Structure', 
                     'Industrial_Value_Added', 'Energy_Intensity']
}

# 输出配置
OUTPUT_CONFIG = {
    'save_models': True,
    'save_figures': True,
    'output_dir': 'results_custom'  # 自定义输出目录
}

# ============================================================================
# MAIN ANALYSIS PIPELINE - 主分析流程 (无需修改)
# ============================================================================

def main():
    print("=" * 70)
    print("Carbon Emission Prediction Analysis - Custom Version")
    print("=" * 70)
    
    # 显示当前配置
    print("\n[Current Configuration]")
    print(f"PSO Particles: {PSO_CONFIG['n_particles']}, Iterations: {PSO_CONFIG['max_iter']}")
    print(f"SOA Seagulls: {SOA_CONFIG['n_seagulls']}, Iterations: {SOA_CONFIG['max_iter']}")
    print(f"BP Hidden Layers: {BP_CONFIG['hidden_layer_sizes']}")
    print(f"Train Years: {min(SPLIT_CONFIG['train_years'])}-{max(SPLIT_CONFIG['train_years'])}")
    print(f"Test Years: {min(SPLIT_CONFIG['test_years'])}-{max(SPLIT_CONFIG['test_years'])}")
    
    # 创建输出目录
    output_dir = OUTPUT_CONFIG['output_dir']
    figures_dir = os.path.join(output_dir, 'figures')
    tables_dir = os.path.join(output_dir, 'tables')
    models_dir = os.path.join(output_dir, 'models')
    
    for d in [figures_dir, tables_dir, models_dir]:
        os.makedirs(d, exist_ok=True)
    
    # =========================================================================
    # Phase 1: Data Loading
    # =========================================================================
    print("\n[Phase 1] Loading Data...")
    df = load_annual_data('data/dataset1')
    df = clean_data(df)
    print(f"  Data shape: {df.shape}")
    print(f"  Provinces: {df['Province'].nunique()}")
    print(f"  Years: {df['Year'].min()}-{df['Year'].max()}")
    
    # =========================================================================
    # Phase 2: Feature Engineering
    # =========================================================================
    print("\n[Phase 2] Feature Engineering...")
    ranking_df = rank_features(df, FEATURE_CONFIG['feature_cols'], 'Carbon_Emissions')
    print("\n  Feature Ranking:")
    print(ranking_df[['Feature', 'Pearson_Corr', 'RF_Importance', 'Mutual_Info']].to_string(index=False))
    
    top_features, _ = get_top_features(df, FEATURE_CONFIG['top_n'])
    print(f"\n  Selected Features: {top_features}")
    
    # =========================================================================
    # Phase 3: Data Preparation
    # =========================================================================
    print("\n[Phase 3] Data Preparation...")
    train_df, test_df = split_train_test(df, 
                                         SPLIT_CONFIG['train_years'], 
                                         SPLIT_CONFIG['test_years'])
    print(f"  Training: {len(train_df)} samples")
    print(f"  Testing: {len(test_df)} samples")
    
    # Normalize
    all_cols = top_features + ['Carbon_Emissions']
    train_norm, scaler = normalize_data(train_df, all_cols, method='minmax')
    test_norm = test_df.copy()
    test_norm[all_cols] = scaler.transform(test_df[all_cols])
    
    X_train, y_train, _ = prepare_features(train_norm, top_features, 'Carbon_Emissions')
    X_test, y_test, _ = prepare_features(test_norm, top_features, 'Carbon_Emissions')
    
    # =========================================================================
    # Phase 4: Model Training
    # =========================================================================
    print("\n[Phase 4] Model Training...")
    
    # Model 1: BP
    print("\n  Training BP Neural Network...")
    bp_model = BPModel(
        hidden_layer_sizes=BP_CONFIG['hidden_layer_sizes'],
        activation=BP_CONFIG['activation'],
        max_iter=BP_CONFIG['max_iter'],
        learning_rate_init=BP_CONFIG['learning_rate_init'],
        random_state=42
    )
    bp_model.fit(X_train, y_train)
    
    # Model 2: PSO-BP
    print("\n  Training PSO-BP...")
    print(f"    Particles: {PSO_CONFIG['n_particles']}, Max Iter: {PSO_CONFIG['max_iter']}")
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
    print("\n  Training SOA-BP...")
    print(f"    Seagulls: {SOA_CONFIG['n_seagulls']}, Max Iter: {SOA_CONFIG['max_iter']}")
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
    # Phase 5: Evaluation
    # =========================================================================
    print("\n[Phase 5] Model Evaluation...")
    results_df, predictions = evaluate_all_models(models_dict, X_test, y_test)
    
    print("\n  Performance Comparison:")
    print(results_df.to_string())
    
    # Save results
    results_path = os.path.join(tables_dir, 'model_comparison.csv')
    results_df.to_csv(results_path)
    print(f"\n  Saved results to {results_path}")
    
    # =========================================================================
    # Phase 6: Visualizations
    # =========================================================================
    if OUTPUT_CONFIG['save_figures']:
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
    # Phase 7: Save Models
    # =========================================================================
    if OUTPUT_CONFIG['save_models']:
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
    
    print(f"\nOutput Directory: {output_dir}")
    print(f"  Figures: {figures_dir}")
    print(f"  Tables: {tables_dir}")
    print(f"  Models: {models_dir}")


if __name__ == '__main__':
    main()
