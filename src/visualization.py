"""
Visualization Module
Generate all figures for presentation and paper
All labels in English to avoid matplotlib Chinese font issues
"""

import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import numpy as np
import pandas as pd
import os

# Set matplotlib to use English fonts only (avoid Chinese font issues)
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
matplotlib.rcParams['axes.unicode_minus'] = False  # Fix minus sign display

# Figure settings
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# Color scheme (Academic style)
COLORS = {
    'primary': '#2E5C8A',      # Academic Blue
    'secondary': '#E74C3C',    # Warning/Highlight
    'success': '#27AE60',      # Improvement/Optimal
    'neutral': '#95A5A6',      # Neutral/Gray
    'accent1': '#3498DB',      # Light Blue
    'accent2': '#F39C12',      # Orange
}

# Province colors (8 colors for 8 provinces)
PROVINCE_COLORS = ['#2E5C8A', '#E74C3C', '#27AE60', '#F39C12', 
                   '#9B59B6', '#1ABC9C', '#34495E', '#E67E22']

# Province abbreviation mapping
PROVINCE_ABBR = {
    'Guangdong': 'GD',
    'Jiangsu': 'JS',
    'Shandong': 'SD',
    'Liaoning': 'LN',
    'Hubei': 'HB',
    'Henan': 'HN',
    'Sichuan': 'SC',
    'Xinjiang': 'XJ'
}


def save_figure(fig, filename, output_dir='results/figures'):
    """Save figure as PDF and PNG"""
    os.makedirs(output_dir, exist_ok=True)
    
    pdf_path = os.path.join(output_dir, f'{filename}.pdf')
    png_path = os.path.join(output_dir, f'{filename}.png')
    
    fig.savefig(pdf_path, format='pdf', dpi=300, bbox_inches='tight')
    fig.savefig(png_path, format='png', dpi=300, bbox_inches='tight')
    
    print(f"Saved: {pdf_path} and {png_path}")
    return pdf_path, png_path


# ============================================================================
# Layer 1: Data Overview Figures
# ============================================================================

def fig1_spatiotemporal_heatmap(df, output_dir='results/figures'):
    """
    Fig 1: Spatiotemporal Heatmap of Carbon Emissions (8 Provinces)
    """
    # Pivot data for heatmap
    pivot_df = df.pivot_table(
        values='Carbon_Emissions',
        index='Province',
        columns='Year',
        aggfunc='mean'
    )
    
    # Sort provinces
    pivot_df = pivot_df.reindex(sorted(pivot_df.index))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    sns.heatmap(pivot_df, 
                cmap='YlOrRd',
                annot=False,
                fmt='.1f',
                cbar_kws={'label': 'Carbon Emissions (10^6 t)'},
                ax=ax)
    
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Province', fontsize=12)
    ax.set_title('Fig 1: Spatiotemporal Heatmap of Carbon Emissions', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_figure(fig, 'fig01_heatmap', output_dir)
    plt.close()


def fig2_trends_small_multiples(df, output_dir='results/figures'):
    """
    Fig 2: Carbon Emission Trends by Province (Small Multiples)
    """
    provinces = sorted(df['Province'].unique())
    n_provinces = len(provinces)
    
    # Dynamic subplot layout based on number of provinces
    if n_provinces <= 4:
        n_rows, n_cols = 1, n_provinces
    elif n_provinces <= 6:
        n_rows, n_cols = 2, 3
    elif n_provinces <= 8:
        n_rows, n_cols = 2, 4
    else:
        n_rows, n_cols = 3, 3
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    
    # Handle single subplot case
    if n_provinces == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, province in enumerate(provinces):
        ax = axes[idx]
        province_data = df[df['Province'] == province].sort_values('Year')
        
        ax.plot(province_data['Year'], province_data['Carbon_Emissions'],
                marker='o', linewidth=2, markersize=4, color=PROVINCE_COLORS[idx])
        
        # Add trend line
        z = np.polyfit(province_data['Year'], province_data['Carbon_Emissions'], 1)
        p = np.poly1d(z)
        ax.plot(province_data['Year'], p(province_data['Year']), 
                '--', color='gray', alpha=0.7, linewidth=1)
        
        ax.set_title(f'{province}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Year', fontsize=9)
        ax.set_ylabel('Carbon Emissions', fontsize=9)
        ax.tick_params(axis='both', which='major', labelsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_provinces, len(axes)):
        axes[idx].set_visible(False)
    
    fig.suptitle('Fig 2: Carbon Emission Trends by Province (2006-2022)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'fig02_trends', output_dir)
    plt.close()


def fig3_boxplot_by_zone(df, output_dir='results/figures'):
    """
    Fig 3: Boxplot of Carbon Emissions by Economic Zone
    """
    # Define economic zones
    zones = {
        'Eastern Coastal': ['Guangdong', 'Jiangsu'],
        'Northern Coastal': ['Shandong', 'Liaoning'],
        'Central Region': ['Hubei', 'Henan'],
        'Western Region': ['Sichuan', 'Xinjiang']
    }
    
    # Add zone column
    df_plot = df.copy()
    df_plot['Economic_Zone'] = df_plot['Province'].map(
        {prov: zone for zone, provs in zones.items() for prov in provs}
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sns.boxplot(data=df_plot, x='Economic_Zone', y='Carbon_Emissions', ax=ax,
                palette=[COLORS['primary'], COLORS['accent1'], COLORS['accent2'], COLORS['success']])
    
    ax.set_xlabel('Economic Zone', fontsize=12)
    ax.set_ylabel('Carbon Emissions (10^6 t)', fontsize=12)
    ax.set_title('Fig 3: Carbon Emissions by Economic Zone', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_figure(fig, 'fig03_boxplot', output_dir)
    plt.close()


# ============================================================================
# Layer 2: Feature Analysis Figures
# ============================================================================

def fig4_feature_importance(ranking_df, output_dir='results/figures'):
    """
    Fig 4: Feature Importance Ranking (Multi-Method Comparison)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    features = ranking_df['Feature'].values
    y_pos = np.arange(len(features))
    
    width = 0.25
    ax.barh(y_pos - width, ranking_df['Pearson_Corr_Norm'], width, 
            label='Pearson Correlation', color=COLORS['primary'])
    ax.barh(y_pos, ranking_df['RF_Importance_Norm'], width,
            label='Random Forest', color=COLORS['accent1'])
    ax.barh(y_pos + width, ranking_df['Mutual_Info_Norm'], width,
            label='Mutual Information', color=COLORS['success'])
    
    # Add star marker for top 4
    for i, rank in enumerate(ranking_df['Rank']):
        if rank <= 4:
            ax.text(1.05, y_pos[i], '★', fontsize=14, color=COLORS['secondary'],
                   va='center', fontweight='bold')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.set_xlabel('Normalized Importance Score', fontsize=12)
    ax.set_title('Fig 4: Feature Importance Ranking (Multi-Method)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_xlim(0, 1.2)
    
    plt.tight_layout()
    save_figure(fig, 'fig04_importance', output_dir)
    plt.close()


def fig5_scatter_matrix(df, feature_cols, output_dir='results/figures'):
    """
    Fig 5: Scatter Plot Matrix - Features vs Carbon Emissions
    """
    n_features = len(feature_cols)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    provinces = df['Province'].unique()
    
    for idx, feature in enumerate(feature_cols):
        ax = axes[idx]
        
        for p_idx, province in enumerate(provinces):
            province_data = df[df['Province'] == province]
            ax.scatter(province_data[feature], province_data['Carbon_Emissions'],
                      label=province, alpha=0.7, s=50, color=PROVINCE_COLORS[p_idx])
        
        # Add regression line
        valid_data = df[[feature, 'Carbon_Emissions']].dropna()
        if len(valid_data) > 1:
            z = np.polyfit(valid_data[feature], valid_data['Carbon_Emissions'], 1)
            p = np.poly1d(z)
            x_line = np.linspace(valid_data[feature].min(), valid_data[feature].max(), 100)
            ax.plot(x_line, p(x_line), 'k--', alpha=0.5, linewidth=1)
            
            # Calculate R²
            y_pred = p(valid_data[feature])
            ss_res = np.sum((valid_data['Carbon_Emissions'] - y_pred) ** 2)
            ss_tot = np.sum((valid_data['Carbon_Emissions'] - valid_data['Carbon_Emissions'].mean()) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            
            ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes,
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel(feature.replace('_', ' '), fontsize=11)
        ax.set_ylabel('Carbon Emissions (10^6 t)', fontsize=11)
        ax.set_title(f'({chr(97+idx)}) {feature.replace("_", " ")}', 
                    fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # Add legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.15, 0.5), fontsize=9)
    
    fig.suptitle('Fig 5: Features vs Carbon Emissions', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'fig05_scatter_matrix', output_dir)
    plt.close()


def fig6_correlation_heatmap(df, feature_cols, output_dir='results/figures'):
    """
    Fig 6: Feature Correlation Heatmap
    """
    corr_matrix = df[feature_cols].corr()
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5,
                cbar_kws={'label': 'Correlation Coefficient'}, ax=ax)
    
    # Highlight high correlations
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.8:
                ax.add_patch(plt.Rectangle((j+0.05, i+0.05), 0.9, 0.9, 
                                          fill=False, edgecolor='red', linewidth=2))
    
    ax.set_title('Fig 6: Feature Correlation Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_figure(fig, 'fig06_correlation', output_dir)
    plt.close()


# ============================================================================
# Layer 4: Model Validation Figures
# ============================================================================

def fig10_predicted_vs_actual(y_true, predictions_dict, output_dir='results/figures'):
    """
    Fig 10: Predicted vs Actual Scatter Plot
    predictions_dict: {'BP': y_pred_bp, 'PSO-BP': y_pred_pso, 'SOA-BP': y_pred_soa}
    """
    models = list(predictions_dict.keys())
    n_models = len(models)
    
    fig, axes = plt.subplots(1, n_models, figsize=(15, 5))
    if n_models == 1:
        axes = [axes]
    
    for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
        ax = axes[idx]
        
        # Calculate metrics
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.6, s=50, color=COLORS['primary'])
        
        # 45-degree reference line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1, label='Perfect Prediction')
        
        # 10% error bands
        ax.fill_between([min_val, max_val], 
                       [min_val*0.9, max_val*0.9],
                       [min_val*1.1, max_val*1.1],
                       alpha=0.1, color='gray', label='±10% Error Band')
        
        # Add metrics text
        textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}\nMAPE = {mape:.2f}%'
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('Actual Values (10^6 t)', fontsize=11)
        ax.set_ylabel('Predicted Values (10^6 t)', fontsize=11)
        ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle('Fig 10: Predicted vs Actual Values', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, 'fig10_prediction_fit', output_dir)
    plt.close()


def fig11_time_series_comparison(df_train, df_test, predictions_dict, output_dir='results/figures'):
    """
    Fig 11: Time Series Prediction Comparison
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Combine train and test data
    df_combined = pd.concat([df_train, df_test]).sort_values(['Province', 'Year'])
    
    # Plot actual values for all provinces
    for province in df_combined['Province'].unique():
        prov_data = df_combined[df_combined['Province'] == province]
        ax.plot(prov_data['Year'], prov_data['Carbon_Emissions'],
               'k-', alpha=0.3, linewidth=0.5)
    
    # Plot train/test split line
    split_year = df_test['Year'].min()
    ax.axvline(x=split_year - 0.5, color='gray', linestyle='--', linewidth=2, 
              label='Train/Test Split')
    
    # Shade test period
    ax.axvspan(split_year - 0.5, df_test['Year'].max() + 0.5, 
              alpha=0.1, color='yellow', label='Test Period')
    
    # Plot predictions
    colors_model = {'BP': COLORS['neutral'], 'PSO-BP': COLORS['accent1'], 'SOA-BP': COLORS['success']}
    
    for model_name, y_pred in predictions_dict.items():
        df_test_copy = df_test.copy()
        df_test_copy['Predicted'] = y_pred
        
        # Average across provinces for cleaner visualization
        yearly_avg = df_test_copy.groupby('Year')['Predicted'].mean()
        ax.plot(yearly_avg.index, yearly_avg.values, 
               marker='o', linewidth=2, label=f'{model_name} (Predicted)',
               color=colors_model.get(model_name, COLORS['primary']))
    
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Carbon Emissions (10^6 t)', fontsize=12)
    ax.set_title('Fig 11: Time Series Prediction Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, 'fig11_time_series', output_dir)
    plt.close()


def fig12_metrics_comparison(metrics_dict, output_dir='results/figures'):
    """
    Fig 12: Model Evaluation Metrics Comparison
    metrics_dict: {'BP': {'RMSE': x, 'MAE': y, 'MAPE': z}, ...}
    """
    models = list(metrics_dict.keys())
    metrics = ['RMSE', 'MAE', 'MAPE']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = [metrics_dict[model][metric] for model in models]
        
        bars = ax.bar(models, values, color=[COLORS['neutral'], COLORS['accent1'], COLORS['success']])
        
        # Highlight best (minimum) value
        best_idx = np.argmin(values)
        bars[best_idx].set_color(COLORS['success'])
        bars[best_idx].set_edgecolor('black')
        bars[best_idx].set_linewidth(2)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}' if metric != 'MAPE' else f'{val:.2f}%',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle('Fig 12: Model Evaluation Metrics Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, 'fig12_metrics', output_dir)
    plt.close()


if __name__ == '__main__':
    print("Visualization module loaded successfully!")
    print("Available functions for generating figures:")
    print("- fig1_spatiotemporal_heatmap()")
    print("- fig2_trends_small_multiples()")
    print("- fig3_boxplot_by_zone()")
    print("- fig4_feature_importance()")
    print("- fig5_scatter_matrix()")
    print("- fig6_correlation_heatmap()")
    print("- fig10_predicted_vs_actual()")
    print("- fig11_time_series_comparison()")
    print("- fig12_metrics_comparison()")
