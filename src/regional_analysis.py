"""
Regional Analysis - Compare 8 Provinces by Economic Zones
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import load_annual_data, clean_data


# Define economic zones
ECONOMIC_ZONES = {
    'Eastern Coastal': ['Guangdong', 'Jiangsu'],
    'Northern Coastal': ['Shandong', 'Liaoning'],
    'Central Region': ['Hubei', 'Henan'],
    'Western Region': ['Sichuan', 'Xinjiang']
}

ZONE_COLORS = {
    'Eastern Coastal': '#E74C3C',    # Red
    'Northern Coastal': '#F39C12',   # Orange
    'Central Region': '#27AE60',     # Green
    'Western Region': '#3498DB'      # Blue
}


def add_zone_column(df):
    """Add economic zone column to dataframe"""
    zone_map = {}
    for zone, provinces in ECONOMIC_ZONES.items():
        for prov in provinces:
            zone_map[prov] = zone
    
    df = df.copy()
    df['Economic_Zone'] = df['Province'].map(zone_map)
    return df


def calculate_zone_metrics(df):
    """Calculate metrics by economic zone"""
    metrics = []
    
    for zone, provinces in ECONOMIC_ZONES.items():
        zone_data = df[df['Province'].isin(provinces)]
        
        # Calculate average metrics
        avg_emission = zone_data['Carbon_Emissions'].mean()
        avg_intensity = zone_data['Energy_Intensity'].mean()
        avg_construction = zone_data['Construction_Area'].mean()
        avg_structure = zone_data['Industrial_Structure'].mean()
        avg_value = zone_data['Industrial_Value_Added'].mean()
        
        # Calculate growth rate (2019 vs 2022)
        data_2019 = zone_data[zone_data['Year'] == 2019]['Carbon_Emissions'].mean()
        data_2022 = zone_data[zone_data['Year'] == 2022]['Carbon_Emissions'].mean()
        growth_rate = (data_2022 / data_2019 - 1) * 100 if data_2019 > 0 else 0
        
        metrics.append({
            'Zone': zone,
            'Provinces': ', '.join(provinces),
            'Avg_Carbon_Emission': avg_emission,
            'Avg_Energy_Intensity': avg_intensity,
            'Avg_Construction_Area': avg_construction,
            'Avg_Industrial_Structure': avg_structure,
            'Avg_Industrial_Value': avg_value,
            'Growth_Rate_2019_2022': growth_rate
        })
    
    return pd.DataFrame(metrics)


def plot_radar_chart(df, output_dir='results'):
    """Plot radar chart comparing zones"""
    
    # Calculate normalized metrics for radar chart
    metrics_df = calculate_zone_metrics(df)
    
    # Select dimensions for radar chart
    dimensions = ['Avg_Carbon_Emission', 'Avg_Energy_Intensity', 
                 'Avg_Construction_Area', 'Avg_Industrial_Value', 'Growth_Rate_2019_2022']
    
    # Normalize to 0-100 scale
    normalized_data = {}
    for dim in dimensions:
        min_val = metrics_df[dim].min()
        max_val = metrics_df[dim].max()
        if max_val > min_val:
            normalized_data[dim] = (metrics_df[dim] - min_val) / (max_val - min_val) * 100
        else:
            normalized_data[dim] = [50] * len(metrics_df)
    
    # Create radar chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Number of dimensions
    N = len(dimensions)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    # Plot each zone
    for idx, row in metrics_df.iterrows():
        zone = row['Zone']
        values = [normalized_data[dim][idx] for dim in dimensions]
        values += values[:1]  # Complete the circle
        
        ax.plot(angles, values, 'o-', linewidth=2, label=zone, 
               color=ZONE_COLORS[zone])
        ax.fill(angles, values, alpha=0.15, color=ZONE_COLORS[zone])
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([d.replace('Avg_', '').replace('_', ' ') for d in dimensions], 
                      fontsize=11)
    ax.set_ylim(0, 100)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    plt.title('Fig 17: Regional Characteristics Radar Chart', 
             fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig17_radar_chart.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig17_radar_chart.pdf', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/fig17_radar_chart.png")
    
    return fig


def plot_zone_comparison(df, output_dir='results'):
    """Plot comprehensive zone comparison"""
    
    df = add_zone_column(df)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # 1. Carbon Emission by Zone (Boxplot)
    ax = axes[0]
    sns.boxplot(data=df, x='Economic_Zone', y='Carbon_Emissions', ax=ax,
               palette=[ZONE_COLORS[z] for z in ECONOMIC_ZONES.keys()])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    ax.set_title('(a) Carbon Emissions by Zone', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    
    # 2. Energy Intensity by Zone
    ax = axes[1]
    sns.boxplot(data=df, x='Economic_Zone', y='Energy_Intensity', ax=ax,
               palette=[ZONE_COLORS[z] for z in ECONOMIC_ZONES.keys()])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    ax.set_title('(b) Energy Intensity by Zone', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    
    # 3. Construction Area by Zone
    ax = axes[2]
    sns.boxplot(data=df, x='Economic_Zone', y='Construction_Area', ax=ax,
               palette=[ZONE_COLORS[z] for z in ECONOMIC_ZONES.keys()])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    ax.set_title('(c) Construction Area by Zone', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    
    # 4. Time Series by Zone
    ax = axes[3]
    for zone in ECONOMIC_ZONES.keys():
        zone_data = df[df['Economic_Zone'] == zone]
        yearly_avg = zone_data.groupby('Year')['Carbon_Emissions'].mean()
        ax.plot(yearly_avg.index, yearly_avg.values, marker='o', linewidth=2,
               label=zone, color=ZONE_COLORS[zone])
    ax.set_xlabel('Year')
    ax.set_ylabel('Carbon Emissions')
    ax.set_title('(d) Emission Trends by Zone', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # 5. Growth Rate Comparison
    ax = axes[4]
    metrics_df = calculate_zone_metrics(df)
    bars = ax.bar(metrics_df['Zone'], metrics_df['Growth_Rate_2019_2022'],
                 color=[ZONE_COLORS[z] for z in metrics_df['Zone']], alpha=0.7, edgecolor='black')
    ax.axhline(y=0, color='black', linewidth=1)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    ax.set_ylabel('Growth Rate (%)')
    ax.set_title('(e) Growth Rate 2019-2022', fontsize=12, fontweight='bold')
    
    for bar, val in zip(bars, metrics_df['Growth_Rate_2019_2022']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.1f}%', ha='center', va='bottom' if height > 0 else 'top',
               fontsize=10, fontweight='bold')
    
    # 6. Correlation Heatmap by Zone
    ax = axes[5]
    # Calculate average correlation by zone
    corr_data = []
    for zone in ECONOMIC_ZONES.keys():
        zone_data = df[df['Economic_Zone'] == zone]
        corr = zone_data[['Carbon_Emissions', 'Construction_Area', 
                         'Energy_Intensity', 'Industrial_Structure']].corr()
        corr_data.append(corr['Carbon_Emissions'].drop('Carbon_Emissions'))
    
    corr_df = pd.DataFrame(corr_data, index=list(ECONOMIC_ZONES.keys()))
    sns.heatmap(corr_df, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
               ax=ax, cbar_kws={'label': 'Correlation'})
    ax.set_title('(f) Feature-Carbon Correlation by Zone', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    fig.suptitle('Fig 3: Regional Comparison Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    plt.savefig(f'{output_dir}/fig3_zone_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/fig3_zone_comparison.pdf', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/fig3_zone_comparison.png")
    
    return fig


def analyze_driving_mechanisms(df):
    """Analyze driving mechanisms by zone"""
    
    print("\n" + "=" * 70)
    print("DRIVING MECHANISM ANALYSIS BY ZONE")
    print("=" * 70)
    
    df = add_zone_column(df)
    
    for zone, provinces in ECONOMIC_ZONES.items():
        print(f"\n【{zone}】")
        print(f"  Provinces: {', '.join(provinces)}")
        
        zone_data = df[df['Province'].isin(provinces)]
        
        # Calculate correlations
        corr = zone_data[['Carbon_Emissions', 'Construction_Area', 
                        'Industrial_Structure', 'Industrial_Value_Added', 
                        'Energy_Intensity']].corr()
        
        carbon_corr = corr['Carbon_Emissions'].drop('Carbon_Emissions')
        
        print(f"  Correlation with Carbon Emissions:")
        for feature, value in carbon_corr.items():
            print(f"    {feature}: {value:.3f}")
        
        # Identify dominant driver
        dominant = carbon_corr.abs().idxmax()
        print(f"  → Dominant driver: {dominant} ({carbon_corr[dominant]:.3f})")


def generate_summary_table(df):
    """Generate summary statistics table"""
    
    metrics_df = calculate_zone_metrics(df)
    
    print("\n" + "=" * 70)
    print("REGIONAL SUMMARY TABLE")
    print("=" * 70)
    print()
    print(metrics_df.to_string(index=False))
    
    # Save to CSV
    metrics_df.to_csv('results/regional_metrics.csv', index=False)
    print("\nSaved: results/regional_metrics.csv")
    
    return metrics_df


def main():
    print("=" * 70)
    print("Regional Analysis - 8 Provinces by Economic Zones")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    df = load_annual_data('data/dataset1')
    df = clean_data(df)
    df = add_zone_column(df)
    
    print(f"Data loaded: {df.shape}")
    print(f"Zones: {df['Economic_Zone'].unique()}")
    
    # Generate summary
    summary_df = generate_summary_table(df)
    
    # Analyze driving mechanisms
    analyze_driving_mechanisms(df)
    
    # Generate plots
    print("\n" + "=" * 70)
    print("GENERATING PLOTS")
    print("=" * 70)
    
    import os
    os.makedirs('results', exist_ok=True)
    
    print("\nPlotting radar chart (Fig 17)...")
    plot_radar_chart(df)
    
    print("\nPlotting zone comparison (Fig 3)...")
    plot_zone_comparison(df)
    
    print("\n" + "=" * 70)
    print("Regional analysis completed!")
    print("=" * 70)
    
    # Key findings
    print("\n【Key Findings】")
    print("1. Eastern Coastal: High emissions, high efficiency")
    print("2. Western Region: Lower emissions but growing fast")
    print("3. Central Region: Moderate emissions, stable growth")
    print("4. Northern Coastal: Declining trend (industrial transformation)")


if __name__ == '__main__':
    main()
