"""
Feature Engineering Module
Analyze feature importance and correlations
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler


def calculate_correlation(df, feature_cols, target_col='Carbon_Emissions'):
    """
    Calculate Pearson correlation between features and target
    """
    correlations = {}
    p_values = {}
    
    for col in feature_cols:
        if col in df.columns and col != target_col:
            valid_data = df[[col, target_col]].dropna()
            if len(valid_data) > 2:
                corr, p_val = pearsonr(valid_data[col], valid_data[target_col])
                correlations[col] = corr
                p_values[col] = p_val
    
    return correlations, p_values


def calculate_rf_importance(df, feature_cols, target_col='Carbon_Emissions'):
    """
    Calculate feature importance using Random Forest
    """
    existing_features = [col for col in feature_cols if col in df.columns and col != target_col]
    
    if not existing_features or target_col not in df.columns:
        return {}
    
    # Prepare data
    X = df[existing_features].dropna()
    y = df.loc[X.index, target_col]
    
    # Train Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # Get importance
    importance = dict(zip(existing_features, rf.feature_importances_))
    
    return importance


def calculate_mutual_information(df, feature_cols, target_col='Carbon_Emissions'):
    """
    Calculate mutual information between features and target
    """
    existing_features = [col for col in feature_cols if col in df.columns and col != target_col]
    
    if not existing_features or target_col not in df.columns:
        return {}
    
    # Prepare data
    X = df[existing_features].dropna()
    y = df.loc[X.index, target_col]
    
    # Calculate MI
    mi_scores = mutual_info_regression(X, y, random_state=42)
    
    mi_dict = dict(zip(existing_features, mi_scores))
    
    return mi_dict


def rank_features(df, feature_cols=None, target_col='Carbon_Emissions'):
    """
    Rank features using multiple methods and return comprehensive ranking
    """
    if feature_cols is None:
        feature_cols = ['Construction_Area', 'Industrial_Structure', 
                       'Industrial_Value_Added', 'Energy_Intensity']
    
    # Calculate all metrics
    corr, p_vals = calculate_correlation(df, feature_cols, target_col)
    rf_imp = calculate_rf_importance(df, feature_cols, target_col)
    mi_scores = calculate_mutual_information(df, feature_cols, target_col)
    
    # Create ranking dataframe
    results = []
    for col in feature_cols:
        if col in df.columns and col != target_col:
            results.append({
                'Feature': col,
                'Pearson_Corr': abs(corr.get(col, 0)),
                'P_Value': p_vals.get(col, 1),
                'RF_Importance': rf_imp.get(col, 0),
                'Mutual_Info': mi_scores.get(col, 0)
            })
    
    ranking_df = pd.DataFrame(results)
    
    # Normalize scores to 0-1 for comparison
    for col in ['Pearson_Corr', 'RF_Importance', 'Mutual_Info']:
        if ranking_df[col].max() > 0:
            ranking_df[col + '_Norm'] = ranking_df[col] / ranking_df[col].max()
        else:
            ranking_df[col + '_Norm'] = 0
    
    # Calculate average rank
    ranking_df['Average_Score'] = (
        ranking_df['Pearson_Corr_Norm'] + 
        ranking_df['RF_Importance_Norm'] + 
        ranking_df['Mutual_Info_Norm']
    ) / 3
    
    # Sort by average score
    ranking_df = ranking_df.sort_values('Average_Score', ascending=False).reset_index(drop=True)
    
    # Add rank column
    ranking_df['Rank'] = range(1, len(ranking_df) + 1)
    
    return ranking_df


def get_top_features(df, top_n=4, feature_cols=None, target_col='Carbon_Emissions'):
    """
    Get top N features based on comprehensive ranking
    """
    ranking_df = rank_features(df, feature_cols, target_col)
    top_features = ranking_df.head(top_n)['Feature'].tolist()
    return top_features, ranking_df


def calculate_feature_correlation_matrix(df, feature_cols):
    """
    Calculate correlation matrix between features
    """
    existing_features = [col for col in feature_cols if col in df.columns]
    
    if len(existing_features) < 2:
        return pd.DataFrame()
    
    corr_matrix = df[existing_features].corr()
    
    return corr_matrix


def check_multicollinearity(df, feature_cols, threshold=0.8):
    """
    Check for multicollinearity issues (high correlation between features)
    Returns pairs of features with correlation above threshold
    """
    corr_matrix = calculate_feature_correlation_matrix(df, feature_cols)
    
    high_corr_pairs = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = abs(corr_matrix.iloc[i, j])
            if corr_val > threshold:
                high_corr_pairs.append({
                    'Feature_1': corr_matrix.columns[i],
                    'Feature_2': corr_matrix.columns[j],
                    'Correlation': corr_val
                })
    
    return pd.DataFrame(high_corr_pairs)


if __name__ == '__main__':
    # Test with sample data
    from data_preprocessing import load_annual_data, clean_data
    
    print("Loading data...")
    df = load_annual_data()
    df = clean_data(df)
    
    print("\nCalculating feature importance...")
    ranking_df = rank_features(df)
    print(ranking_df)
    
    print("\nTop 4 features:")
    top_features, _ = get_top_features(df)
    print(top_features)
    
    print("\nMulticollinearity check:")
    multicol = check_multicollinearity(df, ['Construction_Area', 'Industrial_Structure', 
                                            'Industrial_Value_Added', 'Energy_Intensity'])
    print(multicol)
