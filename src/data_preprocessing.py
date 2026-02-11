"""
Data Preprocessing Module
Load and preprocess annual and monthly carbon emission data
"""

import pandas as pd
import numpy as np
import glob
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# Province name mapping (Chinese -> English)
PROVINCE_NAMES = {
    '广东': 'Guangdong',
    '广东省': 'Guangdong',
    '江苏': 'Jiangsu',
    '江苏省': 'Jiangsu',
    '山东': 'Shandong',
    '山东省': 'Shandong',
    '辽宁': 'Liaoning',
    '辽宁省': 'Liaoning',
    '湖北': 'Hubei',
    '湖北省': 'Hubei',
    '河南': 'Henan',
    '河南省': 'Henan',
    '四川': 'Sichuan',
    '四川省': 'Sichuan',
    '新疆': 'Xinjiang',
    '新疆维吾尔自治区': 'Xinjiang'
}

# Feature name mapping (Chinese -> English)
# Handle encoding issues by using the actual byte patterns
FEATURE_NAMES = {
    # Annual data columns (encoding issues show as gibberish)
    'ʡ��': 'Province',
    '���': 'Year',
    'ʩ�����/��O': 'Construction_Area',
    '��ҵ�ṹ/%': 'Industrial_Structure', 
    '����ҵ�˾�������ֵ/��Ԫ': 'Industrial_Value_Added',
    '��Դǿ��/�ֱ�׼ú/��Ԫ': 'Energy_Intensity',
    '̼�ŷ���/106t': 'Carbon_Emissions',
    # Monthly data columns
    '�·�': 'Month',
    'ʡ��.1': 'Province',
    # Alternative patterns
    '施工面积/万�O': 'Construction_Area',
    '施工面积': 'Construction_Area',
    '产业结构/%': 'Industrial_Structure',
    '产业结构': 'Industrial_Structure',
    '工业增加值/亿元': 'Industrial_Value_Added',
    '工业增加值': 'Industrial_Value_Added',
    '规模以上工业企业增加值/亿元': 'Industrial_Value_Added',
    '能源强度/吨标准煤/万元': 'Energy_Intensity',
    '能源强度': 'Energy_Intensity',
    '碳排放/106t': 'Carbon_Emissions',
    '碳排放': 'Carbon_Emissions',
    '年份': 'Year',
    '月份': 'Month'
}


def load_annual_data(data_path='data/dataset1'):
    """
    Load annual data from dataset1
    Returns: DataFrame with columns [Province, Year, Construction_Area, 
             Industrial_Structure, Industrial_Value_Added, Energy_Intensity, Carbon_Emissions]
    """
    excel_files = glob.glob(os.path.join(data_path, '**/*.xlsx'), recursive=True)
    
    all_data = []
    for file in excel_files:
        try:
            df = pd.read_excel(file)
            # Extract province name from filename
            filename = os.path.basename(file).replace('.xlsx', '')
            # Handle different filename patterns
            province_cn = filename.replace('ʡ', '').replace('省', '').replace('eviews', '')
            province_en = PROVINCE_NAMES.get(province_cn, province_cn)
            
            # Rename columns by position (since encoding issues prevent name matching)
            # Expected column order: Province, Year, Construction, Structure, ValueAdded, Energy, Carbon
            if len(df.columns) >= 7:
                df.columns = ['Province_CH', 'Year', 'Construction_Area', 'Industrial_Structure',
                             'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions'] + \
                            [f'Extra_{i}' for i in range(len(df.columns) - 7)]
            else:
                # Fallback: rename first 7 columns
                col_names = ['Province_CH', 'Year', 'Construction_Area', 'Industrial_Structure',
                           'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions']
                df.columns = col_names[:len(df.columns)]
            
            # Add English province column
            df['Province'] = province_en
                
            all_data.append(df)
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        # Ensure numeric columns
        numeric_cols = ['Year', 'Construction_Area', 'Industrial_Structure', 
                       'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions']
        for col in numeric_cols:
            if col in combined_df.columns:
                combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
        
        # Remove rows with missing key values
        combined_df = combined_df.dropna(subset=['Year', 'Province'])
        combined_df['Year'] = combined_df['Year'].astype(int)
        return combined_df
    else:
        return pd.DataFrame()


def load_monthly_data(data_path='data/dataset2'):
    """
    Load monthly data from dataset2
    Returns: DataFrame with monthly data
    """
    excel_files = glob.glob(os.path.join(data_path, '**/*.xlsx'), recursive=True)
    
    all_data = []
    for file in excel_files:
        try:
            df = pd.read_excel(file)
            # Extract province name from filename
            filename = os.path.basename(file).replace('.xlsx', '')
            province_cn = filename.replace('eviews', '').replace('ʡ', '').replace('省', '')
            province_en = PROVINCE_NAMES.get(province_cn, province_cn)
            
            # Rename columns by position (handle encoding issues)
            # Expected: Month, Construction, Structure, ValueAdded, Energy, Carbon, ...
            if len(df.columns) >= 6:
                df.columns = ['Month', 'Construction_Area', 'Industrial_Structure',
                             'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions'] + \
                            [f'Extra_{i}' for i in range(len(df.columns) - 6)]
            else:
                col_names = ['Month', 'Construction_Area', 'Industrial_Structure',
                           'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions']
                df.columns = col_names[:len(df.columns)]
            
            # Add province column
            df['Province'] = province_en
            
            # Parse month column (format: 2006M01)
            if 'Month' in df.columns:
                df['Year'] = df['Month'].str[:4].astype(int)
                df['Month_Num'] = df['Month'].str[5:7].astype(int)
                
            all_data.append(df)
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        # Ensure numeric columns
        numeric_cols = ['Construction_Area', 'Industrial_Structure', 
                       'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions', 'Year', 'Month_Num']
        for col in numeric_cols:
            if col in combined_df.columns:
                combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
        return combined_df
    else:
        return pd.DataFrame()


def clean_data(df, remove_outliers=False, outlier_threshold=4.0):
    """
    Clean data: remove missing values, optionally remove outliers
    
    Parameters:
    -----------
    df : DataFrame
        Input data
    remove_outliers : bool
        Whether to remove outliers (default: False to preserve all provinces)
    outlier_threshold : float
        IQR multiplier for outlier detection (default: 4.0 for very conservative)
    """
    # Keep only numeric columns and Province/Year
    numeric_cols = ['Construction_Area', 'Industrial_Structure', 
                   'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions']
    
    # Ensure all numeric columns exist
    existing_cols = [col for col in numeric_cols if col in df.columns]
    
    # Remove rows with ANY NaN in numeric columns (strict cleaning for training)
    df_clean = df.dropna(subset=existing_cols, how='any')
    
    # Optionally remove outliers using IQR method
    if remove_outliers:
        for col in existing_cols:
            if col in df_clean.columns:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - outlier_threshold * IQR
                upper_bound = Q3 + outlier_threshold * IQR
                df_clean = df_clean[(df_clean[col] >= lower_bound) | (df_clean[col].isna())]
                df_clean = df_clean[(df_clean[col] <= upper_bound) | (df_clean[col].isna())]
    
    return df_clean.reset_index(drop=True)


def normalize_data(df, feature_cols, method='minmax'):
    """
    Normalize features
    method: 'minmax' or 'standard'
    """
    df_norm = df.copy()
    
    if method == 'minmax':
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    
    # Only scale numeric feature columns
    cols_to_scale = [col for col in feature_cols if col in df.columns]
    
    if cols_to_scale:
        df_norm[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    
    return df_norm, scaler


def split_train_test(df, train_years=range(2006, 2020), test_years=range(2020, 2023)):
    """
    Split data into train and test sets based on years
    Default: 70% train (2006-2019), 30% test (2020-2022)
    """
    train_df = df[df['Year'].isin(train_years)].copy()
    test_df = df[df['Year'].isin(test_years)].copy()
    
    return train_df, test_df


def prepare_features(df, feature_cols=None, target_col='Carbon_Emissions'):
    """
    Prepare X and y for modeling
    """
    if feature_cols is None:
        feature_cols = ['Construction_Area', 'Industrial_Structure', 
                       'Industrial_Value_Added', 'Energy_Intensity']
    
    # Filter only existing columns
    existing_features = [col for col in feature_cols if col in df.columns]
    
    X = df[existing_features].values
    y = df[target_col].values if target_col in df.columns else None
    
    return X, y, existing_features


def save_processed_data(df, output_path='data/processed'):
    """
    Save processed data to CSV
    """
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, 'annual_data_cleaned.csv')
    df.to_csv(output_file, index=False)
    print(f"Saved processed data to {output_file}")
    return output_file


if __name__ == '__main__':
    # Test loading data
    print("Loading annual data...")
    df_annual = load_annual_data()
    print(f"Annual data shape: {df_annual.shape}")
    print(f"Columns: {df_annual.columns.tolist()}")
    print(df_annual.head())
    
    print("\nLoading monthly data...")
    df_monthly = load_monthly_data()
    print(f"Monthly data shape: {df_monthly.shape}")
    print(f"Columns: {df_monthly.columns.tolist()}")
    print(df_monthly.head())
