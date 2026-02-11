#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统一各省份Excel文件的列顺序

目标列顺序（与代码期望一致）:
0. 省份 (Province) 
1. 年份 (Year) 
2. 施工面积 (Construction_Area) - 万㎡
3. 产业结构 (Industrial_Structure) - %
4. 工业增加值 (Industrial_Value_Added) - 亿元
5. 能源强度 (Energy_Intensity) - 吨标准煤/万元
6. 碳排放 (Carbon_Emissions) - 10^6t
"""
import pandas as pd
import os
import shutil

# 路径配置
DATA_DIR = 'data/dataset1/8省预测原数据'
BACKUP_DIR = 'data/dataset1/8省预测原数据_备份'

# 省份名称映射
PROVINCE_NAMES = {
    '四川': 'Sichuan', '山东': 'Shandong', '广东': 'Guangdong', '新疆': 'Xinjiang',
    '江苏': 'Jiangsu', '河南': 'Henan', '湖北': 'Hubei', '辽宁': 'Liaoning'
}

# 各省份的列重排映射 (原始列索引 -> 目标列索引)
# 目标顺序: [省份, 年份, 施工面积, 产业结构, 工业增加值, 能源强度, 碳排放]
COLUMN_MAPPINGS = {
    # 四川: 省份(0), 年份(1), 施工面积(2), 产业结构(3), 建筑业人均产值(4), 能源强度(5), 碳排放(6)
    # 缺: 工业增加值，用建筑业人均产值替代
    'Sichuan': [0, 1, 2, 3, 4, 5, 6],  # 4->4 (建筑业人均产值作为工业增加值)
    
    # 山东: 省份(0), 年份(1), 城镇化率(2), 产业结构(3), 建筑业人均产值(4), 能源强度(5), 碳排放(6)
    # 缺: 施工面积(用0填充), 工业增加值(用建筑业人均产值替代)
    'Shandong': [0, 1, None, 3, 4, 5, 6],  # 2=None, 4->4
    
    # 广东: 省份(0), 年份(1), 施工面积(2), 城镇化率(3), 产业结构(4), 地区生产总值(5), 碳排放(6)
    # 缺: 工业增加值, 能源强度
    'Guangdong': [0, 1, 2, 4, 5, None, 6],  # 4->3, 5->4, 能源强度=None
    
    # 新疆: 省份(0), 年份(1), 施工面积(2), 城镇化率(3), 地区生产总值(4), 建筑业人均产值(5), 碳排放(6)
    # 缺: 产业结构, 工业增加值, 能源强度
    'Xinjiang': [0, 1, 2, None, 4, 5, 6],  # 4->4(地区生产总值作为工业增加值)
    
    # 江苏: 省份(0), 年份(1), 人均收入(2), 建筑业人均产值(3), 能源强度(4), 能源结构(5), 碳排放(6)
    # 缺: 施工面积, 产业结构, 工业增加值
    'Jiangsu': [0, 1, None, None, 3, 4, 6],  # 3->4(建筑业人均产值作为工业增加值)
    
    # 河南: 省份(0), 年份(1), 城镇化率(2), 产业结构(3), 地区生产总值(4), 建筑业人均产值(5), 碳排放(6)
    # 缺: 施工面积, 能源强度
    'Henan': [0, 1, None, 3, 4, None, 6],  # 4->4(地区生产总值作为工业增加值)
    
    # 湖北: 省份(0), 年份(1), 人均收入(2), 产业结构(3), 地区生产总值(4), 能源强度(5), 碳排放(6)
    # 缺: 施工面积, 工业增加值
    'Hubei': [0, 1, None, 3, 4, 5, 6],  # 4->4(地区生产总值作为工业增加值)
    
    # 辽宁: 省份(0), 年份(1), 建筑业总产值(2), 施工面积(3), 从业人员(4), 产业结构(5), 碳排放(6)
    # 缺: 工业增加值, 能源强度
    'Liaoning': [0, 1, 3, 5, 2, None, 6],  # 3->2, 5->3, 2->4(建筑业总产值作为工业增加值)
}

# 目标列名（英文，与代码一致）
TARGET_COLUMNS = [
    'Province', 'Year', 'Construction_Area', 'Industrial_Structure',
    'Industrial_Value_Added', 'Energy_Intensity', 'Carbon_Emissions'
]


def create_backup():
    """创建原文件备份"""
    if not os.path.exists(BACKUP_DIR):
        os.makedirs(BACKUP_DIR)
        print(f"创建备份目录: {BACKUP_DIR}")
    
    for file in os.listdir(DATA_DIR):
        if file.endswith('.xlsx'):
            src = os.path.join(DATA_DIR, file)
            dst = os.path.join(BACKUP_DIR, file)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"备份: {file}")


def fix_excel_file(filepath, mapping):
    """修复单个Excel文件的列顺序"""
    df = pd.read_excel(filepath)
    
    # 创建新的DataFrame
    new_data = {}
    
    for target_idx, source_idx in enumerate(mapping):
        col_name = TARGET_COLUMNS[target_idx]
        
        if source_idx is None:
            # 缺失列，用NaN填充
            new_data[col_name] = [float('nan')] * len(df)
        else:
            # 复制原列数据
            new_data[col_name] = df.iloc[:, source_idx].values
    
    new_df = pd.DataFrame(new_data)
    return new_df


def main():
    print("=" * 60)
    print("Excel文件列顺序修复工具")
    print("=" * 60)
    
    # 1. 创建备份
    print("\n【步骤1】创建备份...")
    create_backup()
    
    # 2. 修复每个文件
    print("\n【步骤2】修复列顺序...")
    for filename in os.listdir(DATA_DIR):
        if not filename.endswith('.xlsx'):
            continue
        
        # 识别省份
        prov_cn = filename.replace('.xlsx', '').replace('省', '')
        prov_en = PROVINCE_NAMES.get(prov_cn)
        
        if prov_en is None:
            print(f"  跳过: 无法识别省份 {filename}")
            continue
        
        if prov_en not in COLUMN_MAPPINGS:
            print(f"  跳过: 没有映射 {prov_en}")
            continue
        
        filepath = os.path.join(DATA_DIR, filename)
        mapping = COLUMN_MAPPINGS[prov_en]
        
        # 修复文件
        new_df = fix_excel_file(filepath, mapping)
        
        # 保存（覆盖原文件）
        new_df.to_excel(filepath, index=False)
        
        print(f"  已修复: {filename} ({prov_en})")
        print(f"    列: {list(new_df.columns)}")
    
    print("\n" + "=" * 60)
    print("修复完成！")
    print(f"备份保存在: {BACKUP_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
