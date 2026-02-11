#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查各省份Excel文件的列结构"""
import pandas as pd
import os

data_dir = 'data/dataset1/8省预测原数据'
files = sorted([f for f in os.listdir(data_dir) if f.endswith('.xlsx')])

# 从文件名识别省份
province_names = {
    '四川': 'Sichuan',
    '山东': 'Shandong', 
    '广东': 'Guangdong',
    '新疆': 'Xinjiang',
    '江苏': 'Jiangsu',
    '河南': 'Henan',
    '湖北': 'Hubei',
    '辽宁': 'Liaoning'
}

print('=== 各省份Excel列结构分析 ===\n')

# 用于存储所有列的映射
all_columns = {}

for file in files:
    path = os.path.join(data_dir, file)
    df = pd.read_excel(path)
    
    # 识别省份
    prov_cn = file.replace('.xlsx', '').replace('省', '')
    prov_en = province_names.get(prov_cn, prov_cn)
    
    print(f'\n【{file}】-> {prov_en} ({len(df.columns)}列):')
    print('-' * 70)
    
    cols_info = []
    for i, col in enumerate(df.columns):
        # 直接显示原始字节
        if isinstance(col, str):
            try:
                # 尝试用cp437编码再gbk解码（Excel常见编码问题）
                col_decoded = col.encode('cp437').decode('gbk', errors='replace')
            except:
                try:
                    col_decoded = col.encode('latin1').decode('gbk', errors='replace')
                except:
                    col_decoded = col
        else:
            col_decoded = str(col)
        
        # 获取样本值用于推断列含义
        sample_vals = df.iloc[:2, i].values
        
        # 根据样本值推断列含义
        sample_info = []
        for v in sample_vals:
            if isinstance(v, (int, float)):
                sample_info.append(f"{v:.2f}" if isinstance(v, float) else str(v))
            else:
                sample_info.append(str(v)[:15])
        
        print(f'  列{i}: {col_decoded:<30} | {", ".join(sample_info)}')
        cols_info.append((i, col_decoded, sample_vals))
    
    all_columns[prov_en] = cols_info

# 总结需要的列
print('\n\n' + '='*70)
print('【标准列顺序建议】')
print('='*70)
print('''
目标列（按代码期望顺序）:
0. 省份 (Province) - 字符串
1. 年份 (Year) - 整数, 2006-2022
2. 施工面积 (Construction_Area) - 数值, 万㎡, 约1000-30000
3. 产业结构 (Industrial_Structure) - 数值, %, 约3-50
4. 工业增加值 (Industrial_Value_Added) - 数值, 亿元, 约1000-60000  
5. 能源强度 (Energy_Intensity) - 数值, 吨标准煤/万元, 约0.1-400
6. 碳排放 (Carbon_Emissions) - 数值, 10^6t, 约30-700
''')
