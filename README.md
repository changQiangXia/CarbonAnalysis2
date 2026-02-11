# 中国建筑业碳排放预测与区域差异分析

Carbon Emission Prediction and Regional Analysis for China's Construction Industry

---

## 📋 项目简介

本项目基于2006-2022年中国8个省份的建筑业数据，构建了从传统统计模型到深度学习的多层次预测体系，重点分析了**区域发展差异**并预测了**2023-2035年不同政策情景下的碳排放轨迹**。

**核心发现**：
- 🏆 **LSTM深度学习模型**在月度预测中表现最优（R²=91.7%）
- 📊 **四大经济分区呈现显著差异**：东部高排放高增长，北部成功转型负增长
- 🎯 **结构调整情景**可实现2035年减排60%，是达成碳达峰目标的关键路径

---

## 🏗️ 项目结构

```
CarbonAnalysis/
├── data/                       # 数据目录
│   ├── dataset1/              # 年度数据
│   ├── dataset2/              # 月度数据
│   └── raw/                   # 原始数据
├── src/                        # 源代码
│   ├── models/                # 模型实现
│   │   ├── bp_model.py        # BP神经网络
│   │   ├── pso_bp.py          # PSO优化BP
│   │   └── soa_bp.py          # SOA优化BP
│   ├── data_preprocessing.py  # 数据预处理
│   ├── feature_engineering.py # 特征工程
│   ├── evaluation.py          # 模型评估
│   ├── visualization.py       # 可视化
│   ├── lstm_gru_comparison.py # LSTM/GRU对比
│   ├── regional_analysis.py   # 区域分析
│   └── scenario_forecast.py   # 情景预测
├── results/                    # 结果输出
│   ├── figures/               # 图表
│   └── tables/                # 表格
├── run_custom.py              # 自定义参数运行
├── run_full_analysis.py       # 完整分析流程
├── analysis.md                # 详细分析报告
└── README.md                  # 项目说明
```

---

## 🚀 快速开始

### 环境要求

- Python >= 3.10
- CUDA (可选，用于GPU加速)

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行分析

#### 方式1：快速运行完整分析
```bash
python run_full_analysis.py
```

#### 方式2：自定义参数运行
编辑 `run_custom.py` 中的配置参数，然后运行：
```bash
python run_custom.py
```

#### 方式3：分模块运行
```python
# 主流程
python src/main.py

# LSTM/GRU对比分析
python src/lstm_gru_comparison.py

# 区域差异分析
python src/regional_analysis.py

# 情景预测
python src/scenario_forecast.py
```

---

## 📊 模型对比

| 模型 | 适用场景 | R² | 特点 |
|------|----------|-----|------|
| BP | 基准对照 | 31.6% | 简单神经网络 |
| PSO-BP | 年度预测 | **64.4%** | 粒子群优化，调参后稳定 |
| SOA-BP | 对比实验 | - | 海鸥优化，效果不如PSO |
| **LSTM** | **月度预测** | **91.7%** | **时序特征捕捉精准** |
| GRU | 对比实验 | 8.4% | 简化结构，记忆能力不足 |

---

## 🗺️ 四大经济分区

| 分区 | 省份 | 碳排放特征 | 增长率(2019-2022) |
|------|------|-----------|------------------|
| 东部沿海 | 广东、江苏 | 最高(571.7) | +16.9% |
| 北部沿海 | 山东、辽宁 | 329.6 | **-2.5%** (唯一负增长) |
| 中部地区 | 湖北、河南 | 330.5 | +9.3% |
| 西部地区 | 四川、新疆 | 最低(238.4) | +2.9% |

---

## 📈 情景预测结果 (2023-2035)

| 情景 | 2035年碳排放 | 减排幅度 | 政策含义 |
|------|-------------|---------|---------|
| BAU (基准) | 51.6 | 0% | 不可接受，无法实现双碳目标 |
| 节能情景 | 30.7 | 21.5% | 底线方案，2030年达峰 |
| **结构调整** | **20.5** | **60.3%** | **首选方案，2023年即达峰** |

---

## ⚙️ 核心配置参数

### PSO参数 (粒子群优化)
```python
PSO_CONFIG = {
    'n_particles': 50,      # 粒子数量 (建议: 30-50)
    'max_iter': 200,        # 最大迭代次数 (建议: 100-200)
    'w_max': 0.9,           # 最大惯性权重
    'w_min': 0.4,           # 最小惯性权重
    'c1': 2.0,              # 认知系数
    'c2': 2.0               # 社会系数
}
```

### LSTM参数 (月度预测)
```python
LSTM_CONFIG = {
    'hidden_size': 50,      # 隐藏层大小
    'num_layers': 2,        # LSTM层数
    'dropout': 0.2,         # Dropout比率
    'epochs': 100,          # 训练轮数
    'batch_size': 16,       # 批次大小
    'learning_rate': 0.001  # 学习率
}
```

---

## 📁 数据说明

### 特征变量
- `Construction_Area`: 施工面积
- `Industrial_Structure`: 产业结构
- `Industrial_Value_Added`: 工业增加值
- `Energy_Intensity`: 能源强度

### 目标变量
- `Carbon_Emissions`: 碳排放量

---

## 📚 主要输出

运行后会生成以下结果：

```
results/
├── figures/                    # 可视化图表
│   ├── fig1_spatiotemporal_heatmap.png
│   ├── fig2_trends_small_multiples.png
│   ├── fig3_zone_comparison.png
│   ├── lstm_gru_comparison.png
│   ├── scenario_forecast.png
│   └── ...
├── tables/                     # 结果表格
│   ├── model_comparison.csv
│   ├── zone_metrics.csv
│   └── ...
└── models/                     # 训练好的模型
    ├── bp_model.pkl
    ├── pso_bp_model.pkl
    └── lstm_model.pth
```

---

## 📖 详细分析

详见 [analysis.md](analysis.md) 文件，包含：
- PSO vs SOA 优化算法对比
- 调参前后效果对比
- LSTM vs GRU 深度学习对比
- 四大经济分区六维度分析
- 2023-2035情景预测

---

## 🛠️ 技术栈

- **数据处理**: NumPy, Pandas, OpenPyXL
- **机器学习**: Scikit-learn, XGBoost, LightGBM
- **深度学习**: PyTorch (LSTM/GRU)
- **可视化**: Matplotlib, Seaborn
- **统计分析**: SciPy

---

## 📄 许可证

MIT License

---

## 👤 作者

研究团队 - 2026年2月
