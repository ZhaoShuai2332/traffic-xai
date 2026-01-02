# Traffic-XAI: VPN/Non-VPN 加密流量分类与解释性分析

基于 ISCXVPN2016 数据集，使用 LightGBM 进行流量分类，并通过 SHAP 进行特征重要性解释。

## 项目结构

```
traffic-xai/
├── scripts/                    # 可执行脚本
│   ├── preprocess.py           # 数据预处理 + 划分
│   ├── train.py                # 模型训练
│   ├── explain.py              # SHAP 解释性分析
│   └── run_all.py              # 一键运行全流程
├── data/
│   ├── raw/                    # 原始数据
│   │   └── unb_vpn_csv/        # UNB VPN 数据集
│   ├── interim/                # 中间处理结果
│   └── processed/              # 最终处理结果
├── runs/                       # 实验输出
│   └── exp_001_lgbm_flow/      # LightGBM 实验
├── requirements.txt
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 一键运行

```bash
python scripts/run_all.py
```

### 3. 或分步运行

```bash
# 数据预处理
python scripts/preprocess.py

# 模型训练
python scripts/train.py

# SHAP 分析
python scripts/explain.py
```

## 输出结果

运行完成后，结果保存在 `runs/exp_001_lgbm_flow/`:

| 文件 | 说明 |
|------|------|
| `lgbm.txt` | 训练好的 LightGBM 模型 |
| `classification_report.txt` | 分类性能报告 |
| `confusion_matrix.json` | 混淆矩阵 |
| `metrics.json` | 评估指标 (Accuracy, F1) |
| `shap/` | SHAP 可视化图表 |

## 数据集

使用 **ISCXVPN2016** 数据集的 Original ISCXFlowMeter 时间特征：
- 14 个类别：CHAT, FT, MAIL, STREAMING, VOIP, BROWSING, P2P 及其 VPN-* 变体
- 23 个时间相关特征
- ~59,700 个样本

## 性能指标

| 指标 | 值 |
|------|-----|
| Accuracy | 87.02% |
| Macro F1 | 85.29% |
| Weighted F1 | 86.89% |

## 许可证

MIT License
