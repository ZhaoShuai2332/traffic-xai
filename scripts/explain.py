"""
explain.py - SHAP 解释性分析脚本

Usage:
    python scripts/explain.py
    python scripts/explain.py --max_samples 5000
"""

import argparse
import json
import os
import sys

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============== 配置 ==============
DEFAULT_CONFIG = {
    "data_path": "data/interim/flows_norm.parquet",
    "model_dir": "runs/exp_001_lgbm_flow",
    "max_samples": 2000,
    "seed": 42,
}


def main():
    ap = argparse.ArgumentParser(description="SHAP 解释性分析")
    ap.add_argument("--data_path", default=DEFAULT_CONFIG["data_path"])
    ap.add_argument("--model_dir", default=DEFAULT_CONFIG["model_dir"])
    ap.add_argument("--max_samples", type=int, default=DEFAULT_CONFIG["max_samples"])
    ap.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    args = ap.parse_args()

    out_dir = os.path.join(args.model_dir, "shap")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 50)
    print("SHAP 解释性分析")
    print("=" * 50)

    # 加载数据和模型
    print("\n[SHAP] 加载数据和模型...")
    df = pd.read_parquet(args.data_path)
    feat_cols = joblib.load(os.path.join(args.model_dir, "feature_cols.joblib"))
    le = joblib.load(os.path.join(args.model_dir, "label_encoder.joblib"))
    train_median = joblib.load(os.path.join(args.model_dir, "train_median.joblib"))

    X = df[feat_cols].values
    for i in range(X.shape[1]):
        X[np.isnan(X[:, i]), i] = train_median[i]

    # 采样
    if X.shape[0] > args.max_samples:
        np.random.seed(args.seed)
        idx = np.random.choice(X.shape[0], args.max_samples, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    print(f"[SHAP] 使用 {X_sample.shape[0]} 个样本进行分析")

    model = lgb.Booster(model_file=os.path.join(args.model_dir, "lgbm.txt"))

    # 计算 SHAP
    print("[SHAP] 计算 SHAP 值 (可能需要几分钟)...")
    explainer = shap.TreeExplainer(model)
    shap_values_raw = explainer.shap_values(X_sample)

    # 处理新旧版本格式差异
    if isinstance(shap_values_raw, list):
        shap_values = shap_values_raw
        num_classes = len(shap_values)
    else:
        if len(shap_values_raw.shape) == 3:
            num_classes = shap_values_raw.shape[2]
            shap_values = [shap_values_raw[:, :, k] for k in range(num_classes)]
        else:
            num_classes = len(le.classes_)
            shap_values = [shap_values_raw]

    print(f"[SHAP] 分析 {num_classes} 个类别完成")

    # 生成 per-class 图
    print("[SHAP] 生成类别 Summary Plot...")
    for k in range(min(num_classes, len(shap_values))):
        class_name = le.classes_[k] if k < len(le.classes_) else f"class_{k}"
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values[k], X_sample, feature_names=feat_cols, show=False, max_display=20)
        plt.title(f"SHAP Summary - {class_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_summary_{class_name}.png"), dpi=150)
        plt.close()

    # 全局重要性
    print("[SHAP] 计算全局特征重要性...")
    mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    top_idx = np.argsort(-mean_abs_shap)[:30]
    top_features = [(feat_cols[i], float(mean_abs_shap[i])) for i in top_idx]

    with open(os.path.join(out_dir, "global_top_features.json"), "w", encoding="utf-8") as f:
        json.dump(top_features, f, indent=2, ensure_ascii=False)

    # 全局 bar plot
    plt.figure(figsize=(12, 8))
    top_30_names = [feat_cols[i] for i in np.argsort(-mean_abs_shap)[:30]]
    top_30_values = sorted(mean_abs_shap, reverse=True)[:30]
    plt.barh(range(len(top_30_names)), top_30_values[::-1], align='center')
    plt.yticks(range(len(top_30_names)), top_30_names[::-1])
    plt.xlabel('Mean |SHAP value|')
    plt.title('Global Feature Importance (Top 30)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "global_feature_importance.png"), dpi=150)
    plt.close()

    print("\n" + "=" * 50)
    print("✅ SHAP 分析完成")
    print("=" * 50)
    print(f"\nTop 5 特征:")
    for feat, imp in top_features[:5]:
        print(f"  {feat}: {imp:.4f}")
    print(f"\n结果保存到: {out_dir}")


if __name__ == "__main__":
    main()
