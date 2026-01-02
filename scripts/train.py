"""
train.py - LightGBM 模型训练脚本

Usage:
    python scripts/train.py
    python scripts/train.py --out_dir runs/exp_002
"""

import argparse
import json
import os
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============== 配置 ==============
DEFAULT_CONFIG = {
    "data_path": "data/interim/flows_norm.parquet",
    "splits_path": "data/interim/splits.json",
    "out_dir": "runs/exp_001_lgbm_flow",
    "num_leaves": 128,
    "learning_rate": 0.05,
    "num_boost_round": 5000,
    "early_stopping_rounds": 200,
    "seed": 42,
}


def main():
    ap = argparse.ArgumentParser(description="训练 LightGBM 模型")
    ap.add_argument("--data_path", default=DEFAULT_CONFIG["data_path"])
    ap.add_argument("--splits_path", default=DEFAULT_CONFIG["splits_path"])
    ap.add_argument("--out_dir", default=DEFAULT_CONFIG["out_dir"])
    ap.add_argument("--num_leaves", type=int, default=DEFAULT_CONFIG["num_leaves"])
    ap.add_argument("--learning_rate", type=float, default=DEFAULT_CONFIG["learning_rate"])
    ap.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 50)
    print("模型训练")
    print("=" * 50)

    # 加载数据
    print("\n[训练] 加载数据...")
    df = pd.read_parquet(args.data_path)
    with open(args.splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    feat_cols = [c for c in df.columns if c not in ("label", "group_id")]
    print(f"[训练] 特征数: {len(feat_cols)}")

    X = df[feat_cols].values
    y_raw = df["label"].astype(str).values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    num_classes = len(le.classes_)
    print(f"[训练] 类别数: {num_classes}")

    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    Xtr, Xva, Xte = X[tr], X[va], X[te]
    ytr, yva, yte = y[tr], y[va], y[te]

    print(f"[训练] Train: {len(tr)}, Val: {len(va)}, Test: {len(te)}")

    # 填充 NaN
    train_median = np.nanmedian(Xtr, axis=0)
    for i in range(Xtr.shape[1]):
        Xtr[np.isnan(Xtr[:, i]), i] = train_median[i]
        Xva[np.isnan(Xva[:, i]), i] = train_median[i]
        Xte[np.isnan(Xte[:, i]), i] = train_median[i]

    # 训练
    train_set = lgb.Dataset(Xtr, label=ytr, feature_name=feat_cols)
    val_set = lgb.Dataset(Xva, label=yva, reference=train_set)

    params = dict(
        objective="multiclass",
        num_class=num_classes,
        metric="multi_logloss",
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        seed=args.seed,
        verbose=-1,
    )

    print("\n[训练] 开始训练...")
    model = lgb.train(
        params,
        train_set,
        num_boost_round=DEFAULT_CONFIG["num_boost_round"],
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(stopping_rounds=DEFAULT_CONFIG["early_stopping_rounds"]),
            lgb.log_evaluation(100)
        ]
    )

    print(f"\n[训练] 最佳迭代: {model.best_iteration}")

    # 评估
    print("\n[训练] 测试集评估...")
    proba = model.predict(Xte)
    pred = proba.argmax(axis=1)

    acc = accuracy_score(yte, pred)
    macro_f1 = f1_score(yte, pred, average="macro")
    weighted_f1 = f1_score(yte, pred, average="weighted")

    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  Weighted F1: {weighted_f1:.4f}")

    report = classification_report(yte, pred, target_names=le.classes_, digits=4)
    cm = confusion_matrix(yte, pred)

    # 保存
    print(f"\n[训练] 保存到 {args.out_dir}...")
    model.save_model(os.path.join(args.out_dir, "lgbm.txt"))
    joblib.dump(le, os.path.join(args.out_dir, "label_encoder.joblib"))
    joblib.dump(feat_cols, os.path.join(args.out_dir, "feature_cols.joblib"))
    joblib.dump(train_median, os.path.join(args.out_dir, "train_median.joblib"))

    with open(os.path.join(args.out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    with open(os.path.join(args.out_dir, "confusion_matrix.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": le.classes_.tolist(), "confusion_matrix": cm.tolist()}, f, indent=2)

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "best_iteration": model.best_iteration,
            "num_classes": num_classes,
        }, f, indent=2)

    print("\n" + "=" * 50)
    print("✅ 训练完成")
    print("=" * 50)


if __name__ == "__main__":
    main()
