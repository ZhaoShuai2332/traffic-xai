"""
preprocess.py - 数据预处理脚本
功能: 1) 标准化 CSV 数据  2) 创建训练/验证/测试集划分

Usage:
    python scripts/preprocess.py
    python scripts/preprocess.py --config config.yaml
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============== 配置 ==============
DEFAULT_CONFIG = {
    "input_dir": "data/raw/unb_vpn_csv/ISCXVPN2016/Original_ISCXFlowMeter_CSVs",
    "output_parquet": "data/interim/flows_norm.parquet",
    "output_splits": "data/interim/splits.json",
    "test_size": 0.2,
    "val_size": 0.1,
    "seed": 42,
}


# ============== 数据标准化 ==============
POSSIBLE_LABEL_COLS = ["Label", "label", "Class", "Traffic", "Category"]
LEAKY_COLS_PATTERNS = [
    r"^Flow ID$", r"^Timestamp$", r"^Src IP$", r"^Dst IP$",
    r"^Source IP$", r"^Destination IP$",
    r"^Src Port$", r"^Dst Port$", r"^Source Port$", r"^Destination Port$",
    r"^Protocol$",
]


def find_col(cols, candidates):
    """Find first matching column name from candidates."""
    for c in candidates:
        if c in cols:
            return c
    return None


def drop_leaky(df):
    """Remove potentially leaky columns."""
    drop_cols = []
    for col in df.columns:
        for pat in LEAKY_COLS_PATTERNS:
            if re.match(pat, col, re.IGNORECASE):
                drop_cols.append(col)
                break
    return df.drop(columns=list(set(drop_cols)), errors="ignore")


def normalize_data(input_dir: str, output_path: str):
    """Load and normalize all CSV files."""
    files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    print(f"[预处理] 找到 {len(files)} 个 CSV 文件")
    all_df = []

    for f in files:
        print(f"  加载: {os.path.basename(f)}")
        df = pd.read_csv(f, low_memory=False)

        label_col = find_col(df.columns, POSSIBLE_LABEL_COLS)
        if label_col is None:
            raise ValueError(f"找不到标签列: {f}")

        df["__label__"] = df[label_col].astype(str)
        df = df.replace([np.inf, -np.inf, "Infinity", "inf", "nan", "NaN", ""], np.nan)
        df = drop_leaky(df)
        df["group_id"] = os.path.splitext(os.path.basename(f))[0]
        all_df.append(df)

    out = pd.concat(all_df, ignore_index=True)
    print(f"[预处理] 总样本数: {len(out)}")

    y = out["__label__"]
    group = out["group_id"]
    X = out.drop(columns=["__label__", "group_id"] + [c for c in out.columns if c in POSSIBLE_LABEL_COLS], errors="ignore")

    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    valid_cols = X.columns[X.notna().any()]
    X = X[valid_cols]
    print(f"[预处理] 特征列数: {len(X.columns)}")

    norm = pd.concat([X, y.rename("label"), group.rename("group_id")], axis=1)
    print("\n[预处理] 标签分布:")
    print(norm["label"].value_counts())

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    norm.to_parquet(output_path, index=False)
    print(f"\n[预处理] 保存到: {output_path}")
    return output_path


# ============== 数据划分 ==============
def create_splits(input_path: str, output_path: str, test_size: float, val_size: float, seed: int):
    """Create train/val/test splits using GroupShuffleSplit."""
    df = pd.read_parquet(input_path)
    print(f"\n[划分] 加载 {len(df)} 个样本")

    groups = df["group_id"].values
    print(f"[划分] 组数: {len(np.unique(groups))}")

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss.split(df, groups=groups))

    df_train_val = df.iloc[train_val_idx].reset_index(drop=True)
    groups_train_val = df_train_val["group_id"].values

    val_ratio = val_size / (1 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx_rel, va_idx_rel = next(gss2.split(df_train_val, groups=groups_train_val))

    train_idx = train_val_idx[tr_idx_rel]
    val_idx = train_val_idx[va_idx_rel]

    splits = {
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
    }

    print(f"[划分] Train: {len(train_idx)} ({len(train_idx)/len(df)*100:.1f}%)")
    print(f"[划分] Val: {len(val_idx)} ({len(val_idx)/len(df)*100:.1f}%)")
    print(f"[划分] Test: {len(test_idx)} ({len(test_idx)/len(df)*100:.1f}%)")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)
    print(f"[划分] 保存到: {output_path}")
    return output_path


# ============== 主函数 ==============
def main():
    ap = argparse.ArgumentParser(description="数据预处理")
    ap.add_argument("--input_dir", default=DEFAULT_CONFIG["input_dir"])
    ap.add_argument("--output_parquet", default=DEFAULT_CONFIG["output_parquet"])
    ap.add_argument("--output_splits", default=DEFAULT_CONFIG["output_splits"])
    ap.add_argument("--test_size", type=float, default=DEFAULT_CONFIG["test_size"])
    ap.add_argument("--val_size", type=float, default=DEFAULT_CONFIG["val_size"])
    ap.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    args = ap.parse_args()

    print("=" * 50)
    print("数据预处理")
    print("=" * 50)

    normalize_data(args.input_dir, args.output_parquet)
    create_splits(args.output_parquet, args.output_splits, args.test_size, args.val_size, args.seed)

    print("\n" + "=" * 50)
    print("✅ 预处理完成")
    print("=" * 50)


if __name__ == "__main__":
    main()
