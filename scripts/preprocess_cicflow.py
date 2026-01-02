"""
preprocess_cicflow.py - 处理 CICFlowMeter 84特征数据
从 New_CICFlowMeter CSVs 提取特征，标签从文件名推断

Usage:
    python scripts/preprocess_cicflow.py
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============== 配置 ==============
DEFAULT_CONFIG = {
    "input_dir": "data/raw/unb_vpn_csv/ISCXVPN2016/New_CICFlowMeter/120s",
    "output_dir": "data/processed",
    "test_size": 0.2,
    "val_size": 0.1,
    "seed": 42,
}

# 标签映射规则：从文件名推断流量类型
LABEL_PATTERNS = [
    # VPN 类型 (检测顺序很重要，先检测更具体的)
    (r"vpn.*bittorrent", "VPN-P2P"),
    (r"vpn.*torrent", "VPN-P2P"),
    (r"vpn.*email", "VPN-MAIL"),
    (r"vpn.*ftps?", "VPN-FT"),
    (r"vpn.*sftp", "VPN-FT"),
    (r"vpn.*scp", "VPN-FT"),
    (r"vpn.*chat", "VPN-CHAT"),
    (r"vpn.*audio", "VPN-VOIP"),
    (r"vpn.*voip", "VPN-VOIP"),
    (r"vpn.*video", "VPN-STREAMING"),
    (r"vpn.*youtube", "VPN-STREAMING"),
    (r"vpn.*netflix", "VPN-STREAMING"),
    (r"vpn.*vimeo", "VPN-STREAMING"),
    (r"vpn.*spotify", "VPN-STREAMING"),
    (r"vpn.*skype_file", "VPN-FT"),
    (r"vpn.*skype", "VPN-CHAT"),
    (r"vpn.*hangout", "VPN-CHAT"),
    (r"vpn.*facebook", "VPN-CHAT"),
    (r"vpn.*icq", "VPN-CHAT"),
    (r"vpn.*aim", "VPN-CHAT"),
    # 非 VPN 类型
    (r"bittorrent", "P2P"),
    (r"torrent", "P2P"),
    (r"email", "MAIL"),
    (r"ftps?_", "FT"),
    (r"sftp", "FT"),
    (r"scp", "FT"),
    (r"skype_file", "FT"),
    (r"skype_audio", "VOIP"),
    (r"skype_video", "STREAMING"),
    (r"skype_chat", "CHAT"),
    (r"skype", "CHAT"),
    (r"hangout.*audio", "VOIP"),
    (r"hangout.*video", "STREAMING"),
    (r"hangout.*chat", "CHAT"),
    (r"hangout", "CHAT"),
    (r"facebook.*audio", "VOIP"),
    (r"facebook.*video", "STREAMING"),
    (r"facebook.*chat", "CHAT"),
    (r"facebook", "CHAT"),
    (r"voip", "VOIP"),
    (r"audio", "VOIP"),
    (r"video", "STREAMING"),
    (r"youtube", "STREAMING"),
    (r"netflix", "STREAMING"),
    (r"vimeo", "STREAMING"),
    (r"spotify", "STREAMING"),
    (r"chat", "CHAT"),
    (r"icq", "CHAT"),
    (r"aim", "CHAT"),
]


def infer_label_from_filename(filename: str) -> str:
    """从文件名推断流量类型标签"""
    fname = filename.lower()
    for pattern, label in LABEL_PATTERNS:
        if re.search(pattern, fname):
            return label
    return "UNKNOWN"


# 需要删除的列（可能导致数据泄漏或非数值）
DROP_COLS = [
    "Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port",
    "Protocol", "Timestamp", "Label"
]


def load_and_process_csvs(input_dir: str):
    """加载所有 CSV 文件并处理"""
    files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    print(f"[预处理] 找到 {len(files)} 个 CSV 文件")
    all_dfs = []

    for f in files:
        fname = os.path.basename(f)
        label = infer_label_from_filename(fname)
        
        if label == "UNKNOWN":
            print(f"  ⚠ 跳过未知类型: {fname}")
            continue

        try:
            df = pd.read_csv(f, low_memory=False)
            df["label"] = label
            df["source_file"] = fname
            all_dfs.append(df)
        except Exception as e:
            print(f"  ⚠ 加载失败 {fname}: {e}")
            continue

    if not all_dfs:
        raise ValueError("No valid CSV files loaded")

    data = pd.concat(all_dfs, ignore_index=True)
    print(f"[预处理] 总样本数: {len(data)}")

    # 提取标签
    labels = data["label"]
    source_files = data["source_file"]

    # 删除非特征列
    for col in DROP_COLS + ["label", "source_file"]:
        if col in data.columns:
            data = data.drop(columns=[col])

    # 转换为数值
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # 处理 inf 和 nan
    data = data.replace([np.inf, -np.inf], np.nan)
    
    # 删除全 NaN 的列
    valid_cols = data.columns[data.notna().any()]
    data = data[valid_cols]
    
    print(f"[预处理] 特征数: {len(data.columns)}")
    print(f"\n[预处理] 标签分布:")
    print(labels.value_counts())

    return data, labels, source_files, list(data.columns)


def main():
    ap = argparse.ArgumentParser(description="预处理 CICFlowMeter 数据")
    ap.add_argument("--input_dir", default=DEFAULT_CONFIG["input_dir"])
    ap.add_argument("--output_dir", default=DEFAULT_CONFIG["output_dir"])
    ap.add_argument("--test_size", type=float, default=DEFAULT_CONFIG["test_size"])
    ap.add_argument("--val_size", type=float, default=DEFAULT_CONFIG["val_size"])
    ap.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 50)
    print("CICFlowMeter 数据预处理 (84特征)")
    print("=" * 50)

    # 加载数据
    X_df, y_series, source_files, feature_cols = load_and_process_csvs(args.input_dir)

    # 标签编码
    le = LabelEncoder()
    y = le.fit_transform(y_series.astype(str))
    print(f"\n[预处理] 类别: {le.classes_.tolist()}")

    # 填充 NaN（用中位数）
    X = X_df.values.astype(np.float32)
    col_median = np.nanmedian(X, axis=0)
    for i in range(X.shape[1]):
        mask = np.isnan(X[:, i])
        X[mask, i] = col_median[i] if not np.isnan(col_median[i]) else 0

    # 标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 划分数据集
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    val_ratio = args.val_size / (1 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=args.seed, stratify=y_temp
    )

    print(f"\n[预处理] 数据划分:")
    print(f"  Train: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Val: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
    print(f"  Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

    # 保存
    np.savez_compressed(
        os.path.join(args.output_dir, "cicflow_data.npz"),
        X_train=X_train.astype(np.float32),
        X_val=X_val.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        classes=le.classes_,
        feature_cols=np.array(feature_cols),
    )

    joblib.dump(le, os.path.join(args.output_dir, "label_encoder_cicflow.joblib"))
    joblib.dump(scaler, os.path.join(args.output_dir, "scaler_cicflow.joblib"))
    joblib.dump(feature_cols, os.path.join(args.output_dir, "feature_cols_cicflow.joblib"))

    print(f"\n[预处理] 保存到: {args.output_dir}")
    print("  • cicflow_data.npz")
    print("  • label_encoder_cicflow.joblib")
    print("  • scaler_cicflow.joblib")

    print("\n" + "=" * 50)
    print("✅ 预处理完成")
    print("=" * 50)


if __name__ == "__main__":
    main()
