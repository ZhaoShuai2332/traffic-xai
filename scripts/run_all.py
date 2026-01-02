"""
run_all.py - 一键运行完整流程

Usage:
    python scripts/run_all.py
"""

import os
import subprocess
import sys

# 项目根目录
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT_DIR)

STEPS = [
    ("1. 数据预处理", [sys.executable, "scripts/preprocess.py"]),
    ("2. 模型训练", [sys.executable, "scripts/train.py"]),
    ("3. SHAP 解释性分析", [sys.executable, "scripts/explain.py"]),
]


def main():
    print("=" * 60)
    print("VPN/Non-VPN 流量分类 - 一键运行")
    print("=" * 60)

    for name, cmd in STEPS:
        print(f"\n{'='*60}")
        print(f"▶ {name}")
        print("=" * 60)

        result = subprocess.run(cmd, cwd=ROOT_DIR)

        if result.returncode != 0:
            print(f"\n❌ 步骤失败: {name}")
            sys.exit(1)

        print(f"✅ {name} 完成")

    print("\n" + "=" * 60)
    print("🎉 全部完成!")
    print("=" * 60)
    print("\n输出文件:")
    print("  • 预处理数据: data/interim/flows_norm.parquet")
    print("  • 数据划分: data/interim/splits.json")
    print("  • 模型: runs/exp_001_lgbm_flow/lgbm.txt")
    print("  • 分类报告: runs/exp_001_lgbm_flow/classification_report.txt")
    print("  • SHAP 分析: runs/exp_001_lgbm_flow/shap/")


if __name__ == "__main__":
    main()
