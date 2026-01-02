"""
train_transeca.py - Route B: CNN + ECA + Transformer 模型训练
使用 CICFlowMeter 84 特征进行流量分类

Usage:
    python scripts/train_transeca.py
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============== 配置 ==============
DEFAULT_CONFIG = {
    "data_path": "data/processed/cicflow_data.npz",
    "out_dir": "runs/exp_002_transeca_splt",
    "epochs": 100,
    "batch_size": 256,
    "lr": 1e-3,
    "d_model": 128,
    "nhead": 4,
    "num_layers": 2,
    "dropout": 0.2,
    "patience": 15,
    "seed": 42,
}


# ============== ECA 注意力模块 ==============
class ECA1D(nn.Module):
    """Efficient Channel Attention for 1D"""
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, L]
        y = self.avg_pool(x)  # [B, C, 1]
        y = y.transpose(1, 2)  # [B, 1, C]
        y = self.conv(y)  # [B, 1, C]
        y = self.sigmoid(y).transpose(1, 2)  # [B, C, 1]
        return x * y


# ============== TransECA 模型 ==============
class TransECA(nn.Module):
    """CNN + ECA + Transformer Encoder"""
    def __init__(self, input_dim, num_classes, d_model=128, nhead=4, num_layers=2, dropout=0.2):
        super().__init__()
        
        # CNN 特征提取 (把特征维度当作序列长度)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # 重塑为 [B, d_model, 1] 然后用 1D CNN
        self.cnn = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
        )
        
        # ECA 注意力
        self.eca = ECA1D(d_model, k_size=5)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, x):
        # x: [B, input_dim]
        h = self.input_proj(x)  # [B, d_model]
        
        # 扩展为序列 [B, d_model, seq_len=8]
        h = h.unsqueeze(2).expand(-1, -1, 8)  # [B, d_model, 8]
        
        # CNN
        h = self.cnn(h)  # [B, d_model, 8]
        
        # ECA
        h = self.eca(h)  # [B, d_model, 8]
        
        # 转换为 Transformer 输入 [B, seq_len, d_model]
        h = h.transpose(1, 2)  # [B, 8, d_model]
        
        # Transformer
        h = self.transformer(h)  # [B, 8, d_model]
        
        # 池化并分类
        h = h.mean(dim=1)  # [B, d_model]
        return self.classifier(h)


# ============== 训练函数 ==============
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


def eval_model(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())
    return np.array(all_preds), np.array(all_labels)


def main():
    ap = argparse.ArgumentParser(description="训练 TransECA 模型")
    ap.add_argument("--data_path", default=DEFAULT_CONFIG["data_path"])
    ap.add_argument("--out_dir", default=DEFAULT_CONFIG["out_dir"])
    ap.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    ap.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    ap.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    ap.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 50)
    print("TransECA 模型训练 (Route B)")
    print(f"Device: {device}")
    print("=" * 50)

    # 加载数据
    print("\n[训练] 加载数据...")
    data = np.load(args.data_path, allow_pickle=True)
    X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
    classes = data["classes"].tolist()

    print(f"[训练] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"[训练] 特征维度: {X_train.shape[1]}")
    print(f"[训练] 类别数: {len(classes)}")

    # 创建 DataLoader
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).long())
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).long())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 创建模型
    model = TransECA(
        input_dim=X_train.shape[1],
        num_classes=len(classes),
        d_model=DEFAULT_CONFIG["d_model"],
        nhead=DEFAULT_CONFIG["nhead"],
        num_layers=DEFAULT_CONFIG["num_layers"],
        dropout=DEFAULT_CONFIG["dropout"],
    ).to(device)

    print(f"[训练] 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    # 训练
    best_val_f1 = 0
    patience_counter = 0
    
    print("\n[训练] 开始训练...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        
        val_preds, val_labels = eval_model(model, val_loader, device)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        
        scheduler.step(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save({
                "state_dict": model.state_dict(),
                "classes": classes,
                "config": DEFAULT_CONFIG,
            }, os.path.join(args.out_dir, "best_model.pt"))
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Best: {best_val_f1:.4f}")

        if patience_counter >= DEFAULT_CONFIG["patience"]:
            print(f"\n[训练] Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - start_time
    print(f"\n[训练] 训练完成，耗时: {elapsed/60:.1f} 分钟")

    # 测试
    print("\n[训练] 加载最佳模型进行测试...")
    ckpt = torch.load(os.path.join(args.out_dir, "best_model.pt"), map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    test_preds, test_labels = eval_model(model, test_loader, device)
    test_acc = accuracy_score(test_labels, test_preds)
    test_f1 = f1_score(test_labels, test_preds, average="macro")
    test_f1_weighted = f1_score(test_labels, test_preds, average="weighted")

    print(f"\n[测试] 结果:")
    print(f"  Accuracy: {test_acc:.4f}")
    print(f"  Macro F1: {test_f1:.4f}")
    print(f"  Weighted F1: {test_f1_weighted:.4f}")

    # 保存结果
    report = classification_report(test_labels, test_preds, target_names=classes, digits=4)
    with open(os.path.join(args.out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": float(test_acc),
            "macro_f1": float(test_f1),
            "weighted_f1": float(test_f1_weighted),
            "num_classes": len(classes),
            "classes": classes,
        }, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("✅ TransECA 训练完成")
    print(f"模型保存: {args.out_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
