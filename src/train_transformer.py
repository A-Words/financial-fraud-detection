"""基于 Transformer 的表格欺诈检测。

思路：
1. 使用 preprocess_data.py 生成的 train/val/test Parquet 数据 (所有特征已数值化)。
2. 将每个标量特征视为一个 token；采用可学习的线性缩放参数将其映射到 embedding_dim 维。
3. 多层 TransformerEncoder 对 token 序列建模，使用 CLS token 聚合；最后接 MLP 分类头。
4. 支持 GPU 训练。

依赖：torch>=2.0
运行：python train_transformer.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

TRAIN_PQ = DATA_DIR / "train.parquet"
VAL_PQ = DATA_DIR / "val.parquet"
TEST_PQ = DATA_DIR / "test.parquet"

EPOCHS = 10
BATCH_SIZE = 1024
LR = 1e-3
EMBED_DIM = 32
DEPTH = 4
NUM_HEADS = 8
SEED = 42

torch.manual_seed(SEED)


def load_tensor_dataset(path: Path):
    df = pd.read_parquet(path)
    X = torch.tensor(df.drop(columns=["isFraud"]).values, dtype=torch.float32)
    y = torch.tensor(df["isFraud"].values, dtype=torch.float32)
    return TensorDataset(X, y)


class ScalarFeatureEmbedding(nn.Module):
    """将标量特征映射到 embedding 向量 (乘权重)。"""

    def __init__(self, num_features: int, embed_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, embed_dim))
        self.bias = nn.Parameter(torch.zeros(num_features, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F)
        # 按元素广播: (B, F, embed_dim)
        return x.unsqueeze(-1) * self.weight + self.bias


class TabTransformer(nn.Module):
    def __init__(self, num_features: int, embed_dim: int, depth: int, num_heads: int):
        super().__init__()
        self.token_emb = ScalarFeatureEmbedding(num_features, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.token_emb(x)  # (B,F,E)
        B = tok.size(0)
        cls_tok = self.cls_token.expand(B, -1, -1)  # (B,1,E)
        tokens = torch.cat([cls_tok, tok], dim=1)  # (B, 1+F, E)
        encoded = self.transformer(tokens)  # (B,1+F,E)
        cls_out = encoded[:, 0]  # (B,E)
        logits = self.mlp_head(cls_out).squeeze(1)
        return logits  # (B)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            y_true.append(y.cpu())
            y_prob.append(torch.sigmoid(logits).cpu())
    y_true = torch.cat(y_true)
    y_prob = torch.cat(y_prob)
    y_pred = (y_prob > 0.5).int()
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_ds = load_tensor_dataset(TRAIN_PQ)
    val_ds = load_tensor_dataset(VAL_PQ)
    test_ds = load_tensor_dataset(TEST_PQ)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    num_features = train_ds.tensors[0].shape[1]
    model = TabTransformer(num_features, EMBED_DIM, DEPTH, NUM_HEADS).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X.size(0)
        avg_loss = total_loss / len(train_loader.dataset)

        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            torch.save(model.state_dict(), MODEL_DIR / "transformer_model.pt")

        print(
            f"Epoch {epoch:02d} Loss {avg_loss:.4f} Val AUC {val_metrics['auc']:.4f} F1 {val_metrics['f1']:.4f}"
        )

    model.load_state_dict(torch.load(MODEL_DIR / "transformer_model.pt"))
    test_metrics = evaluate(model, test_loader, device)
    print("Test metrics:", test_metrics)

    with open(Path("reports/transformer_metrics.json"), "w", encoding="utf-8") as fp:
        json.dump(test_metrics, fp, ensure_ascii=False, indent=2)
    print("模型与指标已保存到", MODEL_DIR.resolve())


if __name__ == "__main__":
    main()
