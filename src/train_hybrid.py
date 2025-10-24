"""混合模型：原始特征 + 图嵌入 + 序列嵌入
------------------------------------------------
输入：
  • 原始表格特征 (preprocess_data)
  • 图嵌入 concat(h_src,h_dst) (export_embeddings.graph_emb.pt)
  • 序列 CLS 嵌入 (export_embeddings.seq_emb.pt)

架构示例：Wide & Deep
  Wide  : 线性层直接作用于原始数值特征
  Deep  : 两层 MLP 处理 concat(原始特征映射, 图嵌入, CLS嵌入)
  输出  : wide_logits + deep_logits -> sigmoid
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

GRAPH_EMB = Path("data/graph_emb.pt")
SEQ_EMB = Path("data/seq_emb.pt")

TRAIN_PQ = DATA_DIR / "train.parquet"
VAL_PQ = DATA_DIR / "val.parquet"
TEST_PQ = DATA_DIR / "test.parquet"

BATCH_SIZE = 1024
EPOCHS = 8
LR = 1e-3
HIDDEN = 128
SEED = 42

torch.manual_seed(SEED)

def load_dataset(parquet_path: Path, offset: int, length: int):
    df = pd.read_parquet(parquet_path)
    X_raw = torch.tensor(df.drop(columns=["isFraud"]).values, dtype=torch.float32)
    y = torch.tensor(df["isFraud"].values, dtype=torch.float32)
    # 对应切片的嵌入
    graph_emb = torch.load(GRAPH_EMB, map_location="cpu")[offset : offset + length]
    seq_emb = torch.load(SEQ_EMB, map_location="cpu")[offset : offset + length]
    X = torch.cat([X_raw, graph_emb, seq_emb], dim=1)
    return TensorDataset(X, y)


def load_all_datasets():
    # 计算行范围
    lens = [len(pd.read_parquet(p)) for p in [TRAIN_PQ, VAL_PQ, TEST_PQ]]
    offsets = np.cumsum([0] + lens[:-1])
    train_ds = load_dataset(TRAIN_PQ, int(offsets[0]), lens[0])
    val_ds = load_dataset(VAL_PQ, int(offsets[1]), lens[1])
    test_ds = load_dataset(TEST_PQ, int(offsets[2]), lens[2])
    return train_ds, val_ds, test_ds


class WideAndDeep(nn.Module):
    def __init__(self, input_dim: int, hidden: int):
        super().__init__()
        # wide 部分：线性层
        self.wide = nn.Linear(input_dim, 1)
        # deep 部分
        self.deep = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return (self.wide(x) + self.deep(x)).squeeze(1)


def evaluate(model, loader, device):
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
    y_pred = (y_prob > 0.5).long()
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds, test_ds = load_all_datasets()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    input_dim = train_ds.tensors[0].shape[1]
    model = WideAndDeep(input_dim, HIDDEN).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            torch.save(model.state_dict(), MODEL_DIR / "hybrid_model.pt")
        print(f"Epoch {epoch} Val AUC {val_metrics['auc']:.4f} F1 {val_metrics['f1']:.4f}")

    model.load_state_dict(torch.load(MODEL_DIR / "hybrid_model.pt"))
    test_metrics = evaluate(model, test_loader, device)
    print("Test:", test_metrics)
    with open(Path("reports/hybrid_metrics.json"), "w", encoding="utf-8") as fp:
        json.dump(test_metrics, fp, ensure_ascii=False, indent=2)
    print("已保存混合模型与指标到", MODEL_DIR.resolve())


if __name__ == "__main__":
    main()
