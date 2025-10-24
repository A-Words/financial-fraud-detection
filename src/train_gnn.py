"""基于图神经网络的欺诈检测 (边级别分类)
------------------------------------------------
步骤：
1. 读取 graph_data.pt（由 build_graph_dataset.py 生成）
2. 构造 PyTorch Geometric Data 对象
3. 定义 GraphSAGE -> MLP 的模型，预测边是否欺诈
4. 使用 GPU（如果可用）训练，指标 AUC / F1
5. 保存模型与评估结果

依赖：torch >= 2.x, torch_geometric >= 2.4
安装示例（uv）：
  uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
  uv pip install torch_geometric pyg_lib torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.loader import NeighborLoader

GRAPH_PATH = Path("data/graph_data.pt")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")
MODEL_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

EPOCHS = 5  # 图规模大，演示训练较短；可自行调大
BATCH_SIZE = 1024  # 采样 batch (边数)
LR = 1e-3
SEED = 42

torch.manual_seed(SEED)

def load_graph() -> Tuple[Data, torch.Tensor, torch.Tensor, torch.Tensor]:
    obj = torch.load(GRAPH_PATH)
    data = Data(
        edge_index=obj["edge_index"],
        edge_attr=obj["edge_attr"],
        num_nodes=obj["num_nodes"],
    )
    y = obj["y"]
    return data, y, obj["train_mask"], obj["val_mask"], obj["test_mask"]


class EdgeFraudGNN(nn.Module):
    """GraphSAGE 生成节点嵌入，结合边属性做二分类"""

    def __init__(self, in_edge_dim: int, hidden_channels: int = 64):
        super().__init__()
        # 将边属性简化为节点特征的一部分（可选）。此处仅使用节点连接结构训练嵌入
        self.sage1 = SAGEConv(in_channels=0, out_channels=hidden_channels)
        self.sage2 = SAGEConv(hidden_channels, hidden_channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2 + in_edge_dim, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, data: Data, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        x = torch.zeros((data.num_nodes, 1), device=edge_index.device)  # 空节点特征
        h = self.sage1(x, data.edge_index)
        h = torch.relu(h)
        h = self.sage2(h, data.edge_index)
        # 获取边两端节点嵌入
        src_h = h[edge_index[0]]
        dst_h = h[edge_index[1]]
        z = torch.cat([src_h, dst_h, edge_attr], dim=1)
        return self.edge_mlp(z).squeeze(1)


def evaluate(model: nn.Module, data: Data, mask: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(data, data.edge_index[:, mask], data.edge_attr[mask])
        prob = logits.sigmoid().cpu()
    y_true = y[mask].cpu()
    y_pred = (prob > 0.5).long()
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, prob)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, y, train_mask, val_mask, test_mask = load_graph()
    data = data.to(device)
    y = y.to(device)
    train_mask, val_mask, test_mask = train_mask.to(device), val_mask.to(device), test_mask.to(device)

    model = EdgeFraudGNN(in_edge_dim=data.edge_attr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data, data.edge_index[:, train_mask], data.edge_attr[train_mask])
        loss = loss_fn(logits, y[train_mask].float())
        loss.backward()
        optimizer.step()

        if epoch % 1 == 0:
            val_metrics = evaluate(model, data, val_mask, y)
            print(f"Epoch {epoch:03d} | Loss {loss.item():.4f} | Val AUC {val_metrics['auc']:.4f} F1 {val_metrics['f1']:.4f}")

    # 最终测试集评估
    test_metrics = evaluate(model, data, test_mask, y)
    print("Test metrics:", test_metrics)

    torch.save(model.state_dict(), MODEL_DIR / "gnn_model.pt")
    with open(REPORTS_DIR / "gnn_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(test_metrics, fp, ensure_ascii=False, indent=2)
    print("已保存 GNN 模型与指标到", MODEL_DIR.resolve())


if __name__ == "__main__":
    main()
