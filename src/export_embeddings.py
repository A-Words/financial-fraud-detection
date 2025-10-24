"""导出图嵌入和序列嵌入以构建混合模型输入。

步骤：
1. 载入已训练的 EdgeFraudGNN（gnn_model.pt）与图数据 graph_data.pt，
   计算每个节点嵌入 h，并为每条交易边拼接 (h_src || h_dst)，保存 graph_emb.pt。
2. 载入已训练的 TabTransformer（transformer_model.pt），
   对每条交易样本提取 CLS 向量作为序列嵌入，保存 seq_emb.pt。

运行：  python export_embeddings.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

# ---------- 路径 ----------
GRAPH_PATH = Path("data/graph_data.pt")
GNN_WEIGHTS = Path("models/gnn_model.pt")
TRANSFORMER_WEIGHTS = Path("models/transformer_model.pt")
TRAIN_PARQUET = Path("data/train.parquet")  # 仅用来确定特征维度
ALL_PARQUET = [Path("data/train.parquet"), Path("data/val.parquet"), Path("data/test.parquet")]

GRAPH_EMB_FILE = Path("data/graph_emb.pt")
SEQ_EMB_FILE = Path("data/seq_emb.pt")

# ---------- 加载 EdgeFraudGNN ----------
from train_gnn import EdgeFraudGNN  # 类型: ignore
from train_transformer import TabTransformer  # 类型: ignore


def export_graph_embeddings():
    obj = torch.load(GRAPH_PATH, map_location="cpu")
    data_edge_index = obj["edge_index"]
    num_nodes = obj["num_nodes"]
    edge_attr = obj["edge_attr"]

    # Create dummy Data object for conv layers
    class DummyData:
        def __init__(self, edge_index):
            self.edge_index = edge_index
            self.num_nodes = num_nodes

    data = DummyData(data_edge_index)

    hidden_channels = 64  # 与 EdgeFraudGNN 默认一致
    gnn = EdgeFraudGNN(in_edge_dim=edge_attr.shape[1], hidden_channels=hidden_channels)
    gnn.load_state_dict(torch.load(GNN_WEIGHTS, map_location="cpu"))
    gnn.eval()

    with torch.no_grad():
        x = torch.zeros((num_nodes, 1))
        h1 = gnn.sage1(x, data.edge_index)
        h = torch.relu(h1)
        h = gnn.sage2(h, data.edge_index)  # (N, hidden)

        src_h = h[data.edge_index[0]]
        dst_h = h[data.edge_index[1]]
        graph_emb = torch.cat([src_h, dst_h], dim=1)  # (E, hidden*2)

    torch.save(graph_emb, GRAPH_EMB_FILE)
    print("已保存图嵌入到", GRAPH_EMB_FILE)


def export_seq_embeddings():
    # 读取所有数据帧并拼接，保持原顺序
    df_list = [pd.read_parquet(p) for p in ALL_PARQUET]
    df_all = pd.concat(df_list, ignore_index=True)
    X = torch.tensor(df_all.drop(columns=["isFraud"]).values, dtype=torch.float32)

    num_features = X.shape[1]
    EMBED_DIM = 32
    DEPTH = 4
    NUM_HEADS = 8

    model = TabTransformer(num_features, EMBED_DIM, DEPTH, NUM_HEADS)
    model.load_state_dict(torch.load(TRANSFORMER_WEIGHTS, map_location="cpu"))
    model.eval()

    seq_emb = []
    BATCH = 4096
    with torch.no_grad():
        for i in range(0, X.size(0), BATCH):
            x_batch = X[i : i + BATCH]
            # 取 CLS 前的编码向量
            tok = model.token_emb(x_batch)
            cls_tok = model.cls_token.expand(x_batch.size(0), -1, -1)
            tokens = torch.cat([cls_tok, tok], dim=1)
            encoded = model.transformer(tokens)
            cls_out = encoded[:, 0]
            seq_emb.append(cls_out.cpu())
    seq_emb = torch.cat(seq_emb, dim=0)
    torch.save(seq_emb, SEQ_EMB_FILE)
    print("已保存序列嵌入到", SEQ_EMB_FILE)


def main():
    export_graph_embeddings()
    export_seq_embeddings()


if __name__ == "__main__":
    main()
