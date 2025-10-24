"""将交易 CSV 转换为 PyTorch Geometric 图数据 (边级别标签).

节点: 账户 (nameOrig/nameDest)
边: 单笔交易, 边属性 = [交易类型One-Hot(5) + 金额/余额数值特征(5)] 共10维
标签: isFraud (0/1), 定义在边上

输出文件: graph_data.pt (torch.save 字典) 包含
  edge_index (2,E)  LongTensor
  edge_attr  (E,10) FloatTensor
  y          (E,)   LongTensor
  train_mask/val_mask/test_mask (E,) BoolTensor
  num_nodes  int

运行:  python build_graph_dataset.py
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

RAW_CSV = Path("data/Synthetic_Financial_datasets_log.csv")
OUT_PATH = Path("data/graph_data.pt")

NUMERIC_COLS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
CATEG_COL = "type"  # 5 distinct categories

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1  # Test = 0.1
SEED = 42

def main() -> None:
    print("读取 CSV…")
    df = pd.read_csv(
        RAW_CSV,
        usecols=[
            CATEG_COL,
            *NUMERIC_COLS,
            "nameOrig",
            "nameDest",
            "isFraud",
        ],
    )
    print(f"数据行数: {len(df):,}")

    # 账户编码到整数索引
    acc_cat = pd.Categorical(pd.concat([df["nameOrig"], df["nameDest"]]))
    acc_to_idx = pd.Series(acc_cat.codes, index=acc_cat).drop_duplicates()
    # factorize faster
    src_idx, _ = pd.factorize(df["nameOrig"], sort=False)
    dst_idx, _ = pd.factorize(df["nameDest"], sort=False)
    num_nodes = int(max(src_idx.max(), dst_idx.max())) + 1
    edge_index = torch.as_tensor(np.vstack([src_idx, dst_idx]), dtype=torch.long)

    # 交易类型 One-Hot
    type_ohe = pd.get_dummies(df[CATEG_COL])  # PAYMENT, TRANSFER … 共 5 列

    # 数值型列标准化
    scaler = StandardScaler()
    num_scaled = scaler.fit_transform(df[NUMERIC_COLS])
    feat_mat = np.hstack([type_ohe.values.astype(np.float32), num_scaled.astype(np.float32)])
    edge_attr = torch.from_numpy(feat_mat)

    # 标签
    y = torch.from_numpy(df["isFraud"].values.astype(np.int64))

    # 数据集拆分 (stratified shuffle by label)
    rng = np.random.default_rng(SEED)
    indices = np.arange(len(df))
    # stratified indices
    fraud_idx = indices[df["isFraud"].values == 1]
    legit_idx = indices[df["isFraud"].values == 0]

    def split(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng.shuffle(arr)
        n = len(arr)
        n_train = math.floor(n * TRAIN_RATIO)
        n_val = math.floor(n * VAL_RATIO)
        train = arr[:n_train]
        val = arr[n_train : n_train + n_val]
        test = arr[n_train + n_val :]
        return train, val, test

    train_f, val_f, test_f = split(fraud_idx)
    train_l, val_l, test_l = split(legit_idx)

    train_idx = np.concatenate([train_f, train_l])
    val_idx = np.concatenate([val_f, val_l])
    test_idx = np.concatenate([test_f, test_l])

    # 创建 bool mask
    train_mask = torch.zeros(len(df), dtype=torch.bool)
    val_mask = torch.zeros_like(train_mask)
    test_mask = torch.zeros_like(train_mask)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    # 保存
    obj = {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "y": y,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "num_nodes": num_nodes,
    }
    torch.save(obj, OUT_PATH)
    print("已保存图数据到", OUT_PATH.resolve())


if __name__ == "__main__":
    main()
