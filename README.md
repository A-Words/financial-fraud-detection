# 金融欺诈检测项目

本项目基于 **Synthetic_Financial_datasets_log.csv** 交易数据集，构建多种机器学习 / 深度学习模型进行潜在欺诈行为识别，并提供从数据预处理、模型训练到混合模型融合的完整流水线。

---

## 目录结构

```
├── Synthetic_Financial_datasets_log.csv   # 原始交易数据
├── preprocess_data.py                    # 表格预处理脚本
├── train_models.py                       # 传统 ML 模型（LR/XGB/RF）
├── build_graph_dataset.py                # 构建图数据集
├── train_gnn.py                          # 图神经网络模型
├── train_transformer.py                  # TabTransformer 模型
├── export_embeddings.py                  # 导出图 & 序列嵌入
├── train_hybrid.py                       # Wide & Deep 混合模型
├── data/                                 # 预处理后的 Parquet 数据
├── models/                               # 训练好的各类模型与指标
└── README.md                             # 项目说明
```

---

## 环境与依赖

推荐使用 [uv](https://github.com/astral-sh/uv) 管理虚拟环境。

```bash
# 安装 uv（建议使用 pipx）
pipx install uv

# 在项目根目录创建并激活虚拟环境
uv venv

# 安装通用依赖
uv pip install pandas numpy scikit-learn xgboost joblib pyarrow

# 安装 GPU 版 PyTorch（按 CUDA 版本选择）
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装 PyTorch Geometric 及其依赖（以 CUDA 12.1 + torch 2.2 为例）
uv pip install torch_geometric pyg_lib torch_scatter torch_sparse torch_cluster -f \
  https://data.pyg.org/whl/torch-2.2.0+cu121.html
```

> **注意**：如不具备 NVIDIA GPU，可改装 CPU 版 PyTorch，并自动降级至 CPU 训练。

---

## 流水线步骤

1. **数据预处理**（表格特征）
   ```bash
   python src/preprocess_data.py
   ```
   在 `data/` 目录下生成 `train|val|test.parquet` 文件。

2. **传统机器学习基线**
   ```bash
   python src/train_models.py
   ```
   训练逻辑回归、XGBoost、随机森林，保存模型至 `models/`，指标至 `reports/`。

3. **图数据构建与 GNN**
   ```bash
   python src/build_graph_dataset.py
   python src/train_gnn.py
   ```
   构建图数据 `data/graph_data.pt` 并训练 GNN 模型。

4. **TabTransformer 模型**
   ```bash
   python src/train_transformer.py
   ```
   训练基于 Transformer 的表格模型。

5. **导出嵌入并训练混合模型**
   ```bash
   python src/export_embeddings.py
   python src/train_hybrid.py
   ```
   融合图与序列信息训练最终模型。

> 若仅需部分阶段，可按需跳过对应脚本。

---

## 结果输出

所有模型权重（*.pt / *.pkl / *.json）均保存在 `models/` 目录，评估指标（*.json）保存在 `reports/` 目录。可根据指标（AUC / F1 等）挑选最佳方案。

---

## GPU 支持

- **scikit-learn**：CPU，多线程加速。
- **XGBoost**：自动检测 GPU；若 `xgboost` 编译时不含 CUDA，将回退到 CPU `hist` 算法。
- **cuML**：若已安装 RAPIDS，可启用 GPU 版逻辑回归 / 随机森林。
- **PyTorch / PyG / Transformer / Hybrid**：`torch.cuda.is_available()` 自动切换。

确保正确安装匹配的 CUDA 版本驱动与相应 Python 轮子后，即可获得显著加速。

---

## 致谢

数据集来自 *PaySim* 模拟数据。项目示例代码仅用于学习交流，欢迎按需修改与扩展。
