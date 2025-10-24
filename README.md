# 金融欺诈检测项目

本项目基于 **Synthetic_Financial_datasets_log.csv** 交易数据集，构建多种机器学习 / 深度学习模型进行潜在欺诈行为识别，并提供从数据预处理、模型训练到混合模型融合的完整流水线。

--- 

## 数据准备

原始交易数据 `Synthetic_Financial_datasets_log.csv` 需要从 Kaggle 下载。请访问以下链接：
[Financial Fraud Detection Dataset on Kaggle](https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset)

下载后，请将 `Synthetic_Financial_datasets_log.csv` 文件放置于项目根目录下的 `data/` 目录中。

---

## 目录结构```
├── src/                          # 所有 Python 源代码
│   ├── preprocess_data.py        # 表格预处理脚本
│   ├── train_models.py           # 传统 ML 模型（LR/XGB/RF）
│   ├── build_graph_dataset.py    # 构建图数据集
│   ├── train_gnn.py              # 图神经网络模型
│   ├── train_transformer.py      # TabTransformer 模型
│   ├── export_embeddings.py      # 导出图 & 序列嵌入
│   └── train_hybrid.py           # Wide & Deep 混合模型
├── data/                         # 所有数据文件 (原始, 中间, 嵌入)
├── models/                       # 训练好的模型权重
├── reports/                      # 模型的评估指标
├── .gitignore                    # Git 忽略文件配置
├── requirements.txt              # Python 依赖
└── README.md                     # 项目说明
```

---

## 环境与依赖

推荐使用 [uv](https://github.com/astral-sh/uv) 管理虚拟环境。

```bash
# 安装 uv（建议使用 pipx）
pipx install uv

# 在项目根目录创建并激活虚拟环境
uv venv

# 使用 uv sync 同步依赖（推荐）
uv pip sync requirements.txt
```

`requirements.txt` 文件包含了项目所需的所有依赖。`uv sync` 会确保你的环境与文件内容完全一致。

> **注意**：如果你的环境需要特定版本的 PyTorch（例如 GPU 版本），请先在 `requirements.txt` 中手动指定，然后再运行 `uv sync`。例如，对于 CUDA 12.1，可以添加以下行：
> ```
> --extra-index-url https://download.pytorch.org/whl/cu121
> torch
> torchvision
> torchaudio
> ```

> 如不具备 NVIDIA GPU，可安装 CPU 版 PyTorch，并自动降级至 CPU 训练。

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
