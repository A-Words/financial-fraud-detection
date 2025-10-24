"""训练多种欺诈检测模型 (逻辑回归 / XGBoost / 随机森林)
----------------------------------------------------------
此脚本加载预处理后的数据集, 训练三种常用分类器并在验证集/测试集上评估。
如检测到 GPU 且相关库支持, 训练过程将自动启用 CUDA 加速。

运行方法:
$ python train_models.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Tuple, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ---------------------------- 数据路径配置 -----------------------------
DATA_DIR = Path("data")
TRAIN_PQ = DATA_DIR / "train.parquet"
VAL_PQ = DATA_DIR / "val.parquet"
TEST_PQ = DATA_DIR / "test.parquet"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "isFraud"
SEED = 42

# ---------------------------- GPU 环境检测 -----------------------------

def gpu_available() -> bool:
    """在多数平台上尽量检测 CUDA 设备是否可用。\n    1. 尝试通过 CuPy 检测 GPU 数量;\n    2. 回退到检查 CUDA_VISIBLE_DEVICES 环境变量;\n    3. 若在 Windows 且存在 nvidia-smi, 也视为可用。"""
    # 1) CuPy 检测
    try:
        import cupy.cuda.runtime as cu_rt  # type: ignore

        return cu_rt.getDeviceCount() > 0
    except Exception:
        pass

    # 2) 环境变量
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_env is not None and cuda_env.strip() not in ("", "-1"):
        return True

    # 3) Windows: 使用 nvidia-smi 作为最后检查
    import shutil, platform

    if platform.system() == "Windows" and shutil.which("nvidia-smi"):
        return True

    return False

USE_GPU = gpu_available()
print(f"GPU 检测: {'可用' if USE_GPU else '不可用 (使用 CPU)'}")

# ---------------------------- 数据加载工具 -----------------------------

def load_dataset(path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """读取 Parquet 并拆分特征矩阵与标签向量"""
    df = pd.read_parquet(path)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y

# ---------------------------- 模型训练函数 -----------------------------

def train_logistic_regression(X: pd.DataFrame, y: pd.Series):
    """训练逻辑回归模型, 优先使用 cuML GPU 实现, 否则回退到 sklearn"""
    model = None

    if USE_GPU:
        try:
            from cuml.linear_model import LogisticRegression as cuLogReg  # type: ignore

            print("使用 cuML.LogisticRegression (GPU)")
            model = cuLogReg(max_iter=1000, verbose=0, random_state=SEED)
            model.fit(X.values, y.values)
        except ImportError:
            print("未找到 cuML, 改用 sklearn (CPU)")

    if model is None:
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            n_jobs=-1,
            class_weight="balanced",
            random_state=SEED,
        )
        model.fit(X, y)

    return model


def train_xgboost(X: pd.DataFrame, y: pd.Series):
    """训练 XGBoost 分类器, 若支持则使用 GPU 算法 gpu_hist"""
    import xgboost as xgb

    # 优先使用 GPU (device=cuda + tree_method=hist)，若失败自动回退到 CPU。
    prefer_gpu = USE_GPU
    attempted_gpu = False
    while True:
        dtrain = xgb.DMatrix(X, label=y)

        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "max_depth": 6,
            "eta": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": SEED,
        }

        if prefer_gpu:
            params["device"] = "cuda"  # 指定使用 GPU
        # 无论 CPU / GPU 均使用统一的 histogram 算法
        params["tree_method"] = "hist"

        print(
            f"XGBoost 设备: {'GPU' if prefer_gpu else 'CPU'} - tree_method=hist"
        )

        try:
            booster = xgb.train(params, dtrain, num_boost_round=200)
            return booster
        except xgb.core.XGBoostError as e:
            # 若 GPU 训练失败，打印警告后回退一次 CPU
            if prefer_gpu and not attempted_gpu:
                print("检测到 GPU 训练失败，回退至 CPU…")
                prefer_gpu = False
                attempted_gpu = True
                continue
            else:
                raise e  # CPU 仍失败则抛出



def train_random_forest(X: pd.DataFrame, y: pd.Series):
    """训练随机森林, 优先用 cuML GPU 实现"""
    model = None

    if USE_GPU:
        try:
            from cuml.ensemble import RandomForestClassifier as cuRF  # type: ignore

            print("使用 cuML.RandomForestClassifier (GPU)")
            model = cuRF(
                n_estimators=200,
                max_depth=15,
                random_state=SEED,
            )
            model.fit(X.values, y.values)
        except ImportError:
            print("未找到 cuML, 改用 sklearn (CPU)")

    if model is None:
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            n_jobs=-1,
            class_weight="balanced",
            random_state=SEED,
        )
        model.fit(X, y)

    return model

# ---------------------------- 评估工具 -----------------------------

def evaluate(model, X: pd.DataFrame, y: pd.Series, is_xgboost: bool = False) -> Dict[str, float]:
    """返回基本分类指标"""
    if is_xgboost:
        import xgboost as xgb

        y_prob = model.predict(xgb.DMatrix(X))
    else:
        # cuML / sklearn 均有 predict_proba 或 predict
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X)[:, 1]
        else:
            y_prob = model.predict(X)
    y_pred = (y_prob > 0.5).astype(int)

    acc = accuracy_score(y, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, y_pred, average="binary", zero_division=0
    )
    auc = roc_auc_score(y, y_prob)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
    }

# ---------------------------- 主流程 -----------------------------

def main() -> None:
    print("加载数据集…")
    X_train, y_train = load_dataset(TRAIN_PQ)
    X_val, y_val = load_dataset(VAL_PQ)
    X_test, y_test = load_dataset(TEST_PQ)

    # 合并训练 + 验证集再训练终版模型时会用到
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    results: Dict[str, Dict[str, float]] = {}

    # ------------------ 逻辑回归 ------------------
    print("\n== 训练逻辑回归 ==")
    logreg = train_logistic_regression(X_train, y_train)
    results["LogReg_val"] = evaluate(logreg, X_val, y_val)
    results["LogReg_test"] = evaluate(logreg, X_test, y_test)
    joblib.dump(logreg, MODEL_DIR / "logistic_regression.pkl")

    # ------------------ XGBoost ------------------
    print("\n== 训练 XGBoost ==")
    xgb_model = train_xgboost(X_train, y_train)
    results["XGB_val"] = evaluate(xgb_model, X_val, y_val, is_xgboost=True)
    results["XGB_test"] = evaluate(xgb_model, X_test, y_test, is_xgboost=True)
    xgb_model.save_model(str(MODEL_DIR / "xgboost.json"))

    # ------------------ 随机森林 ------------------
    print("\n== 训练随机森林 ==")
    rf = train_random_forest(X_train, y_train)
    results["RF_val"] = evaluate(rf, X_val, y_val)
    results["RF_test"] = evaluate(rf, X_test, y_test)
    joblib.dump(rf, MODEL_DIR / "random_forest.pkl")

    # ------------------ 输出评估结果 ------------------
    print("\n评估结果:")
    for model_name, metrics in results.items():
        print(f"[{model_name}]")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    # 保存到 json 方便后续分析
    with open(Path("reports/metrics.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)

    print("\n模型与指标已保存到", MODEL_DIR.resolve())


if __name__ == "__main__":
    main()
