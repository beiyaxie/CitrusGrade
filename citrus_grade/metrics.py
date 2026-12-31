"""评价指标计算与报告输出."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from .data import GRADES


def compute_metrics(y_true, probs, class_names: list[str] | None = None) -> dict:
    class_names = class_names or GRADES
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)  # 从 CSV 读入时可能有舍入误差
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(class_names)))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    diff = np.abs(y_pred - y_true)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")),
        "adjacent_error_rate": float((diff == 1).mean()),
        "gross_error_rate_ge2": float((diff >= 2).mean()),
        "log_loss": float(log_loss(y_true, np.clip(probs, 1e-7, 1.0), labels=labels)),
        "n": int(len(y_true)),
        "per_class": {
            g: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, g in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "labels": class_names,
    }
    return metrics


def format_report(metrics: dict) -> str:
    names = metrics["labels"]
    lines = [
        f"样本数: {metrics['n']}",
        f"Accuracy            : {metrics['accuracy']:.4f}",
        f"Macro-F1            : {metrics['macro_f1']:.4f}",
        f"Weighted-F1         : {metrics['weighted_f1']:.4f}",
        f"Quadratic Weighted Kappa: {metrics['quadratic_weighted_kappa']:.4f}",
        f"相邻等级误判率      : {metrics['adjacent_error_rate']:.4f}",
        f"跨级误判率(>=2级)   : {metrics['gross_error_rate_ge2']:.4f}",
        f"LogLoss             : {metrics['log_loss']:.4f}",
        "",
        f"{'等级':<6}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}",
    ]
    for g in names:
        pc = metrics["per_class"][g]
        lines.append(f"{g:<6}{pc['precision']:>10.4f}{pc['recall']:>10.4f}{pc['f1']:>10.4f}{pc['support']:>10d}")
    cm = np.asarray(metrics["confusion_matrix"])
    lines.append("")
    lines.append("混淆矩阵 (行=真实, 列=预测):")
    lines.append("      " + "".join(f"{g:>8}" for g in names))
    for i, g in enumerate(names):
        lines.append(f"{g:<6}" + "".join(f"{v:>8d}" for v in cm[i]))
    lines.append("")
    lines.append("归一化混淆矩阵 (行=真实, 召回率分布):")
    lines.append("      " + "".join(f"{g:>8}" for g in names))
    for i, g in enumerate(names):
        row = cm[i] / max(cm[i].sum(), 1)
        lines.append(f"{g:<6}" + "".join(f"{v:>8.3f}" for v in row))
    return "\n".join(lines)


def save_metrics(metrics: dict, out_dir: str | Path, prefix: str = "") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{prefix}metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(out_dir / f"{prefix}report.txt", "w", encoding="utf-8") as f:
        f.write(format_report(metrics) + "\n")


def predictions_frame(paths, y_true, probs, class_names: list[str] | None = None, groups=None) -> pd.DataFrame:
    class_names = class_names or GRADES
    probs = np.asarray(probs, dtype=float)
    pred = probs.argmax(axis=1)
    data = {
        "path": list(paths),
        "true": [class_names[i] for i in y_true],
        "pred": [class_names[i] for i in pred],
        "confidence": probs.max(axis=1).round(6),
    }
    if groups is not None:
        data["group"] = list(groups)
    for i, g in enumerate(class_names):
        data[f"prob_{g}"] = probs[:, i].round(6)
    return pd.DataFrame(data)
