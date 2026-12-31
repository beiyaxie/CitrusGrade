"""绘图：训练曲线、混淆矩阵、类别分布."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_confusion_matrix(metrics: dict, path: str | Path, normalize: bool = True, title: str = "Confusion Matrix") -> None:
    cm = np.asarray(metrics["confusion_matrix"])
    labels = metrics["labels"]
    if normalize:
        cm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    else:
        cm = cm.astype(int)
    plt.figure(figsize=(6.2, 5.2), dpi=150)
    sns.heatmap(cm, annot=True, fmt=".3f" if normalize else "d", cmap="Blues", cbar=True,
                xticklabels=[f"{g} (pred)" for g in labels], yticklabels=[f"{g} (true)" for g in labels])
    plt.title(title + (" (row-normalized)" if normalize else " (counts)"))
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def plot_training_curves(run_dir: str | Path, out_path: str | Path | None = None) -> None:
    run_dir = Path(run_dir)
    files = sorted(run_dir.glob("fold_*/history.csv"))
    if not files:
        return
    hist = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig")
        d["fold"] = f.parent.name
        hist.append(d)
    h = pd.concat(hist, ignore_index=True)
    out_path = Path(out_path) if out_path else run_dir / "training_curves.png"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    panels = [("train_loss", "val_loss", "Loss"), ("train_acc", "val_acc", "Accuracy"), (None, "val_macro_f1", "Val Macro-F1")]
    for ax, (tr_col, va_col, title) in zip(axes, panels):
        for _, d in h.groupby("fold"):
            if tr_col is not None and tr_col in d.columns:
                ax.plot(d["epoch"], d[tr_col], alpha=0.25, color="tab:blue", lw=1)
            ax.plot(d["epoch"], d[va_col], alpha=0.25, color="tab:orange", lw=1)
        g = h.groupby("epoch")
        if tr_col is not None and tr_col in h.columns:
            ax.plot(g[tr_col].mean().index, g[tr_col].mean(), color="tab:blue", lw=2, label="train mean")
        ax.plot(g[va_col].mean().index, g[va_col].mean(), color="tab:orange", lw=2, label="val mean")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("CitrusGrade training curves (thin lines = each fold)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
