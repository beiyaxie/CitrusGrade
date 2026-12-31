"""训练 / 验证引擎."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .data import (
    GRADES,
    CitrusDataset,
    build_eval_transform,
    build_train_transform,
    index_path,
    make_loader,
)
from .metrics import compute_metrics, format_report, predictions_frame, save_metrics
from .models import build_model, build_param_groups


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def class_weights_from_df(df: pd.DataFrame, mode: str = "sqrt", num_classes: int = len(GRADES)) -> torch.Tensor | None:
    if not mode or mode == "none":
        return None
    counts = np.bincount(df["label"].astype(int).to_numpy(), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "sqrt":
        w = 1.0 / np.sqrt(counts)
    elif mode == "inverse":
        w = 1.0 / counts
    else:
        raise ValueError(f"未知 class_weight 模式: {mode}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_probs(model: nn.Module, loader, device: torch.device, tta: bool = False, use_amp: bool = True):
    """返回 (probs[N,C], labels[N] 或 None, indices[N])。TTA = 原图 + 水平翻转 + 垂直翻转 + 两者，概率平均。"""
    model.eval()
    probs_list, label_list, idx_list = [], [], []
    amp_enabled = bool(use_amp and device.type == "cuda")
    offset = 0
    for batch in loader:
        if len(batch) == 3:
            images, labels, idx = batch
        else:
            images, _paths = batch
            labels = None
            # 无标签推理固定 shuffle=False，按批内顺序生成全局索引
            idx = torch.arange(offset, offset + images.size(0))
            offset += images.size(0)
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            if tta:
                views = [images, torch.flip(images, dims=[3]), torch.flip(images, dims=[2]), torch.flip(images, dims=[2, 3])]
                probs = sum(torch.softmax(model(v), dim=1).float() for v in views) / len(views)
            else:
                probs = torch.softmax(model(images), dim=1).float()
        probs_list.append(probs.cpu())
        idx_list.append(torch.as_tensor(idx).cpu())
        if labels is not None:
            label_list.append(torch.as_tensor(labels).cpu())
    probs = torch.cat(probs_list).numpy()
    idx = torch.cat(idx_list).numpy()
    labels = torch.cat(label_list).numpy() if label_list else None
    return probs, labels, idx


def train_one_fold(cfg: dict, df: pd.DataFrame, fold: int, run_dir: Path, device: torch.device, overwrite: bool = False) -> dict | None:
    fold_dir = run_dir / f"fold_{fold}"
    metric_file = fold_dir / "fold_metrics.json"
    if metric_file.exists() and not overwrite:
        with open(metric_file, "r", encoding="utf-8") as f:
            done = json.load(f)
        print(f"[fold {fold}] 已完成，跳过（{metric_file}）；如需重训加 --overwrite")
        return done

    tcfg, mcfg = cfg["train"], cfg["model"]
    seed_everything(int(tcfg["seed"]) + fold)
    fold_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(cfg["_data_root"])
    num_folds = int(cfg["data"]["num_folds"])

    tr_df = df[df["fold"] != fold].reset_index(drop=True)
    va_df = df[df["fold"] == fold].reset_index(drop=True)
    assert set(tr_df["group"]).isdisjoint(set(va_df["group"])), "train/val 存在 group 泄漏"

    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg)
    bs, workers = int(tcfg["batch_size"]), int(tcfg["workers"])
    train_loader = make_loader(CitrusDataset(tr_df, data_root, train_tf), bs, True, workers, seed=int(tcfg["seed"]) + fold)
    val_loader = make_loader(CitrusDataset(va_df, data_root, eval_tf), bs, False, workers, seed=0)

    model = build_model(cfg).to(device)
    param_groups = build_param_groups(model, float(tcfg["lr_backbone"]), float(tcfg["lr_head"]), float(tcfg["weight_decay"]))
    optimizer = AdamW(param_groups)
    class_w = class_weights_from_df(tr_df, tcfg.get("class_weight", "sqrt"))
    criterion = nn.CrossEntropyLoss(
        weight=class_w.to(device) if class_w is not None else None,
        label_smoothing=float(tcfg.get("label_smoothing", 0.0)),
    )
    nll = nn.NLLLoss(reduction="mean")

    epochs = int(tcfg["epochs"])
    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(float(tcfg["warmup_epochs"]) * steps_per_epoch))
    eta_ratio = 0.01

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1.0 / warmup_steps, (step + 1) / warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return eta_ratio + (1.0 - eta_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)
    amp_enabled = bool(tcfg.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    patience_limit = int(tcfg.get("early_stop_patience", 10))

    best_score, best_epoch, patience = -1.0, -1, 0
    history = []
    print(f"\n===== fold {fold}/{num_folds - 1}: train={len(tr_df)} val={len(va_df)} "
          f"model={mcfg['name']} size={mcfg['img_size']} device={device} =====")
    print(f"       class_weights={None if class_w is None else np.round(class_w.numpy(), 4).tolist()} "
          f"loss_smoothing={tcfg.get('label_smoothing')} tta_eval={tcfg.get('eval_tta')}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            if float(tcfg.get("grad_clip", 0)) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            n = images.size(0)
            run_loss += float(loss.detach()) * n
            run_correct += int((logits.detach().argmax(1) == labels).sum())
            run_n += n
        train_loss, train_acc = run_loss / run_n, run_correct / run_n

        # 验证（训练过程中不开启 TTA，保证速度）
        val_probs, val_labels, _ = predict_probs(model, val_loader, device, tta=False, use_amp=amp_enabled)
        val_metrics = compute_metrics(val_labels, val_probs)
        p_true = val_probs[np.arange(len(val_labels)), val_labels]
        val_loss = float(-np.log(np.clip(p_true, 1e-12, 1.0)).mean())
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[-1]["lr"],
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "val_qwk": round(val_metrics["quadratic_weighted_kappa"], 5),
            "seconds": round(elapsed, 1),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False, encoding="utf-8-sig")

        score = val_metrics["macro_f1"]
        flag = ""
        if score > best_score:
            best_score, best_epoch, patience = score, epoch, 0
            torch.save(
                {
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "cfg": cfg,
                    "classes": GRADES,
                    "fold": fold,
                    "epoch": epoch,
                    "best_score": float(score),
                    "val_metrics": val_metrics,
                },
                fold_dir / "best.pt",
            )
            flag = " *best"
        else:
            patience += 1
        print(
            f"  ep {epoch:02d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_metrics['accuracy']:.4f} "
            f"f1 {val_metrics['macro_f1']:.4f} qwk {val_metrics['quadratic_weighted_kappa']:.4f} | "
            f"{elapsed:.1f}s{flag}"
        )
        if patience >= patience_limit:
            print(f"  [early stop] 连续 {patience_limit} 个 epoch 未提升，提前结束（best epoch={best_epoch}）")
            break

    # 载入最优权重，用 TTA 重新预测验证集并保存，供 OOF 与推理集成使用
    ckpt = torch.load(fold_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    use_tta = bool(tcfg.get("eval_tta", True))
    val_probs, val_labels, val_idx = predict_probs(model, val_loader, device, tta=use_tta, use_amp=amp_enabled)
    order = np.argsort(val_idx)
    val_probs, val_labels, val_idx = val_probs[order], val_labels[order], val_idx[order]
    val_metrics_tta = compute_metrics(val_labels, val_probs)
    pred_df = predictions_frame(va_df["path"].tolist(), val_labels, val_probs, groups=va_df["group"].tolist())
    pred_df.insert(0, "fold", fold)
    pred_df.to_csv(fold_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")

    summary = {
        "fold": fold,
        "model": mcfg["name"],
        "img_size": int(mcfg["img_size"]),
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
        "best_val_macro_f1_no_tta": float(best_score),
        "val_accuracy_tta": float(val_metrics_tta["accuracy"]),
        "val_macro_f1_tta": float(val_metrics_tta["macro_f1"]),
        "val_qwk_tta": float(val_metrics_tta["quadratic_weighted_kappa"]),
        "tta": use_tta,
        "best_val_metrics_no_tta": ckpt.get("val_metrics", {}),
        "val_metrics_tta": val_metrics_tta,
    }
    with open(metric_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    save_metrics(val_metrics_tta, fold_dir, prefix="val_tta_")
    print(f"[fold {fold}] 最优 epoch={best_epoch} | 验证集(无TTA) macro-F1={best_score:.4f} | "
          f"验证集(TTA={use_tta}) acc={val_metrics_tta['accuracy']:.4f} macro-F1={val_metrics_tta['macro_f1']:.4f}")
    print(format_report(val_metrics_tta))
    return summary


def aggregate_oof(run_dir: Path, num_folds: int, class_names: list[str] = GRADES) -> dict | None:
    """汇总所有折的验证集预测，得到全量数据的 out-of-fold 指标。"""
    run_dir = Path(run_dir)
    files = sorted(run_dir.glob("fold_*/val_predictions.csv"))
    if not files:
        print("[oof] 没有找到任何 fold 验证集预测，跳过 OOF 汇总")
        return None
    dfs = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig")
        dfs.append(d)
        print(f"[oof] 读入 {f.relative_to(run_dir)}: {len(d)} 条")
    oof = pd.concat(dfs, ignore_index=True)
    oof = oof.drop_duplicates(subset=["path"], keep="first")
    prob_cols = [f"prob_{g}" for g in class_names]
    probs = oof[prob_cols].to_numpy(dtype=float)
    y_true = oof["true"].map({g: i for i, g in enumerate(class_names)}).to_numpy()
    metrics = compute_metrics(y_true, probs, class_names)
    oof.to_csv(run_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    save_metrics(metrics, run_dir, prefix="oof_")
    print("\n===== 全量数据 Out-Of-Fold (OOF) 指标 =====")
    print(format_report(metrics))
    return metrics
