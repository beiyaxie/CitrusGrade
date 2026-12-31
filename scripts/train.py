"""训练入口：按果子分组 K 折微调 ConvNeXt-Tiny，并汇总 OOF 指标。

用法:
    python scripts/train.py --config configs/convnext_tiny.yaml --folds all
    python scripts/train.py --config configs/convnext_tiny.yaml --folds 0,1
    python scripts/train.py --config configs/convnext_tiny.yaml --folds all --overwrite
    python scripts/train.py --config configs/convnext_tiny.yaml --epochs 2 --out runs/debug   # 快速冒烟
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

import citrus_grade  # noqa: E402,F401
from citrus_grade.config import load_config, resolve, save_yaml  # noqa: E402
from citrus_grade.data import GRADES, prepare_dataset  # noqa: E402
from citrus_grade.engine import aggregate_oof, get_device, train_one_fold  # noqa: E402
from citrus_grade.plots import plot_confusion_matrix, plot_training_curves  # noqa: E402


def parse_folds(text: str, num_folds: int) -> list[int]:
    text = str(text).strip().lower()
    if text in ("all", "-1", ""):
        return list(range(num_folds))
    folds = sorted({int(x) for x in text.split(",") if x.strip() != ""})
    for k in folds:
        if k < 0 or k >= num_folds:
            raise ValueError(f"fold {k} 超出范围 0..{num_folds - 1}")
    return folds


def main() -> None:
    ap = argparse.ArgumentParser(description="CitrusGrade 训练")
    ap.add_argument("--config", default="configs/convnext_tiny.yaml")
    ap.add_argument("--folds", default="all", help="all 或逗号分隔的折号，如 0,1")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已训练完成的折")
    ap.add_argument("--rebuild-data", action="store_true", help="重新扫描数据并重建分折")
    ap.add_argument("--device", default="", help="默认自动选择 cuda/cpu，如 cuda:0 或 cpu")
    ap.add_argument("--epochs", type=int, default=0, help="覆盖配置中的 epochs（调试用）")
    ap.add_argument("--batch-size", type=int, default=0, help="覆盖配置中的 batch_size")
    ap.add_argument("--model", default="", help="覆盖配置中的 timm 模型名")
    ap.add_argument("--img-size", type=int, default=0, help="覆盖配置中的 img_size")
    ap.add_argument("--out", default="", help="覆盖输出目录 out.dir")
    ap.add_argument("--no-tta", action="store_true", help="关闭验证/推理 TTA")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs > 0:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size > 0:
        cfg["train"]["batch_size"] = args.batch_size
    if args.model:
        cfg["model"]["name"] = args.model
    if args.img_size > 0:
        cfg["model"]["img_size"] = args.img_size
        cfg["model"]["eval_resize"] = int(round(args.img_size * 1.14))
    if args.out:
        cfg["out"]["dir"] = args.out
    if args.no_tta:
        cfg["train"]["eval_tta"] = False

    t_start = time.time()
    df, _ = prepare_dataset(cfg, rebuild=args.rebuild_data)
    data_root = resolve(cfg["data"]["root"])
    cfg["_data_root"] = str(data_root)

    run_dir = resolve(cfg["out"]["dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    public_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    save_yaml(public_cfg, run_dir / "config.yaml")

    device = get_device(args.device or None)
    num_folds = int(cfg["data"]["num_folds"])
    folds = parse_folds(args.folds, num_folds)
    print(f"[train] run_dir={run_dir}")
    print(f"[train] device={device} folds={folds} epochs={cfg['train']['epochs']} batch={cfg['train']['batch_size']}")
    if device.type == "cuda":
        print(f"[train] GPU={__import__('torch').cuda.get_device_name(0)}")

    summaries = []
    for fold in folds:
        s = train_one_fold(cfg, df, fold, run_dir, device, overwrite=args.overwrite)
        if s is not None:
            summaries.append(s)

    # 汇总所有存在的折
    rows = []
    for k in range(num_folds):
        mf = run_dir / f"fold_{k}" / "fold_metrics.json"
        if mf.exists():
            with open(mf, "r", encoding="utf-8") as f:
                m = json.load(f)
            rows.append(
                {
                    "fold": k,
                    "best_epoch": m["best_epoch"],
                    "epochs_run": m["epochs_run"],
                    "val_macro_f1_no_tta": m["best_val_macro_f1_no_tta"],
                    "val_acc_tta": m["val_accuracy_tta"],
                    "val_macro_f1_tta": m["val_macro_f1_tta"],
                    "val_qwk_tta": m["val_qwk_tta"],
                }
            )
    if rows:
        sdf = pd.DataFrame(rows)
        sdf.to_csv(run_dir / "fold_summary.csv", index=False, encoding="utf-8-sig")
        print("\n===== 各折汇总 =====")
        print(sdf.to_string(index=False))
        if len(sdf) > 1:
            print(f"mean±std: acc={sdf['val_acc_tta'].mean():.4f}±{sdf['val_acc_tta'].std():.4f}  "
                  f"macro-F1={sdf['val_macro_f1_tta'].mean():.4f}±{sdf['val_macro_f1_tta'].std():.4f}  "
                  f"qwk={sdf['val_qwk_tta'].mean():.4f}±{sdf['val_qwk_tta'].std():.4f}")

    oof = aggregate_oof(run_dir, num_folds, GRADES)
    plot_training_curves(run_dir, run_dir / "training_curves.png")
    if oof is not None:
        plot_confusion_matrix(oof, run_dir / "confusion_matrix_oof.png", normalize=True, title="CitrusGrade OOF")
        plot_confusion_matrix(oof, run_dir / "confusion_matrix_oof_counts.png", normalize=False, title="CitrusGrade OOF")
    print(f"\n[train] 完成，用时 {(time.time() - t_start) / 60:.1f} 分钟。输出目录: {run_dir}")


if __name__ == "__main__":
    main()
