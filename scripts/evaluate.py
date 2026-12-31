"""在带等级标注的外部数据上评估训练好的集成模型；不带 --data-root 时显示已有 OOF 指标。

用法:
    python scripts/evaluate.py --run runs/convnext_tiny
    python scripts/evaluate.py --run runs/convnext_tiny --data-root "D:/新复核包"
    python scripts/evaluate.py --run runs/convnext_tiny --data-root "D:/新复核包" --out runs/convnext_tiny/eval_new
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import citrus_grade  # noqa: E402,F401
from citrus_grade.config import resolve  # noqa: E402
from citrus_grade.data import CitrusDataset, build_eval_transform, make_loader, scan_dataset  # noqa: E402
from citrus_grade.inference import EnsemblePredictor  # noqa: E402
from citrus_grade.metrics import compute_metrics, format_report, predictions_frame, save_metrics  # noqa: E402
from citrus_grade.plots import plot_confusion_matrix  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="CitrusGrade 评估")
    ap.add_argument("--run", default="runs/convnext_tiny", help="训练输出目录")
    ap.add_argument("--data-root", default="", help="带 A/B/C/E 子目录的外部标注数据；留空则查看 OOF 指标")
    ap.add_argument("--out", default="", help="评估结果输出目录（默认 <run>/eval_external）")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    run_dir = resolve(args.run)
    if not args.data_root:
        mf = run_dir / "oof_metrics.json"
        rf = run_dir / "oof_report.txt"
        if not mf.exists():
            raise FileNotFoundError(f"未找到 {mf}，请先训练，或使用 --data-root 指定外部评估数据")
        with open(mf, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        print(rf.read_text(encoding="utf-8") if rf.exists() else format_report(metrics))
        return

    root = resolve(args.data_root)
    df = scan_dataset(root, verbose=True)
    predictor = EnsemblePredictor(run_dir, device=args.device or None, tta=not args.no_tta)
    paths = [str(root / p) for p in df["path"]]
    ds = CitrusDataset(None, ".", predictor.transform, paths=paths)
    loader = make_loader(ds, args.batch_size, False, args.workers)
    import numpy as np
    from citrus_grade.engine import predict_probs

    probs = np.zeros((len(paths), len(predictor.class_names)))
    for model in predictor.models:
        p, _, idx = predict_probs(model, loader, predictor.device, tta=predictor.tta, use_amp=predictor.use_amp)
        probs[idx] += p / len(predictor.models)

    class_names = predictor.class_names
    y_true = df["grade"].map({g: i for i, g in enumerate(class_names)}).to_numpy()
    metrics = compute_metrics(y_true, probs, class_names)
    out_dir = resolve(args.out) if args.out else run_dir / "eval_external"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, out_dir)
    predictions_frame(df["path"].tolist(), y_true, probs, class_names, groups=df["group"].tolist()).to_csv(
        out_dir / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    plot_confusion_matrix(metrics, out_dir / "confusion_matrix.png", normalize=True, title="CitrusGrade External Eval")
    print("\n===== 外部数据评估结果 =====")
    print(format_report(metrics))
    print(f"\n结果已保存到: {out_dir}")


if __name__ == "__main__":
    main()
