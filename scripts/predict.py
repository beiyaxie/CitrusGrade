"""用训练好的集成模型给单张图片或整个文件夹预测等级。

用法:
    python scripts/predict.py --run runs/convnext_tiny --source "D:/待检图片/xxx.png"
    python scripts/predict.py --run runs/convnext_tiny --source "D:/待检图片" --out outputs/result.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

import citrus_grade  # noqa: E402,F401
from citrus_grade.config import resolve  # noqa: E402
from citrus_grade.data import GRADE_DESC_ZH, IMG_EXTS  # noqa: E402
from citrus_grade.inference import EnsemblePredictor  # noqa: E402


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        return files
    raise FileNotFoundError(f"路径不存在: {source}")


def main() -> None:
    ap = argparse.ArgumentParser(description="CitrusGrade 预测")
    ap.add_argument("--run", default="runs/convnext_tiny", help="训练输出目录")
    ap.add_argument("--source", required=True, help="单张图片路径或图片文件夹")
    ap.add_argument("--out", default="", help="结果 CSV 路径（默认 outputs/predictions_<名称>.csv）")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    source = resolve(args.source)
    files = collect_images(source)
    if not files:
        print(f"[predict] {source} 下没有找到图片 ({sorted(IMG_EXTS)})")
        return
    predictor = EnsemblePredictor(args.run, device=args.device or None, tta=not args.no_tta)
    probs = predictor.predict_paths(files, batch_size=args.batch_size, workers=args.workers)
    names = predictor.class_names
    pred_idx = probs.argmax(axis=1)
    pred = [names[i] for i in pred_idx]

    out_csv = resolve(args.out) if args.out else PROJECT_ROOT / "outputs" / f"predictions_{source.stem}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "file": [str(f) for f in files],
        "file_name": [f.name for f in files],
        "pred": pred,
        "pred_desc": [GRADE_DESC_ZH.get(g, g) for g in pred],
        "confidence": probs.max(axis=1).round(6),
    }
    for i, g in enumerate(names):
        data[f"prob_{g}"] = probs[:, i].round(6)
    df = pd.DataFrame(data)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"\n[predict] 共 {len(files)} 张，用时 {time.time() - t0:.1f}s，结果已保存: {out_csv}")
    print("\n预测等级分布:")
    print(df["pred"].value_counts().reindex(names).fillna(0).astype(int).to_string())
    if len(files) <= 30:
        show = df[["file_name", "pred", "confidence"]].copy()
        print("\n" + show.to_string(index=False))
    else:
        print("\n前 20 条:")
        print(df[["file_name", "pred", "confidence"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
