"""端到端检测并按“第三方外检对接接口协议”格式导出 NDJSON。

每条结果 = 瑕疵等级模型(A/B/C/E) + 几何测径(mm) + 颜色规则(橙/非橙) + 空杯判断。
ch / cup 为模拟值（顺序递增，按 638 回绕）；真实现场需接入 Modbus PLC 读 40003 后换算。

用法:
    python scripts/export_protocol.py --run runs/convnext_tiny --source "D:/待检图片"
    python scripts/export_protocol.py --run runs/convnext_tiny --source "D:/待检图片" --ch 2 --cup-start 10 --debug-dir outputs/debug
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
from citrus_grade.config import load_config, resolve  # noqa: E402
from citrus_grade.data import IMG_EXTS  # noqa: E402
from citrus_grade.inference import EnsemblePredictor  # noqa: E402
from citrus_grade.measure import draw_debug, get_measure_cfg, measure_bgr, read_image_bgr  # noqa: E402


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    raise FileNotFoundError(f"路径不存在: {source}")


def main() -> None:
    ap = argparse.ArgumentParser(description="CitrusGrade 协议格式导出 (NDJSON)")
    ap.add_argument("--config", default="configs/convnext_tiny.yaml")
    ap.add_argument("--run", default="runs/convnext_tiny")
    ap.add_argument("--source", required=True, help="单张图片或图片文件夹")
    ap.add_argument("--out", default="", help="NDJSON 输出路径（默认 outputs/protocol_<名称>.ndjson）")
    ap.add_argument("--ch", type=int, default=0, help="通道号 1~4（默认取配置 protocol.channel）")
    ap.add_argument("--cup-start", type=int, default=1, help="模拟起始果杯号 1~638")
    ap.add_argument("--mm-per-px", type=float, default=0.0, help="覆盖配置中的比例尺斜率")
    ap.add_argument("--mm-offset", type=float, default=None, help="覆盖配置中的比例尺截距")
    ap.add_argument("--debug-dir", default="", help="可选：保存分割/直径可视化图到该目录")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    mcfg = get_measure_cfg(cfg)
    if args.mm_per_px > 0:
        mcfg["mm_per_px"] = args.mm_per_px
    if args.mm_offset is not None:
        mcfg["mm_offset"] = args.mm_offset
    pcfg = cfg["protocol"]
    ch = int(args.ch) if args.ch else int(pcfg["channel"])
    if not 1 <= ch <= 4:
        raise ValueError("ch 必须在 1~4")
    total_cups = int(pcfg["total_cups"])
    empty_label = mcfg["empty_label"]
    non_orange_label = mcfg["non_orange_label"]

    source = resolve(args.source)
    files = collect_images(source)
    if not files:
        raise RuntimeError(f"{source} 下没有找到图片")

    predictor = EnsemblePredictor(args.run, device=args.device or None, tta=not args.no_tta)
    probs = predictor.predict_paths(files, batch_size=args.batch_size, workers=args.workers)
    class_names = predictor.class_names

    out_ndjson = resolve(args.out) if args.out else PROJECT_ROOT / "outputs" / f"protocol_{source.stem}.ndjson"
    out_ndjson.parent.mkdir(parents=True, exist_ok=True)
    out_csv = out_ndjson.with_suffix(".csv")
    debug_dir = resolve(args.debug_dir) if args.debug_dir else None
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)

    lines, rows = [], []
    cup = int(args.cup_start)
    if not 1 <= cup <= total_cups:
        raise ValueError(f"cup-start 必须在 1~{total_cups}")

    for i, f in enumerate(files):
        bgr = read_image_bgr(f)
        if bgr is None:
            print(f"[warn] 无法读取图片，已跳过: {f}")
            continue
        res = measure_bgr(bgr, {"measure": mcfg})
        if debug_dir is not None:
            import cv2

            cv2.imencode(".png", draw_debug(bgr, res))[1].tofile(str(debug_dir / f"{i:05d}_{f.stem}.png"))

        if res.is_empty:
            rec = {"ch": ch, "cup": cup, "diameter": 0, "color": empty_label, "defect": empty_label}
            row = {
                "file": str(f), "file_name": f.name, "ch": ch, "cup": cup, "is_empty": True,
                "diameter_px": 0.0, "diameter_mm": 0.0, "color": empty_label, "orange_ratio": 0.0,
                "defect": empty_label, "confidence": 0.0,
            }
        else:
            probs_i = probs[i]
            pred_idx = int(probs_i.argmax())
            defect = class_names[pred_idx]
            diameter_mm = round(res.diameter_mm, 1)
            rec = {"ch": ch, "cup": cup, "diameter": diameter_mm, "color": res.color, "defect": defect}
            row = {
                "file": str(f), "file_name": f.name, "ch": ch, "cup": cup, "is_empty": False,
                "diameter_px": round(res.diameter_px, 2), "diameter_mm": diameter_mm, "color": res.color,
                "orange_ratio": round(res.orange_ratio, 4), "defect": defect,
                "confidence": round(float(probs_i[pred_idx]), 6),
            }
        for j, g in enumerate(class_names):
            row[f"prob_{g}"] = round(float(probs[i][j]), 6)
        lines.append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
        rows.append(row)
        cup = (cup % total_cups) + 1

    with open(out_ndjson, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"\n[protocol] 共 {len(lines)} 张，用时 {time.time() - t0:.1f}s")
    print(f"[protocol] NDJSON: {out_ndjson}")
    print(f"[protocol] CSV   : {out_csv}")
    print("\n前 5 行 NDJSON 预览:")
    for line in lines[:5]:
        print("  " + line)
    df = pd.DataFrame(rows)
    print("\n统计: 空杯=%d, 颜色=%s, 等级=%s" % (
        int(df["is_empty"].sum()),
        df["color"].value_counts().to_dict(),
        df["defect"].value_counts().to_dict(),
    ))
    print("直径(mm): min=%.1f  median=%.1f  max=%.1f  (公式: 像素 × %.4f + %.2f)" % (
        df["diameter_mm"].min(), df["diameter_mm"].median(), df["diameter_mm"].max(),
        mcfg["mm_per_px"], mcfg.get("mm_offset", 0.0)))


if __name__ == "__main__":
    main()
