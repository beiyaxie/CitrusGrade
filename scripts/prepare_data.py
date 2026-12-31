"""扫描数据集、生成 index.csv 与按果子分组的分折文件 splits.json，并打印统计。

用法:
    python scripts/prepare_data.py --config configs/convnext_tiny.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import citrus_grade  # noqa: E402,F401  (设置 HF 镜像环境变量)
from citrus_grade.config import load_config, resolve  # noqa: E402
from citrus_grade.data import prepare_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/convnext_tiny.yaml")
    ap.add_argument("--rebuild", action="store_true", help="忽略已有索引与划分，重新扫描生成")
    args = ap.parse_args()

    cfg = load_config(args.config)
    df, splits = prepare_dataset(cfg, rebuild=args.rebuild)
    print("\n各编号 x 等级 数量:")
    print(df.pivot_table(index="number", columns="grade", values="path", aggfunc="count", fill_value=0))
    print("\n各折验证集等级分布:")
    tab = df.pivot_table(index="fold", columns="grade", values="path", aggfunc="count", fill_value=0)
    tab["total"] = tab.sum(axis=1)
    print(tab)
    print(f"\n索引: {resolve(cfg['data']['index_csv'])}")
    print(f"划分: {resolve(cfg['data']['splits_json'])}")


if __name__ == "__main__":
    main()
