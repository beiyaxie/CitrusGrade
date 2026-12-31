"""配置加载与路径解析."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "data": {
        "root": "",
        "grades": ["A", "B", "C", "E"],
        "index_csv": "data/index.csv",
        "splits_json": "data/splits.json",
        "num_folds": 5,
        "seed": 42,
    },
    "model": {
        "name": "convnext_tiny.fb_in22k_ft_in1k",
        "pretrained": True,
        "img_size": 224,
        "eval_resize": 256,
        "drop_rate": 0.2,
        "drop_path_rate": 0.2,
    },
    "train": {
        "epochs": 30,
        "batch_size": 32,
        "workers": 4,
        "weight_decay": 0.05,
        "lr_backbone": 3.0e-4,
        "lr_head": 1.0e-3,
        "warmup_epochs": 3,
        "label_smoothing": 0.1,
        "class_weight": "sqrt",
        "grad_clip": 1.0,
        "amp": True,
        "early_stop_patience": 10,
        "seed": 42,
        "eval_tta": True,
        "augment": {
            "rrc_scale": [0.7, 1.0],
            "rrc_ratio": [0.85, 1.18],
            "rotation": 15,
            "hflip": 0.5,
            "vflip": 0.2,
            "color_jitter": [0.2, 0.2, 0.15, 0.02],
            "random_erasing": 0.1,
        },
    },
    "out": {
        "dir": "runs/convnext_tiny",
    },
    # 几何测径 / 颜色 / 协议输出（不参与模型训练）
    "measure": {
        "mm_per_px": 0.5049,
        "mm_offset": 3.74,
        "min_area_ratio": 0.02,
        "orange_hue_range": [4, 28],
        "orange_sat_min": 50,
        "orange_val_min": 40,
        "orange_ratio_threshold": 0.5,
        "edge_erode": 5,
        "orange_label": "橙",
        "non_orange_label": "非橙",
        "empty_label": "无",
    },
    "protocol": {
        "host": "127.0.0.1",
        "port": 49401,
        "channel": 1,
        "total_cups": 638,
        "heartbeat_interval": 3.0,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve(p: str | Path) -> Path:
    """相对路径一律相对项目根目录解析."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_config(path: str | Path) -> dict:
    path = resolve(path)
    with open(path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, user_cfg)
    return cfg


def save_yaml(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)
