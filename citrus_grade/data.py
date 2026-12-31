"""数据扫描、分组划分、Dataset 与图像增强.

数据约定（1228 复核包）:
    1228复核包/<编号>/<等级>/<batch>_<line>_<sample>_<view>.png
同一 `<编号>_<line>_<sample>` 是同一颗果子的多个拍摄面，属于同一 group，
划分 train/val 时必须以 group 为单位，避免同一颗果子的不同面泄漏到验证集。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .config import PROJECT_ROOT, resolve

GRADES = ["A", "B", "C", "E"]
GRADE_TO_IDX = {g: i for i, g in enumerate(GRADES)}
GRADE_DESC_ZH = {
    "A": "A级(干净，基本无瑕疵)",
    "B": "B级(小瑕疵：几个小点、很淡的印)",
    "C": "C级(中等瑕疵：一小片斑，或散开的点和细线)",
    "E": "E级(大瑕疵：明显的疤、深色斑块、成片的斑、烂)",
}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
FNAME_RE = re.compile(r"^(?P<batch>[^_]+)_(?P<line>[^_]+)_(?P<sample>\d+)_(?P<view>[a-zA-Z]*)\.\w+$")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# 扫描与索引
# --------------------------------------------------------------------------- #
def _parse_name(filename: str, number: str):
    m = FNAME_RE.match(filename)
    if not m:
        return "", "", "", "", f"{number}/{Path(filename).stem}"
    batch, line, sample, view = m.group("batch"), m.group("line"), m.group("sample"), m.group("view").lower()
    group = f"{number}_{line}_{sample}"
    return batch, line, sample, view, group


def _grade_dirs(base: Path, grades: list[str]) -> list[tuple[str, Path]]:
    return [(g, base / g) for g in grades if (base / g).is_dir()]


def scan_dataset(root: str | Path, grades: list[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    """扫描带等级子目录的数据集根目录（root 直接含 A/B/C/E，或 root/<编号>/A...）。

    只读取 `grades` 指定子目录里的图片，`拿不准`、`复核标准`、exe、txt 等自动忽略。
    """
    grades = grades or GRADES
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"数据根目录不存在: {root}")

    rows = []
    skipped = Counter()
    containers: list[tuple[str, Path]] = []  # (number, dir containing grade subdirs)
    if _grade_dirs(root, grades):
        containers.append((root.name, root))
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and not _grade_dirs(sub, grades):
            # 可能还有一层（例如 1号/A 上面再套一层），做一次向下兼容
            for sub2 in sorted(sub.iterdir()):
                if sub2.is_dir() and _grade_dirs(sub2, grades):
                    containers.append((f"{sub.name}/{sub2.name}", sub2))
        elif sub.is_dir():
            containers.append((sub.name, sub))
    if not containers:
        raise RuntimeError(f"在 {root} 下没有找到任何等级子目录 {grades}")

    for number, base in containers:
        for grade, gdir in _grade_dirs(base, grades):
            for f in sorted(gdir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
                    continue
                try:
                    with Image.open(f) as im:
                        w, h = im.size
                        im.verify()
                except Exception as exc:  # noqa: BLE001
                    skipped["unreadable"] += 1
                    print(f"[warn] 无法读取图片，已跳过: {f} ({exc})")
                    continue
                batch, line, sample, view, group = _parse_name(f.name, number)
                rows.append(
                    {
                        "path": f.relative_to(root).as_posix(),
                        "number": number,
                        "grade": grade,
                        "label": GRADE_TO_IDX[grade],
                        "batch": batch,
                        "line": line,
                        "sample": sample,
                        "view": view,
                        "group": group,
                        "width": w,
                        "height": h,
                    }
                )

    if not rows:
        raise RuntimeError(f"在 {root} 下没有找到任何图片")
    df = pd.DataFrame(rows)
    if verbose:
        print(f"[scan] 图片总数: {len(df)}  果子组数(group): {df['group'].nunique()}")
        counts = df["grade"].value_counts().reindex(grades).fillna(0).astype(int)
        print("[scan] 各等级数量: " + ", ".join(f"{g}={c}" for g, c in counts.items()))
        print(f"[scan] 图像尺寸: {df['width'].min()}x{df['height'].min()} ~ {df['width'].max()}x{df['height'].max()}")
        skipped_other = {}
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and not _grade_dirs(sub, grades):
                names = [p.name for p in sub.iterdir() if p.is_dir()]
                if names:
                    skipped_other[sub.name] = names
        if skipped_other:
            print(f"[scan] 已忽略的非等级目录: {skipped_other}")
        if skipped:
            print(f"[scan] 跳过异常文件: {dict(skipped)}")
    return df


# --------------------------------------------------------------------------- #
# 索引 & 分组 K 折划分
# --------------------------------------------------------------------------- #
def index_path(cfg: dict) -> Path:
    return resolve(cfg["data"]["index_csv"])


def splits_path(cfg: dict) -> Path:
    return resolve(cfg["data"]["splits_json"])


def prepare_dataset(cfg: dict, rebuild: bool = False, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """生成/读取 index.csv 与 splits.json（按果子 group 的 StratifiedGroupKFold）。"""
    grades = cfg["data"]["grades"]
    data_root = resolve(cfg["data"]["root"])
    idx_p, spl_p = index_path(cfg), splits_path(cfg)
    num_folds = int(cfg["data"]["num_folds"])
    seed = int(cfg["data"]["seed"])

    need_index = rebuild or not idx_p.exists()
    if not need_index:
        df = pd.read_csv(idx_p, dtype={"sample": str, "view": str})
        # 如果数据根目录下图片数量变化，自动重建
        if len(df) == 0 or not Path(data_root / df.iloc[0]["path"]).exists():
            need_index = True
    if need_index:
        if verbose:
            print(f"[data] 扫描数据集: {data_root}")
        df = scan_dataset(data_root, grades, verbose=verbose)
        df["label"] = df["grade"].map(GRADE_TO_IDX)
        idx_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(idx_p, index=False, encoding="utf-8-sig")
        if verbose:
            print(f"[data] 索引已写入: {idx_p}")
    elif verbose:
        print(f"[data] 读取已有索引: {idx_p} ({len(df)} 张)")

    need_splits = rebuild or not spl_p.exists()
    splits = None
    if not need_splits:
        with open(spl_p, "r", encoding="utf-8") as f:
            splits = json.load(f)
        if splits.get("num_folds") != num_folds or splits.get("seed") != seed:
            need_splits = True
        elif set(splits.get("group_to_fold", {})) != set(df["group"].unique()):
            need_splits = True

    if need_splits:
        from sklearn.model_selection import StratifiedGroupKFold

        g = df.groupby("group").agg(label_worst=("label", "max"), n=("label", "size")).reset_index()
        # 组内最严重等级作为该组的分层标签
        sgkf = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        group_to_fold = {}
        for fold, (_, val_idx) in enumerate(sgkf.split(g, y=g["label_worst"], groups=g["group"])):
            for grp in g.iloc[val_idx]["group"]:
                group_to_fold[str(grp)] = int(fold)
        splits = {
            "num_folds": num_folds,
            "seed": seed,
            "group_key": "<编号>_<line>_<sample>（同一颗果子）",
            "group_to_fold": group_to_fold,
        }
        spl_p.parent.mkdir(parents=True, exist_ok=True)
        with open(spl_p, "w", encoding="utf-8") as f:
            json.dump(splits, f, ensure_ascii=False, indent=1)
        if verbose:
            print(f"[split] 已按果子分组生成 {num_folds} 折划分: {spl_p}")

    df = df.copy()
    df["fold"] = df["group"].map(splits["group_to_fold"]).astype(int)
    if verbose:
        for k in range(num_folds):
            tr = df[df["fold"] != k]
            va = df[df["fold"] == k]
            inter = set(tr["group"]) & set(va["group"])
            assert not inter, "train/val 存在同一颗果子泄漏!"
            vc = va["grade"].value_counts().reindex(grades).fillna(0).astype(int)
            print(
                f"[split] fold {k}: train={len(tr)} val={len(va)} val_groups={va['group'].nunique()} "
                f"val_A/B/C/E={vc.tolist()} 组泄漏=0"
            )
    return df, splits


# --------------------------------------------------------------------------- #
# 图像增强 & Dataset
# --------------------------------------------------------------------------- #
def build_train_transform(cfg: dict) -> T.Compose:
    size = int(cfg["model"]["img_size"])
    aug = cfg["train"]["augment"]
    b, c, s, h = aug["color_jitter"]
    ops = [
        T.RandomResizedCrop(size, scale=tuple(aug["rrc_scale"]), ratio=tuple(aug["rrc_ratio"]),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(float(aug["hflip"])),
    ]
    if float(aug.get("vflip", 0)) > 0:
        ops.append(T.RandomVerticalFlip(float(aug["vflip"])))
    if float(aug.get("rotation", 0)) > 0:
        ops.append(T.RandomRotation(float(aug["rotation"]), interpolation=T.InterpolationMode.BILINEAR, fill=0))
    ops += [
        T.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    erasing = float(aug.get("random_erasing", 0))
    if erasing > 0:
        ops.append(T.RandomErasing(p=erasing, scale=(0.02, 0.06), ratio=(0.3, 3.3), value=0.0))
    return T.Compose(ops)


def build_eval_transform(cfg: dict) -> T.Compose:
    size = int(cfg["model"]["img_size"])
    resize = int(cfg["model"].get("eval_resize", int(round(size * 1.14))))
    return T.Compose(
        [
            T.Resize(resize, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class CitrusDataset(Dataset):
    """返回 (image, label, index) 或 (image, path)（无标签推理时）。"""

    def __init__(self, df: pd.DataFrame | None, data_root: str | Path, transform=None, paths: list[str] | None = None):
        self.data_root = Path(data_root)
        if df is not None:
            self.paths = [str(self.data_root / p) for p in df["path"].tolist()]
            self.labels = df["label"].astype(int).tolist() if "label" in df.columns else None
        else:
            self.paths = list(paths or [])
            self.labels = None
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.labels is not None:
            return img, self.labels[i], i
        return img, self.paths[i]


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, workers: int, seed: int = 0) -> torch.utils.data.DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=max(0, int(workers)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(workers and int(workers) > 0),
        generator=g,
        drop_last=False,
    )
