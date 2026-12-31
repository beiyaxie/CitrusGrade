"""集成推理：加载 run 目录下所有 fold_*/best.pt，概率平均 + 可选 TTA."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import resolve
from .data import GRADES, CitrusDataset, build_eval_transform, make_loader
from .engine import get_device, predict_probs
from .models import build_model


class EnsemblePredictor:
    def __init__(self, run_dir: str | Path, device: str | None = None, tta: bool = True):
        self.run_dir = resolve(run_dir)
        ckpt_paths = sorted(self.run_dir.glob("fold_*/best.pt"))
        if not ckpt_paths:
            single = self.run_dir / "best.pt"
            if single.exists():
                ckpt_paths = [single]
            else:
                raise FileNotFoundError(f"在 {self.run_dir} 下没有找到训练好的模型 (fold_*/best.pt)")

        self.device = get_device(device)
        self.tta = bool(tta)
        self.ckpt_paths = ckpt_paths
        ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
        self.cfg = ckpts[0]["cfg"]
        self.class_names = ckpts[0].get("classes", GRADES)
        self.img_size = int(self.cfg["model"]["img_size"])
        self.transform = build_eval_transform(self.cfg)
        self.use_amp = bool(self.cfg["train"].get("amp", True) and self.device.type == "cuda")

        self.models = []
        for p, ck in zip(ckpt_paths, ckpts):
            # 推理时只用 checkpoint 里的权重，关闭 pretrained 避免 timm 联网校验/下载预训练权重
            model = build_model(self.cfg, num_classes=len(self.class_names), pretrained=False)
            model.load_state_dict(ck["model"])
            model.eval().to(self.device)
            self.models.append(model)
        print(f"[predictor] 加载 {len(self.models)} 个模型: {[str(p.relative_to(self.run_dir)) for p in ckpt_paths]}")
        print(f"[predictor] backbone={self.cfg['model']['name']} img_size={self.img_size} device={self.device} tta={self.tta}")

    @torch.no_grad()
    def predict_paths(self, paths: list[str | Path], batch_size: int = 32, workers: int = 2) -> np.ndarray:
        paths = [str(p) for p in paths]
        if not paths:
            return np.zeros((0, len(self.class_names)), dtype=np.float32)
        ds = CitrusDataset(None, ".", transform=self.transform, paths=paths)
        loader = make_loader(ds, batch_size=batch_size, shuffle=False, workers=workers)
        probs = np.zeros((len(paths), len(self.class_names)), dtype=np.float64)
        for model in self.models:
            p, _, idx = predict_probs(model, loader, self.device, tta=self.tta, use_amp=self.use_amp)
            probs[idx] += p / len(self.models)
        return probs
