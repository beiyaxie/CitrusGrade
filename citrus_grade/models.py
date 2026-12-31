"""模型构建（timm 预训练主干 + 自定义分类头）."""
from __future__ import annotations

import torch.nn as nn

from .data import GRADES


def build_model(cfg: dict, num_classes: int | None = None, pretrained: bool | None = None) -> nn.Module:
    mcfg = cfg["model"]
    import timm  # 延迟导入，确保 HF_ENDPOINT 环境变量已生效

    use_pretrained = bool(mcfg.get("pretrained", True)) if pretrained is None else bool(pretrained)
    model = timm.create_model(
        mcfg["name"],
        pretrained=use_pretrained,
        num_classes=num_classes or len(GRADES),
        drop_rate=float(mcfg.get("drop_rate", 0.0)),
        drop_path_rate=float(mcfg.get("drop_path_rate", 0.0)),
    )
    return model


def build_param_groups(model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float):
    """分类头使用更大学习率；bias / norm 参数不做 weight decay."""
    try:
        head_ids = {id(p) for p in model.get_classifier().parameters()}
    except Exception:  # noqa: BLE001
        head_ids = set()

    groups = {"backbone_decay": [], "backbone_nodecay": [], "head_decay": [], "head_nodecay": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head_ids
        is_nodecay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower()
        key = ("head_" if is_head else "backbone_") + ("nodecay" if is_nodecay else "decay")
        groups[key].append(p)

    out = []
    for key, params in groups.items():
        if not params:
            continue
        out.append(
            {
                "params": params,
                "lr": lr_head if key.startswith("head") else lr_backbone,
                "weight_decay": 0.0 if key.endswith("nodecay") else weight_decay,
            }
        )
    return out
