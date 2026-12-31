"""果实几何测量与颜色判断（无需训练）。

- 分割：黑底单果，HSV 亮度/饱和度阈值 + 形态学闭运算 + 最大连通域 + 填洞
- 直径：凸包 + 旋转卡壳（暴力枚举凸包顶点），即任意方向最大直径（最大 Feret 径）
- 颜色：果实内部区域“橙色像素”占比 >= 阈值 → 橙，否则 非橙
- 果径换算：diameter_mm = diameter_px * mm_per_px + mm_offset
  默认采用现场分选软件“校准：果杯号和果径”界面中的标定公式：
  果径(毫米) = 像素 × 0.5049 + 3.74
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MEASURE = {
    "mm_per_px": 0.5049,           # 现场软件标定斜率: 果径(mm) = 像素 × 0.5049 + 3.74
    "mm_offset": 3.74,             # 现场软件标定截距
    "min_area_ratio": 0.02,        # 前景面积占比 < 2% 判为空杯
    "orange_hue_range": [4, 28],   # OpenCV HSV H: 0~179；橙/橙红约 4~28
    "orange_sat_min": 50,
    "orange_val_min": 40,
    "orange_ratio_threshold": 0.5,
    "edge_erode": 5,
    "orange_label": "橙",
    "non_orange_label": "非橙",
    "empty_label": "无",
}


def get_measure_cfg(cfg: dict | None) -> dict:
    m = dict(DEFAULT_MEASURE)
    if cfg and isinstance(cfg.get("measure"), dict):
        m.update(cfg["measure"])
    return m


@dataclass
class MeasureResult:
    is_empty: bool
    diameter_px: float
    diameter_mm: float
    color: str
    orange_ratio: float
    area_ratio: float
    p1: tuple[int, int] | None = None
    p2: tuple[int, int] | None = None
    contour: np.ndarray | None = field(default=None, repr=False)


def read_image_bgr(path: str | Path) -> np.ndarray | None:
    """支持中文路径的图片读取，返回 BGR uint8。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _segment(bgr: np.ndarray, min_area_ratio: float):
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _h, s, v = cv2.split(hsv)
    mask = ((v > 45) & (s > 35)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None, 0.0
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    area_ratio = area / float(h * w)
    if area_ratio < float(min_area_ratio):
        return None, None, area_ratio
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
    return c, filled, area_ratio


def _max_feret(contour: np.ndarray):
    hull = cv2.convexHull(contour)
    pts = hull.reshape(-1, 2).astype(np.float64)
    if len(pts) < 2:
        return 0.0, None, None
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    i, j = np.unravel_index(int(dist.argmax()), dist.shape)
    return float(dist[i, j]), (int(pts[i][0]), int(pts[i][1])), (int(pts[j][0]), int(pts[j][1]))


def measure_bgr(bgr: np.ndarray, cfg: dict | None = None) -> MeasureResult:
    m = get_measure_cfg(cfg)
    contour, filled, area_ratio = _segment(bgr, float(m["min_area_ratio"]))
    if contour is None:
        return MeasureResult(True, 0.0, 0.0, m["empty_label"], 0.0, area_ratio)

    diameter_px, p1, p2 = _max_feret(contour)

    # 颜色：果实内部（去掉边缘）橙色像素占比
    ksz = max(1, int(m.get("edge_erode", 5)))
    inner = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
    if int(inner.sum()) == 0:
        inner = filled
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    lo, hi = m["orange_hue_range"]
    sel = inner > 0
    orange = ((hh >= lo) & (hh <= hi) & (ss > m["orange_sat_min"]) & (vv > m["orange_val_min"]) & sel).sum()
    orange_ratio = float(orange) / float(max(int(sel.sum()), 1))
    color = m["orange_label"] if orange_ratio >= float(m["orange_ratio_threshold"]) else m["non_orange_label"]
    diameter_mm = diameter_px * float(m["mm_per_px"]) + float(m.get("mm_offset", 0.0))
    return MeasureResult(
        False,
        float(diameter_px),
        float(diameter_mm),
        color,
        orange_ratio,
        float(area_ratio),
        p1,
        p2,
        contour,
    )


def measure_path(path: str | Path, cfg: dict | None = None) -> MeasureResult:
    bgr = read_image_bgr(path)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return measure_bgr(bgr, cfg)


def draw_debug(bgr: np.ndarray, res: MeasureResult) -> np.ndarray:
    """画出轮廓与最大直径线，便于人工抽检。"""
    vis = bgr.copy()
    if res.is_empty or res.contour is None:
        cv2.putText(vis, "EMPTY", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return vis
    cv2.drawContours(vis, [res.contour], -1, (0, 255, 0), 1)
    if res.p1 and res.p2:
        cv2.line(vis, res.p1, res.p2, (255, 0, 0), 1)
    # cv2.putText 只支持 ASCII；中文标签(橙/非橙)在这里映射为英文显示，不影响 NDJSON/CSV
    color_ascii = {"橙": "Orange", "非橙": "Non-orange", "无": "None"}.get(res.color, "Other")
    text = f"{res.diameter_mm:.1f}mm  {color_ascii}"
    cv2.putText(vis, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
