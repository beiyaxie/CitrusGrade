# CitrusGrade · 柑橘外观瑕疵等级分类

> 项目中文名：**柑橘分类**　英文代号：**CitrusGrade**　目录：`C:\Users\xiehe\Desktop\柑橘分类`

用 `1228复核包` 中已标注好的 A / B / C / E 四个等级样本，微调 ImageNet 预训练的 **ConvNeXt-Tiny**，
得到一个可以对单张或整批柑橘照片自动判定瑕疵等级的分类模型。

| 等级 | 含义 |
|---|---|
| **A** | 干净，基本无瑕疵 |
| **B** | 小瑕疵：几个小点、很淡的印 |
| **C** | 中等瑕疵：一小片斑，或散开的点和细线 |
| **E** | 大瑕疵：明显的疤、深色斑块、成片的斑、烂 |

---

## 1. 数据集情况（脚本自动扫描得出）

| 编号 | A | B | C | E | 合计 |
|---|---:|---:|---:|---:|---:|
| 1号 | 201 | 343 | 413 | 400 | 1357 |
| 2号 | 200 | 342 | 414 | 400 | 1356 |
| 3号 | 200 | 343 | 413 | 400 | 1356 |
| **合计** | **601** | **1028** | **1240** | **1200** | **4069** |

- 图片全部为 `180×224` RGB，单颗柑橘、黑色背景，来自设备 8 个拍摄面（文件名末尾 `b`~`i`）。
- `拿不准/`（818 张）、`复核标准/对照图.jpg`、`*.exe`、`*.txt` **全部不参与训练**（脚本只读取 `A/B/C/E` 四个子目录）。
- **关键点：按“果子”分组划分数据。** 文件名形如 `1228_L1_00109_b.png`，同一个 `编号_L线_样本号`
  （如 `1号_L1_00109`）是**同一颗果子的多个拍摄面**，共 2182 组。同一颗果子的不同面可能被标成不同等级
  （每张图只按当前这一面评级，这是正常的）。如果随机按图片划分，同一颗果子的其它面会同时出现在训练集和验证集，
  导致验证分数虚高。本项目使用 `StratifiedGroupKFold`，**同一颗果子的所有图片只出现在同一折**（脚本会校验并打印“组泄漏=0”）。
- 类别不均衡：A 级只有 601 张（14.8%），训练损失按 `sqrt(1/数量)` 加权，指标重点看 **Macro-F1** 与 **QWK**。

## 2. 技术方案

| 项目 | 选择 | 说明 |
|---|---|---|
| 框架 | **PyTorch 2.8.0+cu126 + timm 1.0.30** | 纯分类框架，不使用 YOLO；timm 提供预训练主干 |
| 模型 | **ConvNeXt-Tiny**（`convnext_tiny.fb_in22k_ft_in1k`） | 27.8M 参数，ImageNet-22K 预训练后 ImageNet-1K 微调；对细粒度纹理/瑕疵判别强，在 4k 小数据集上性价比高 |
| 输入 | 224×224（验证/推理：短边 256 → 中心裁剪 224） | 原图 180×224 放大到 224 |
| 数据增强 | RandomResizedCrop(0.7~1.0)、水平/垂直翻转、±15° 旋转、ColorJitter、RandomErasing(0.1) | 不改变瑕疵语义 |
| 损失 | CrossEntropy（label smoothing 0.1）+ sqrt 类别权重 | 缓解 A 级偏少 |
| 优化 | AdamW，主干 lr 3e-4 / 分类头 1e-3，wd 0.05，3 epoch warmup + cosine，AMP 混合精度，梯度裁剪 1.0 | 30 epoch/折 |
| 验证/集成 | 5 折分组交叉验证，每折 early-stop 保留验证 Macro-F1 最优权重；推理时 5 个模型概率平均 + **4 视角 TTA**（原图 + 水平翻转 + 垂直翻转 + 双向翻转） | 输出全量数据的 Out-Of-Fold 指标 |
| 指标 | Accuracy、Macro-F1、Weighted-F1、QWK、相邻/跨级误判率、LogLoss、混淆矩阵 | 等级有序，QWK 与“跨级误判率”对业务更重要 |

> 为什么选 ConvNeXt-Tiny：数据量只有 4069 张、缺陷差异细微（B/C 之间主要是小点/淡印 vs 小片斑），
> 太小的模型（如 ResNet18）对细纹理不够敏感，太大的模型（ConvNeXt-L/ ViT-L）容易过拟合且训练慢；
> ConvNeXt-Tiny 在 RTX 4060 Laptop 上 30 epoch 约 7 分钟/折，精度与速度平衡最好。
> 如需换模型，只改 `configs/convnext_tiny.yaml` 里的 `model.name`（timm 支持的任意分类模型，例如
> `convnext_small.fb_in22k_ft_in1k`、`efficientnet_b2.ra2_in1k`、`swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`）。

## 3. 虚拟环境中安装了什么

目标环境：`D:\AAADevelop\environment\miniconda3\envs\yolov5`（Python 3.9.25）。

- 环境中**原本已有**、本项目直接复用的：`torch 2.8.0+cu126`、`torchvision 0.23.0+cu126`、`numpy 2.0.2`、
  `pandas 2.3.3`、`pillow 10.4.0`、`scikit-learn 1.6.1`、`matplotlib 3.9.4`、`seaborn 0.13.2`、`PyYAML 6.0.3`、
  `huggingface-hub 0.36.0`、`safetensors 0.7.0` 等。
- 本项目**新安装**：`timm 1.0.30`（仅此一个包）。
- 另外：timm 的 ConvNeXt-Tiny 预训练权重（约 111 MB）已下载并缓存到 `C:\Users\xiehe\.cache\huggingface\hub\`，
  代码默认使用 `HF_ENDPOINT=https://hf-mirror.com` 镜像下载，之后离线也能训练/推理。

## 4. 目录结构

```
柑橘分类/
├── README.md                     # 本说明
├── requirements.txt              # 依赖清单（timm 等）
├── configs/
│   └── convnext_tiny.yaml        # 主配置（数据路径、模型、超参、输出目录）
├── citrus_grade/                 # 核心代码包（CitrusGrade）
│   ├── config.py                 #   配置加载
│   ├── data.py                   #   数据扫描、按果子分组 K 折、Dataset、数据增强
│   ├── models.py                 #   timm 模型构建与参数分组
│   ├── engine.py                 #   训练/验证循环、TTA 预测、OOF 汇总
│   ├── metrics.py                #   指标计算与文本报告
│   ├── plots.py                  #   训练曲线、混淆矩阵
│   └── inference.py              #   5 折集成 + TTA 推理器
├── scripts/
│   ├── prepare_data.py           # 扫描数据 → data/index.csv、data/splits.json 并打印统计
│   ├── train.py                  # 训练 5 折模型并汇总 OOF 报告
│   ├── evaluate.py               # 查看 OOF 指标 / 在外部标注数据上评估
│   └── predict.py                # 单张或整个文件夹预测，导出 CSV
├── 启动训练.bat                  # 双击即可训练（可加 --overwrite 等参数）
├── 启动预测.bat                  # 双击后拖入图片或文件夹回车即可预测
├── 启动评估.bat                  # 双击查看 OOF 指标；拖入外部标注数据文件夹可评估
├── data/                         # 自动生成：index.csv（索引）、splits.json（分折）
├── outputs/                      # 预测结果 CSV 输出目录
└── runs/convnext_tiny/           # 训练输出
    ├── fold_0..4/best.pt         #   每折最优模型权重（推理时 5 个一起集成）
    ├── fold_0..4/history.csv     #   每折逐 epoch 训练记录
    ├── fold_0..4/val_predictions.csv
    ├── fold_summary.csv          #   各折指标汇总
    ├── oof_metrics.json / oof_report.txt / oof_predictions.csv   # 全量数据 OOF 指标与逐图预测
    ├── confusion_matrix_oof.png / confusion_matrix_oof_counts.png
    ├── training_curves.png
    └── config.yaml               #   本次训练实际使用的完整配置
```

## 5. 怎么运行

所有命令都在 `C:\Users\xiehe\Desktop\柑橘分类` 目录下执行，Python 使用：
`D:\AAADevelop\environment\miniconda3\envs\yolov5\python.exe`（脚本和 bat 已写死该路径，无需手动激活 conda）。

### 5.1 最简单：双击 bat

| 操作 | 做法 |
|---|---|
| **重新训练** | 双击 `启动训练.bat`。已完成的折会自动跳过；强制全部重训：命令行运行 `启动训练.bat --overwrite` |
| **预测单张/整个文件夹** | 双击 `启动预测.bat`，把图片或文件夹拖进窗口按回车（或直接把图片/文件夹拖到 `启动预测.bat` 图标上） |
| **查看指标** | 双击 `启动评估.bat`（显示 OOF 指标）；把带 `A/B/C/E` 子目录的外部数据文件夹拖到 `启动评估.bat` 上可做外部评估 |

预测结果保存在 `outputs\predictions_<名称>.csv`（UTF-8-SIG，Excel 可直接打开），列说明：
`file, file_name, pred（A/B/C/E）, pred_desc（中文等级说明）, confidence（置信度）, prob_A, prob_B, prob_C, prob_E`。

### 5.2 命令行（等价写法）

```powershell
cd C:\Users\xiehe\Desktop\柑橘分类
$PY = "D:\AAADevelop\environment\miniconda3\envs\yolov5\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_ENDPOINT = "https://hf-mirror.com"

# ① 扫描数据、生成索引与 5 折分组（训练时会自动执行；数据有变化时加 --rebuild）
& $PY -X utf8 scripts\prepare_data.py --config configs\convnext_tiny.yaml

# ② 训练全部 5 折（首次约 35~45 分钟；单折约 7 分钟）
& $PY -X utf8 scripts\train.py --config configs\convnext_tiny.yaml --folds all
#    只训练/重训某一折：
& $PY -X utf8 scripts\train.py --config configs\convnext_tiny.yaml --folds 0 --overwrite
#    快速冒烟（2 个 epoch，输出到别的目录，不影响正式结果）：
& $PY -X utf8 scripts\train.py --config configs\convnext_tiny.yaml --folds 0 --epochs 2 --out runs\debug

# ③ 查看 OOF 指标 / 在外部标注数据上评估
& $PY -X utf8 scripts\evaluate.py --run runs\convnext_tiny
& $PY -X utf8 scripts\evaluate.py --run runs\convnext_tiny --data-root "D:\新的复核包"

# ④ 预测单张或文件夹
& $PY -X utf8 scripts\predict.py --run runs\convnext_tiny --source "D:\待检图片\a.png"
& $PY -X utf8 scripts\predict.py --run runs\convnext_tiny --source "D:\待检图片" --out outputs\result.csv
```

### 5.3 常用参数

| 脚本 | 参数 | 说明 |
|---|---|---|
| `train.py` | `--folds all` / `--folds 0,1` | 训练全部折或指定折 |
| | `--overwrite` | 覆盖已完成的折（默认跳过，天然支持断点续训） |
| | `--rebuild-data` | 数据目录内容变化后重建 `index.csv` / `splits.json` |
| | `--epochs N` / `--batch-size N` / `--img-size N` / `--model NAME` / `--out DIR` | 临时覆盖配置 |
| | `--no-tta` | 关闭验证 TTA（更快） |
| `predict.py` | `--no-tta` | 关闭 TTA（速度约快 4 倍，精度略降） |
| | `--batch-size` / `--workers` / `--device cpu` | 批大小 / 进程数 / 设备 |
| `evaluate.py` | `--data-root DIR` | 外部标注数据根目录（直接含 A/B/C/E，或 `<编号>/A...` 均可） |
| | `--out DIR` | 评估结果输出目录 |

## 6. 训练结果

训练环境：NVIDIA GeForce RTX 4060 Laptop（8 GB），5 折 × 30 epoch 共耗时约 **49 分钟**（约 7~9 分钟/折，含 TTA 验证）。
以下为 **全量 4069 张图片的 Out-Of-Fold（OOF）指标**（每张图都由“没见过这颗果子”的模型预测，5 个模型概率平均 + 4 视角 TTA）：

| 指标 | 数值 |
|---|---:|
| Accuracy（总体准确率） | **88.79%** |
| Macro-F1（四类平均 F1） | **0.8866** |
| Weighted-F1 | 0.8883 |
| QWK（二次加权 Kappa） | **0.9330** |
| 相邻等级误判率 | 10.44% |
| 跨级误判率（≥2 级） | **0.76%** |
| LogLoss | 0.3290 |

各等级表现：

| 等级 | Precision | Recall | F1 | 样本数 |
|---|---:|---:|---:|---:|
| A | 0.8562 | 0.9018 | 0.8784 | 601 |
| B | 0.8887 | 0.8619 | 0.8751 | 1028 |
| C | 0.8537 | 0.9032 | 0.8777 | 1240 |
| E | 0.9450 | 0.8875 | **0.9153** | 1200 |

各折（TTA 验证集）：

| fold | best epoch | Accuracy | Macro-F1 | QWK |
|---:|---:|---:|---:|---:|
| 0 | 22 | 0.9077 | 0.9047 | 0.9410 |
| 1 | 25 | 0.8688 | 0.8660 | 0.9175 |
| 2 | 22 | 0.9006 | 0.8999 | 0.9378 |
| 3 | 29 | 0.8843 | 0.8834 | 0.9380 |
| 4 | 23 | 0.8790 | 0.8788 | 0.9284 |
| **均值±标准差** | — | **0.8881±0.0159** | **0.8865±0.0158** | **0.9325±0.0096** |

OOF 归一化混淆矩阵（行=真实，列=预测）：

| 真实 \ 预测 | A | B | C | E |
|---|---:|---:|---:|---:|
| **A** | **0.902** | 0.085 | 0.010 | 0.003 |
| **B** | 0.075 | **0.862** | 0.061 | 0.002 |
| **C** | 0.007 | 0.043 | **0.903** | 0.047 |
| **E** | 0.004 | 0.006 | 0.102 | **0.887** |

结论与注意点：

- 错误绝大多数是**相邻等级边界样本**（A↔B、B↔C、C↔E），跨 2 级以上的严重误判只占 0.76%；E 级 F1 最高（0.915），A 级召回率 90.2%。
- 主要混淆是 **C 被判成 E**（占 E 真实样本的 10.2%）和 **B 被判成 A**（7.5%）、**A 被判成 B**（8.5%），符合“斑点面积/深浅处于边界”的直观情况。
- 训练集准确率最终约 96.5%，验证集约 88.8%，有轻度过拟合但差距可接受；如需进一步提升可尝试更大输入分辨率（`--img-size 288`）、`convnext_small` 或收集更多 B/C 边界样本。
- 复现方式：`启动训练.bat --overwrite`（约 49 分钟）即可重新得到以上结果（随机种子固定）。
- 图表：`runs/convnext_tiny/training_curves.png`、`confusion_matrix_oof.png`、`confusion_matrix_oof_counts.png`；逐图预测概率见 `runs/convnext_tiny/oof_predictions.csv`。

## 7. 指标怎么看 / 常见问题

- **Accuracy**：整体判对比例；**Macro-F1**：四个等级 F1 的算术平均，不受样本量偏斜影响，是模型选择依据。
- **QWK（二次加权 Kappa）**：把等级当有序类别（A<B<C<E），越远误判惩罚越大，越接近 1 越好。
- **相邻等级误判率**：判成相邻一级（A↔B、B↔C、C↔E）的比例，属于业务上较难避免的边界样本；**跨级误判率(≥2 级)** 越低越好。
- **DataLoader 报错（Windows）**：把 `configs/convnext_tiny.yaml` 里 `train.workers` 改成 `0`。
- **显存不足**：把 `train.batch_size` 改小（如 16），其余不变。
- **断点续训**：直接重新运行训练命令，已完成的折会跳过；某折训练中断时该折的 `fold_metrics.json` 不存在，会整折重训。
- **换模型**：改 `configs/convnext_tiny.yaml` 的 `model.name` 和 `out.dir`（避免覆盖现有结果），重新运行训练。
- **数据更新后**：用 `--rebuild-data` 重新生成索引和分折（注意：重建后分折可能变化，需要 `--overwrite` 重训全部折才能得到可比的 OOF）。
- **关于“拿不准”数据**：默认不参与训练。如以后想用于半监督/伪标签，可把 `data.grades` 加上 `拿不准` 并改损失逻辑，当前版本不包含。

## 8. 打包转发给别人使用

**只需打包预测功能时**，拷贝/压缩整个 `柑橘分类` 文件夹即可，其中：

- **必须**：`scripts/`、`citrus_grade/`、`configs/`、`runs/convnext_tiny/fold_0..4/best.pt`（约 532 MB）、三个 `启动*.bat`、`requirements.txt`、`README.md`。
- **可选**：`runs/convnext_tiny/` 里的报告（`oof_*`、`fold_summary.csv`、`*.png`）、`data/`（只用于重训/溯源，预测不需要）、`outputs/`（空目录）。
- **不需要**：原始数据集 `1228复核包`、`C:\Users\xiehe\.cache\huggingface` 预训练权重缓存。

对方电脑需要满足：

1. Windows 系统，Python 3.9+（推荐 3.10/3.11），并安装依赖：
   ```powershell
   pip install torch torchvision timm pillow numpy pandas scikit-learn matplotlib seaborn pyyaml
   ```
   （无 NVIDIA 显卡时安装 CPU 版 torch 即可：`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`，其余相同；有 NVIDIA 显卡且装好对应 CUDA 版 torch 会自动用 GPU，模型在 CPU 上也能跑，只是慢。）
2. 对方电脑的 Python 不在本机原路径时，bat 会自动查找系统 PATH 里的 `python`；如果用的是 conda/虚拟环境，可以先 `set CITRUS_PYTHON=你的python.exe完整路径` 再运行 bat，或直接把 bat 里的默认路径改成对方的 python.exe。
3. 预测不需要联网、不需要原始数据集；把待预测图片或文件夹拖到 `启动预测.bat` 即可，结果写入 `outputs\predictions_<名称>.csv`。
4. 若对方也要重新训练：需把 `configs/convnext_tiny.yaml` 的 `data.root` 改成对方数据路径，并确保能下载一次 ConvNeXt 预训练权重（联网或拷贝 `C:\Users\xiehe\.cache\huggingface` 缓存）。

## 9. 协议输出：瑕疵等级 + 颜色 + 果径（对接《第三方外检对接接口协议 v1.1》）

按 2026-12-30 新增的接口文档《121_广西南宁四通道_第三方外检对接接口协议_v1.1》实现了端到端输出与本地模拟联调。
**不涉及重新训练**：等级用现有 5 折 ConvNeXt-Tiny 集成模型；颜色、果径用传统图像算法（分割 + 几何 + 颜色占比），空杯由前景面积判断。

### 9.1 字段与实现方式

| 协议字段 | 我们的输出 | 实现 |
|---|---|---|
| `ch` | 1~4 | 模拟阶段固定（`--ch` 或配置 `protocol.channel`） |
| `cup` | 1~638 | 模拟阶段按顺序递增并回绕；真实产线需改为 Modbus TCP 读 PLC 40003 后按 `cup=((C0-1-offset)%638+638)%638+1` 换算 |
| `diameter` | mm，1 位小数；空杯为 `0` | 果实分割 → 凸包 → 最大 Feret 径（任意方向最大直径，像素）→ `像素 × measure.mm_per_px + measure.mm_offset`；空杯填 0 |
| `color` | `"橙"` / `"非橙"` / 空杯 `"无"` | 果实内部橙色像素（HSV：H 4~28、S>50、V>40）占比 ≥ 0.5 → 橙，否则非橙 |
| `defect` | `"A"`/`"B"`/`"C"`/`"E"`；空杯 `"无"` | 现有 5 折集成模型 + TTA；按老板要求额外保留 `E`（需总控端接受 `"E"` 枚举） |

- **果径换算公式已对齐现场软件**：采用现场分选软件“校准：果杯号和果径”界面的标定公式
  `果径(毫米) = 像素 × 0.5049 + 3.74`（界面示例：100 像素 = 54.2 mm，130 像素 = 69.4 mm，160 像素 = 84.5 mm）。
  配置项：`measure.mm_per_px: 0.5049`、`measure.mm_offset: 3.74`，也可命令行 `--mm-per-px` / `--mm-offset` 覆盖。
  按本数据集最大 Feret 径中位数 131.7 px 计算约为 70.2 mm，与常见柑橘横径一致。前提是我方“最大 Feret 像素”与原软件“像素”口径一致，建议后续用卡尺实测或原软件记录核对；如需重新标定，只需改这两个参数，不用重训模型。
- **颜色阈值说明**：本数据集 4069 张图橙色占比全部 ≥ 0.70，均为橙果，因此当前阈值能保证本数据集全部判“橙”；遇到青果/黄果/其他颜色物体按规则判“非橙”。如有新样本可再校准 `measure.orange_hue_range` / `orange_ratio_threshold`。
- **空杯**：前景面积占画面 < `measure.min_area_ratio`（默认 2%）判为空杯，输出 `diameter:0, color:"无", defect:"无"`，模型不参与。
- 可视化抽检：`--debug-dir DIR` 会为每张图输出轮廓（绿）和最大直径线（蓝）叠加图。

### 9.2 最简单：双击 bat

| 操作 | 做法 |
|---|---|
| **一键协议测试（推荐）** | 双击 `启动协议测试.bat`，拖入一张图片或整个文件夹回车：自动完成“等级+颜色+直径”检测 → 生成 `outputs\protocol_demo.ndjson/.csv` → 启动本地模拟总控 + 模拟发送端（含心跳）→ 打印每行校验结果。分割/测径叠加图在 `outputs\protocol_debug\` |
| **只导出协议文件** | 双击 `启动协议导出.bat`，拖入图片/文件夹回车，生成 `outputs\protocol_<名称>.ndjson/.csv` 和调试图，不发包 |
| **只看等级 CSV（旧功能）** | 双击 `启动预测.bat`（仅 A/B/C/E + 置信度，不含颜色/直径/协议字段） |

> 注意：`启动预测.bat` 只做等级分类；要测“等级 + 颜色 + 直径 + 协议格式”，请用 `启动协议测试.bat` 或 `启动协议导出.bat`。

### 9.3 命令行（等价写法）

```powershell
cd C:\Users\xiehe\Desktop\柑橘分类
$PY = "D:\AAADevelop\environment\miniconda3\envs\yolov5\python.exe"
$env:PYTHONUTF8 = "1"

# ① 图片/文件夹 → 协议格式 NDJSON + 明细 CSV
& $PY -X utf8 scripts\export_protocol.py --run runs\convnext_tiny --source "D:\待检图片" --ch 1 --cup-start 1
#    输出: outputs\protocol_<名称>.ndjson（UTF-8，每行一个果杯）与同名 .csv（含直径像素值、橙色占比、置信度等）
#    可选: --debug-dir outputs\debug 保存分割/测径叠加图；--mm-per-px 0.5049 --mm-offset 3.74 覆盖换算公式

# ② 本地模拟联调（两个终端）
# 终端 1：模拟分选总控，监听 14941（或 49401）
& $PY -X utf8 scripts\mock_sender.py server --port 14941 --once --log outputs\mock_master.log
# 终端 2：模拟外部品质电脑，逐行发送并附带心跳
& $PY -X utf8 scripts\mock_sender.py send --file outputs\protocol_待检图片.ndjson --port 14941 --interval 0.05 --send-heartbeat --idle-seconds 4
```

示例 NDJSON（实测生成）：

```json
{"ch":1,"cup":1,"diameter":77.0,"color":"橙","defect":"A"}
{"ch":1,"cup":8,"diameter":77.1,"color":"橙","defect":"E"}
{"ch":1,"cup":9,"diameter":77.0,"color":"非橙","defect":"A"}
{"ch":1,"cup":10,"diameter":0,"color":"无","defect":"无"}
```

模拟总控会按协议校验字段：合法行打印 `OK`，非法（JSON 错、缺字段、ch/cup/diameter 越界、枚举非法）打印 `INVALID` 并计数，心跳识别为 `heartbeat OK`。

### 9.4 口径与已知差异（需与总控确认）

- 协议 v1.1 原文 `color` 枚举为 `红/黄/绿`、`defect` 仅 `A/B/C`；按老板最新口径，我们输出 `橙/非橙/无` 和 `A/B/C/E/无`，需总控端同步接受这些取值（模拟端已同时兼容两种枚举）。
- `ch`、`cup` 目前是模拟值，不是真实 PLC 同步结果；真实现场需补 Modbus TCP 读 40003 与 `offset` 换算（协议第 2.1 节公式），其余输出逻辑可直接复用。
- 直径换算已采用现场软件公式 `像素 × 0.5049 + 3.74`；精度还取决于像素测量口径是否与原软件一致以及原图分辨率，建议用卡尺或原软件历史记录抽检核对。
- 现场校准界面另显示杯号偏移参考：`1 号画面到 0 位的杯数（上游为负） = -21`（0 位 163 号杯时 1 号画面为 183 号杯），真实接入 PLC 时可作为 `offset` 配置起点。
