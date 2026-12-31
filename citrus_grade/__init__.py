"""CitrusGrade - 柑橘外观瑕疵等级分类 (A / B / C / E)."""
import os

# 国内网络直连 huggingface 容易超时，默认走镜像下载预训练权重
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "1.0.0"
__project__ = "CitrusGrade"
