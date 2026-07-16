#!/usr/bin/env python3
"""
================================================================================
DeepDoc Docker 桩模块生成脚本
================================================================================

【这个文件是干什么的？】
  为精简版 DeepDoc Docker 镜像生成轻量桩模块，避免导入完整 RAGFlow 依赖树时拉起不需要的重量级组件。

【在项目中的角色】
  - 位于 DeepDoc 部署辅助层，专门服务于 Docker 镜像构建阶段。
  - 通过写入最小实现的 `deepdoc`、`common`、`rag` 桩模块，缩短镜像依赖链。

【几个初学者需要知道的概念】
  - 桩模块的目标不是完整替代真实实现，而是满足特定服务场景下的最小导入需求。
  - 这种脚本通常只在构建阶段执行，不参与正常在线请求。

【谁调用它？】
  - Docker 构建流程会执行本脚本生成桩文件。
  - 精简版 DeepDoc 服务镜像启动前会依赖这里生成的最小模块集合。
================================================================================
"""



import os

TARGET = os.environ.get("STUB_TARGET", "/app")


def write(path: str, content: str) -> None:
    """把给定内容写入桩模块文件，并自动创建父目录。"""
    full = os.path.join(TARGET, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content.lstrip("\n"))


# deepdoc 相关桩模块
# 真实的 `deepdoc/__init__.py` 会调用 `beartype_this_package()`，从而依赖 `beartype`。
# 这里用桩文件避开这条额外依赖链。

write(
    "deepdoc/__init__.py",
    """
# Minimal deepdoc __init__ for Docker — avoids beartype dependency.
""",
)

# 真实的 `deepdoc/vision/__init__.py` 会导入 `pdfplumber`，同时还会涉及
# `AscendLayoutRecognizer`（依赖 `ais_bench`）。而 Docker 服务端只需要
# 下方这四个基于 ONNX 的类。

write(
    "deepdoc/vision/__init__.py",
    """
# Minimal deepdoc.vision __init__ for Docker — avoids pdfplumber and Ascend imports.
from .ocr import OCR
from .recognizer import Recognizer
from .layout_recognizer import LayoutRecognizer4YOLOv10 as LayoutRecognizer
from .table_structure_recognizer import TableStructureRecognizer

__all__ = ["OCR", "Recognizer", "LayoutRecognizer", "TableStructureRecognizer"]
""",
)

# common 相关桩模块
# 真实的 `common.settings` 会导入 `rag.utils.es_conn` 等数据库或存储相关依赖。
# 这里的服务端只需要 `PARALLEL_DEVICES` 这一项 OCR 配置。

write(
    "common/__init__.py",
    """
# Stub common.__init__ for Docker deepdoc service.
import os


class _Settings:
    PARALLEL_DEVICES = int(os.environ.get("PARALLEL_DEVICES", "0"))


settings = _Settings()
""",
)

# 真实的 `common.file_utils` 会基于 `__file__` 推导项目根目录。
# 在 Docker 镜像里，项目根目录恒定为 `/app`。

write(
    "common/file_utils.py",
    """
# Stub common.file_utils for Docker deepdoc service.
import os

_PROJECT_BASE = None


def get_project_base_directory(*args):
    global _PROJECT_BASE
    if _PROJECT_BASE is None:
        _PROJECT_BASE = os.environ.get("RAGFLOW_PROJECT_BASE", "/app")
    if args:
        return os.path.join(_PROJECT_BASE, *args)
    return _PROJECT_BASE
""",
)

# 真实的 `common.misc_utils` 会连带导入十几个模块，而服务端这里只会调用
# `load_model()` 里 `cuda_is_available()` 分支中的 `pip_install_torch()`。
# 在纯 CPU 镜像中通常不会安装 `torch`，因此这里静默吞掉导入失败。
# 一旦返回 `False`，`onnxruntime` 就会自动回退到 `CPUExecutionProvider`。

write(
    "common/misc_utils.py",
    """
# Stub common.misc_utils for Docker deepdoc service.


def pip_install_torch(*args, **kwargs):
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
""",
)

# rag 相关桩模块

write(
    "rag/__init__.py",
    """
# Stub rag package for Docker deepdoc service.
""",
)

# `table_structure_recognizer.py` 会在模块级导入 `rag_tokenizer`。
# 它的 `tokenize()` 和 `tag()` 只会在 `blockType()` /
# `construct_table()` 中使用，而 TSR 适配器的 `__call__()` 路径并不会触发这些逻辑。
# 因此这里的桩对象只是为了满足模块级导入。
# 在服务端运行时，这些桩方法不会真正被调用。

write(
    "rag/nlp/__init__.py",
    """
# Stub rag.nlp module for Docker deepdoc service.
# Provides minimal rag_tokenizer to satisfy table_structure_recognizer import.


class _StubTokenizer:
    def tokenize(self, text):
        return text

    def tag(self, word):
        return ""


rag_tokenizer = _StubTokenizer()
""",
)

# `operators.py` 会在模块级导入 `ensure_pil_image`，并在下面两个位置调用它：
# `NormalizeImage.__call__` 与 `ToCHWImage.__call__`（即 OCR 文本检测路径）。
# 真实的 `rag.utils.lazy_image` 会再从 `rag.nlp` 导入 `concat_img`，从而牵出
# 整条 NLP 依赖链。

write(
    "rag/utils/lazy_image.py",
    """
# Stub rag.utils.lazy_image for Docker.
from PIL import Image


def ensure_pil_image(img):
    if isinstance(img, Image.Image):
        return img
    return None
""",
)


if __name__ == "__main__":
    print(f"Docker stubs written to {TARGET}")
