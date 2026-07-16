"""
================================================================================
版面分析服务适配器模块
================================================================================

【这个文件是干什么的？】
  把版面分析模型封装成服务端适配器，负责接收图片字节、调用布局识别器，并转换成服务协议需要的线框格式。

【在项目中的角色】
  - 位于 DeepDoc 服务端适配层，承担 DLA 模型结果到 HTTP 协议结构的最后一层转换。
  - 同时维护模型标签到服务端类别索引的映射关系。

【几个初学者需要知道的概念】
  - 适配器要做的不只是调用模型，还要处理坐标裁剪、类型映射和序列化友好性。
  - 这里的类别编号必须与 Go 侧协议保持一致。

【谁调用它？】
  - `DLAEndpoint` 会创建并调用 `DLAAdapter`。
  - 统一服务启动器会在工作进程初始化阶段通过端点间接加载它。
================================================================================
"""

import io
import logging
from typing import List

from PIL import Image

from deepdoc.vision import LayoutRecognizer

logger = logging.getLogger(__name__)

# 开源模型标签到 Go 侧 `dlaClassLabels` 索引的映射
# Go 侧定义位于 `internal/parser/deepdoc.go`：
#   var dlaClassLabels = []string{
#       "title", "text", "reference", "figure", "figure caption",
#       "table", "table caption", "table caption", "equation", "figure caption",
#   }
# 其中 4/6/7/9 存在重复标签，而开源模型只会产出唯一标签。
DLA_CLASS_MAP = {
    "title": 0,
    "text": 1,
    "reference": 2,
    "figure": 3,
    "figure caption": 4,
    "table": 5,
    "table caption": 6,
    "equation": 8,
}


class DLAAdapter:
    """版面分析服务适配器，把布局识别结果转换成服务协议格式。"""


    def __init__(self, model_dir: str, thr: float = 0.2):
        """记录模型目录、阈值，并延迟创建底层版面识别器。"""
        self.model_dir = model_dir
        self.thr = thr
        self._layouter: LayoutRecognizer | None = None

    def load(self):
        """加载版面识别器，供工作进程复用。"""

        self._layouter = LayoutRecognizer("layout")

    def __call__(self, image_data: bytes) -> List[List[float]]:
        """执行版面分析，并把结果转换成线协议需要的框格式。"""

        if self._layouter is None:
            raise RuntimeError("DLAAdapter.load() must be called before inference")

        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        width, height = img.size

        # `forward()` 返回的是纯版面识别结果，不包含 OCR 融合逻辑
        raw_bboxes = self._layouter.forward([img], thr=self.thr, batch_size=1)[0]

        result = []
        for b in raw_bboxes:
            label = b["type"].lower()
            class_id = DLA_CLASS_MAP.get(label)
            if class_id is None:
                logger.warning("DLA: unknown label '%s', skipping", label)
                continue

            x0, y0, x1, y1 = b["bbox"]
            score = float(b["score"])

            # 把坐标裁剪到图像边界范围内
            x0 = max(0.0, min(float(x0), width))
            y0 = max(0.0, min(float(y0), height))
            x1 = max(0.0, min(float(x1), width))
            y1 = max(0.0, min(float(y1), height))

            result.append([x0, y0, x1, y1, score, float(class_id)])

        return result
