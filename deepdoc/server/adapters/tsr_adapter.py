"""
================================================================================
表格结构服务适配器模块
================================================================================

【这个文件是干什么的？】
  把表格结构识别能力封装成服务端适配器，负责接收裁剪后的表格图片并输出统一的结构框格式。

【在项目中的角色】
  - 位于 DeepDoc 服务端适配层，承担 TSR 模型结果到服务协议结构的映射。
  - 同时维护表格结构标签到服务端类别索引的对应关系。

【几个初学者需要知道的概念】
  - TSR 输出的是表格元素框而不是文本内容，所以适配层重点在类型映射和坐标规范化。
  - 这里的类别编号也必须与 Go 侧协议保持一致。

【谁调用它？】
  - `TSREndpoint` 会创建并调用 `TSRAdapter`。
  - 统一服务启动器会通过端点间接把它挂到 `/predict/tsr`。
================================================================================
"""

import io
import logging
from typing import List

from PIL import Image

from deepdoc.vision.table_structure_recognizer import TableStructureRecognizer

logger = logging.getLogger(__name__)

# 开源模型标签到 Go 侧 `tsrLabels` 索引的映射，两边标签文本一致
# Go 侧定义位于 `internal/parser/deepdoc.go`：
#   var tsrLabels = []string{
#       "table", "table column", "table row",
#       "table column header", "table projected row header",
#       "table spanning cell",
#   }
TSR_CLASS_MAP = {
    "table": 0,
    "table column": 1,
    "table row": 2,
    "table column header": 3,
    "table projected row header": 4,
    "table spanning cell": 5,
}


class TSRAdapter:
    """表格结构服务适配器，把结构识别结果转换成服务协议格式。"""


    def __init__(self, model_dir: str, thr: float = 0.2):
        """记录模型目录、阈值，并延迟创建底层 TSR 运行时。"""
        self.model_dir = model_dir
        self.thr = thr
        self._tsr: TableStructureRecognizer | None = None

    def load(self):
        """加载表格结构识别器，供工作进程复用。"""

        self._tsr = TableStructureRecognizer()

    def __call__(self, image_data: bytes) -> List[List[float]]:
        """执行表格结构识别，并把结果转换成线协议需要的框格式。"""

        if self._tsr is None:
            raise RuntimeError("TSRAdapter.load() must be called before inference")

        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        width, height = img.size

        tables = self._tsr([img], thr=self.thr)

        result = []
        for tbl_elements in tables:
            for elem in tbl_elements:
                label = elem["label"]
                class_id = TSR_CLASS_MAP.get(label)
                if class_id is None:
                    logger.warning("TSR: unknown label '%s', skipping", label)
                    continue

                x0 = max(0.0, min(float(elem["x0"]), width))
                y0 = max(0.0, min(float(elem["top"]), height))
                x1 = max(0.0, min(float(elem["x1"]), width))
                y1 = max(0.0, min(float(elem["bottom"]), height))
                score = float(elem["score"])

                result.append([x0, y0, x1, y1, score, float(class_id)])

        return result
