"""
================================================================================
OCR 服务适配器模块
================================================================================

【这个文件是干什么的？】
  把 OCR 能力封装成服务端适配器，负责区分检测与识别两种模式，并将结果整理成 Go 侧约定的嵌套结构。

【在项目中的角色】
  - 位于 DeepDoc 服务端适配层，承担 OCR 运行时与 HTTP 协议之间的数据转换职责。
  - 同时封装图像解码、默认置信度补齐和底层资源释放逻辑。

【几个初学者需要知道的概念】
  - OCR 检测和识别的返回结构层级不同，所以适配层需要显式区分两种模式。
  - 这里返回的嵌套列表形状是服务协议的一部分，不应轻易调整。

【谁调用它？】
  - `OCREndpoint` 会调用 `OCRAdapter.detect()` 或 `OCRAdapter.recognize()`。
  - 服务关闭或工作进程回收时，也会通过这里释放底层模型资源。
================================================================================
"""



import logging
from typing import Any, Dict

import cv2
import numpy as np

from deepdoc.vision.ocr import OCR

logger = logging.getLogger(__name__)

# 置信度补充值：开源 `recognize_batch()` 不会返回显式置信度。
_CONFIDENCE_FILL = 1.0


class OCRAdapter:
    """OCR 服务适配器，把检测与识别结果整理成服务协议结构。"""


    def __init__(self, model_dir: str):
        """记录模型目录，并延迟创建底层 OCR 运行时。"""
        self.model_dir = model_dir
        self._ocr: OCR | None = None

    def load(self):
        """加载 OCR 运行时，供工作进程复用。"""

        self._ocr = OCR()

    def close(self):
        """关闭底层 OCR 检测器和识别器，释放服务资源。"""

        if self._ocr is not None:
            try:
                # 访问内部检测器和识别器对象
                if hasattr(self._ocr, "detector") and self._ocr.detector is not None:
                    self._ocr.detector.close()
            except Exception:
                pass
            try:
                if hasattr(self._ocr, "text_recognizer") and self._ocr.text_recognizer is not None:
                    self._ocr.text_recognizer.close()
            except Exception:
                pass
            self._ocr = None

    def detect(self, image_data: bytes) -> Dict[str, Any]:
        """执行文本检测，并返回符合服务协议的五层嵌套结构。"""

        if self._ocr is None:
            raise RuntimeError("OCRAdapter.load() must be called before inference")

        img = self._decode_bgr(image_data)

        # `OCR.detect()` 的返回格式是 `[(quad_ndarray, ("", 0)), ...]`
        det_result = self._ocr.detect(img)

        quads = []
        for quad_ndarray, _ in det_result:
            quad = quad_ndarray.tolist()  # 四点框坐标格式为 `[[x0, y0], [x1, y1], [x2, y2], [x3, y3]]`
            # 转成 Python `float`，方便后续 JSON 序列化
            quad = [[float(p[0]), float(p[1])] for p in quad]
            quads.append(quad)

        # 这里构造成与 Go `[][][][][]float64` 对齐的五层嵌套结构：
        # 批次 -> 页面 -> 四点框 -> 点 -> 坐标
        output = [[quads]]
        return {"output": output}

    def recognize(self, image_data: bytes) -> Dict[str, Any]:
        """执行文本识别，并返回符合服务协议的四层嵌套结构。"""

        if self._ocr is None:
            raise RuntimeError("OCRAdapter.load() must be called before inference")

        img = self._decode_bgr(image_data)

        # `OCR.recognize_batch()` 返回 `List[str]`，单个裁剪图也要按长度为 1 的列表传入
        texts = self._ocr.recognize_batch([img])

        items = [[text, _CONFIDENCE_FILL] for text in texts]

        # 这里构造成与 Go `[][][][]any` 对齐的四层嵌套结构：
        # 批次 -> 页面 -> 条目列表 -> `[文本, 置信度]` 二元组
        output = [[items]]
        return {"output": output}

    @staticmethod
    def _decode_bgr(data: bytes) -> np.ndarray:
        """把 JPEG 字节解码为 OCR 运行时需要的 BGR 数组。"""

        arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image")
        return img
