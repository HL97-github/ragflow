"""
================================================================================
OCR HTTP 端点模块
================================================================================

【这个文件是干什么的？】
  定义 OCR HTTP 端点，负责读取表单里的操作模式与图片数据，并调度 OCR 适配器执行检测或识别。

【在项目中的角色】
  - 位于 DeepDoc 服务端点层，承担 `/predict/ocr` 的请求解析、模式分流和响应透传。
  - 负责把 `det` 与 `rec` 两类请求统一转交给 OCR 适配器。

【几个初学者需要知道的概念】
  - OCR 接口既要识别文件上传，也要读取 `operator` 这种模式参数。
  - 返回结构直接透传适配器结果，因此协议形状主要由适配器定义。

【谁调用它？】
  - `deepdoc_server.py` 会实例化并挂载 `OCREndpoint`。
  - 调用 `/predict/ocr` 的客户端与上游服务都会经由这里分流到检测或识别逻辑。
================================================================================
"""

import logging

import litserve as ls

from deepdoc.server.adapters.ocr_adapter import OCRAdapter

logger = logging.getLogger(__name__)


class OCREndpoint(ls.LitAPI):
    """LiteServe OCR 端点，实现 `/predict/ocr` 的检测与识别分流。"""


    def __init__(self, model_dir: str):
        """初始化 OCR 端点，并记录模型目录。"""
        super().__init__()
        self.api_path = "/predict/ocr"
        self.model_dir = model_dir
        self.adapter: OCRAdapter | None = None

    def setup(self, device):
        """在 LiteServe 工作进程启动时加载 OCR 适配器。"""
        self.adapter = OCRAdapter(model_dir=self.model_dir)
        self.adapter.load()
        logger.info("OCR model loaded")

    def decode_request(self, request):
        # 同时兼容旧版 Starlette `UploadFile` 和新版 `FormData` 请求格式
        """解析 OCR 请求中的操作模式与图片字节，并完成输入校验。"""
        if hasattr(request, "file"):
            data = request.file.read()
            # 尝试从底层请求上下文中读取 `operator` 参数
            operator = getattr(self, "_request", None)
            if operator is not None:
                operator = operator.query_params.get("operator", "")
            else:
                operator = ""
        else:
            # `FormData` 模式下直接从表单字段中读取文件和 `operator`
            data = request.get("request").file.read()
            op_val = request.get("operator")
            operator = str(op_val) if op_val else ""

        if not data:
            raise ValueError("Empty request body")
        if len(data) > 50 * 1024 * 1024:
            raise ValueError("Image too large")

        operator = operator.strip().lower()
        if operator not in ("det", "rec"):
            raise ValueError(f"Invalid or missing operator '{operator}' (must be 'det' or 'rec')")

        return operator, data

    def predict(self, inputs: tuple):
        """按操作模式分流到 OCR 检测或识别逻辑。"""
        operator, image_data = inputs
        if operator == "det":
            return self.adapter.detect(image_data)
        else:
            return self.adapter.recognize(image_data)

    def encode_response(self, output):
        """直接返回 OCR 适配器生成的响应结构。"""
        return output
