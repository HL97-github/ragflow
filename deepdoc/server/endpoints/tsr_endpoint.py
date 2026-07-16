"""
================================================================================
表格结构 HTTP 端点模块
================================================================================

【这个文件是干什么的？】
  定义表格结构识别 HTTP 端点，把上传的表格图片交给 TSR 适配器推理，并返回结构框结果。

【在项目中的角色】
  - 位于 DeepDoc 服务端点层，承担 `/predict/tsr` 的请求解析和响应编码。
  - 负责统一上传文件兼容逻辑、输入校验和结果封装。

【几个初学者需要知道的概念】
  - TSR 请求通常针对表格截图而不是整页文档，所以端点层更关注图片有效性和尺寸限制。
  - 返回结构中的 `bboxes` 字段是后续调用方约定的稳定接口。

【谁调用它？】
  - `deepdoc_server.py` 会实例化并挂载 `TSREndpoint`。
  - 客户端或上游服务访问 `/predict/tsr` 时会直接进入这里。
================================================================================
"""



import logging

import litserve as ls

from deepdoc.server.adapters.tsr_adapter import TSRAdapter

logger = logging.getLogger(__name__)


class TSREndpoint(ls.LitAPI):
    """LiteServe 表格结构端点，实现 `/predict/tsr` 请求处理。"""


    def __init__(self, model_dir: str, thr: float = 0.2):
        """初始化 TSR 端点，并记录模型目录与阈值配置。"""
        super().__init__()
        self.api_path = "/predict/tsr"
        self.model_dir = model_dir
        self.thr = thr
        self.adapter: TSRAdapter | None = None

    def setup(self, device):
        """在 LiteServe 工作进程启动时加载 TSR 适配器。"""
        self.adapter = TSRAdapter(model_dir=self.model_dir, thr=self.thr)
        self.adapter.load()
        logger.info("TSR model loaded")

    def decode_request(self, request):
        # 同时兼容旧版 Starlette `UploadFile` 和新版 `FormData` 请求格式
        """解析上传图片并完成空值与大小校验。"""
        if hasattr(request, "file"):
            data = request.file.read()
        else:
            data = request.get("request").file.read()
        if not data:
            raise ValueError("Empty request body")
        if len(data) > 50 * 1024 * 1024:
            raise ValueError("Image too large")
        return data

    def predict(self, image_data: bytes):
        """调用 TSR 适配器执行表格结构识别。"""
        return self.adapter(image_data)

    def encode_response(self, output):
        """把表格结构识别结果包装为统一响应结构。"""
        return {"bboxes": output}
