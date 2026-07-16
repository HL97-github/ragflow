"""
================================================================================
版面分析 HTTP 端点模块
================================================================================

【这个文件是干什么的？】
  定义版面分析 HTTP 端点，把客户端上传的图片交给 DLA 适配器推理，并返回标准化框结果。

【在项目中的角色】
  - 位于 DeepDoc 服务端点层，承担 `/predict/dla` 的请求解析和响应编码。
  - 负责把 LiteServe 请求对象转换成适配器可消费的图片字节流。

【几个初学者需要知道的概念】
  - 端点层需要兼容不同 Starlette 请求格式，这是服务升级时常见的兼容点。
  - 这里做大小校验是为了避免异常请求直接压垮推理进程。

【谁调用它？】
  - `deepdoc_server.py` 会实例化并挂载 `DLAEndpoint`。
  - 客户端或上游服务调用 `/predict/dla` 时，最终都会进入这里。
================================================================================
"""



import logging

import litserve as ls

from deepdoc.server.adapters.dla_adapter import DLAAdapter

logger = logging.getLogger(__name__)


class DLAEndpoint(ls.LitAPI):
    """LiteServe 版面分析端点，实现 `/predict/dla` 请求处理。"""


    def __init__(self, model_dir: str, thr: float = 0.2):
        """初始化 DLA 端点，并记录模型目录与阈值配置。"""
        super().__init__()
        self.api_path = "/predict/dla"
        self.model_dir = model_dir
        self.thr = thr
        self.adapter: DLAAdapter | None = None

    def setup(self, device):
        """在 LiteServe 工作进程启动时加载 DLA 适配器。"""
        self.adapter = DLAAdapter(model_dir=self.model_dir, thr=self.thr)
        self.adapter.load()
        logger.info("DLA model loaded")

    def decode_request(self, request):
        # 同时兼容旧版 Starlette `UploadFile` 和新版 `FormData` 请求格式
        """解析上传图片并完成空值与大小校验。"""
        if hasattr(request, "file"):
            data = request.file.read()
        else:
            data = request.get("request").file.read()
        if not data:
            raise ValueError("Empty request body")
        if len(data) > 50 * 1024 * 1024:  # 限制单张图片最大为 50MB
            raise ValueError("Image too large")
        return data

    def predict(self, image_data: bytes):
        """调用 DLA 适配器执行版面分析。"""
        return self.adapter(image_data)

    def encode_response(self, output):
        """把版面分析结果包装为统一响应结构。"""
        return {"bboxes": output}
