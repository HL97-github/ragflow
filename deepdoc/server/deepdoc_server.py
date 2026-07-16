#!/usr/bin/env python3
"""
================================================================================
DeepDoc 统一服务启动模块
================================================================================

【这个文件是干什么的？】
  作为 DeepDoc 统一模型服务的启动入口，把版面分析、OCR、表格结构识别三个能力组合成同一个 LiteServe 服务进程。

【在项目中的角色】
  - 位于 DeepDoc 服务端入口层，负责解析参数、装配端点并启动 HTTP 服务。
  - 还提供基础的 `/model` 元数据接口和多个能力开关。

【几个初学者需要知道的概念】
  - LiteServe 允许把多个 `LitAPI` 端点放到同一个进程里统一服务。
  - 端点是否启用由命令行参数控制，因此阅读时要先看 `parse_args()`。

【谁调用它？】
  - 命令行或容器启动脚本会直接执行本文件的 `main()`。
  - 各个端点类会被这里实例化并注册到运行中的服务中。
================================================================================
"""



import argparse
import logging
import os

import litserve as ls

from deepdoc.server.endpoints.dla_endpoint import DLAEndpoint
from deepdoc.server.endpoints.ocr_endpoint import OCREndpoint
from deepdoc.server.endpoints.tsr_endpoint import TSREndpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    """解析统一 DeepDoc 服务的命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Unified OSS DeepDoc Model Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=9390, help="Serving port (default: 9390)")
    parser.add_argument("--timeout", type=int, default=100, help="Request timeout in seconds (default: 100)")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "rag", "res", "deepdoc"),
        help="Model file directory",
    )
    parser.add_argument("--disable-dla", action="store_true", dest="disable_dla", default=False, help="Disable DLA endpoint")
    parser.add_argument("--disable-ocr", action="store_true", dest="disable_ocr", default=False, help="Disable OCR endpoint")
    parser.add_argument("--disable-tsr", action="store_true", dest="disable_tsr", default=False, help="Disable TSR endpoint")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    return parser.parse_args()


def main():
    """按命令行配置组装并启动统一 DeepDoc 模型服务。"""
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper(), "INFO"))

    model_dir = os.path.abspath(args.model_dir)
    logger.info("Model directory: %s", model_dir)

    apis = []
    if not args.disable_dla:
        apis.append(DLAEndpoint(model_dir=model_dir))
        logger.info("DLA endpoint enabled")
    if not args.disable_ocr:
        apis.append(OCREndpoint(model_dir=model_dir))
        logger.info("OCR endpoint enabled")
    if not args.disable_tsr:
        apis.append(TSREndpoint(model_dir=model_dir))
        logger.info("TSR endpoint enabled")

    if not apis:
        logger.error("No endpoints enabled")
        return

    server = ls.LitServer(
        lit_api=apis,
        accelerator="cpu",
        workers_per_device=1,
        timeout=args.timeout,
        restart_workers=True,
    )

    # `/model` 返回开源模型元数据，并避开 LitServe 的默认路径冲突
    @server.app.get("/model")
    async def model_info():
        """返回当前服务暴露的模型元数据。"""
        return {"model": "oss", "version": "1.0"}

    logger.info("Starting server on port %d...", args.port)
    server.run(port=args.port)


if __name__ == "__main__":
    main()
