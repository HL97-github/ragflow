#!/usr/bin/env python3
"""
================================================================================
DeepDoc 模型下载脚本
================================================================================

【这个文件是干什么的？】
  提供一个简单脚本，用于从 HuggingFace 下载 DeepDoc 服务端运行所需的开源 ONNX 模型文件。

【在项目中的角色】
  - 位于 DeepDoc 服务端运维辅助层，负责准备运行时模型依赖。
  - 只处理模型文件是否存在与下载，不参与实际推理逻辑。

【几个初学者需要知道的概念】
  - 模型目录既可以通过命令行传入，也可以使用默认目录。
  - 离线或镜像环境经常会通过 `HF_ENDPOINT` 切换下载镜像站点。

【谁调用它？】
  - 开发者、本地部署脚本或容器初始化步骤会直接执行本文件。
  - `deepdoc_server.py` 启动前通常需要这些模型文件已经下载完毕。
================================================================================
"""



import os
import sys

REPO_ID = "InfiniFlow/deepdoc"
FILES = [
    "layout.onnx",
    "det.onnx",
    "rec.onnx",
    "tsr.onnx",
    "ocr.res",
]


def main():
    """下载 DeepDoc 服务端所需的开源模型文件到目标目录。"""
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "models"
    os.makedirs(target_dir, exist_ok=True)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")

    for filename in FILES:
        local_path = os.path.join(target_dir, filename)
        if os.path.exists(local_path):
            print(f"  SKIP {filename} (already exists)")
            continue
        print(f"  DOWNLOAD {filename} ...")
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=target_dir,
            endpoint=hf_endpoint,
        )
        print(f"  OK {filename}")

    print(f"\nAll models downloaded to {os.path.abspath(target_dir)}")


if __name__ == "__main__":
    main()
