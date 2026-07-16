#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""
================================================================================
DeepDoc 视觉能力公共入口模块
================================================================================

【这个文件是干什么的？】
  汇总 DeepDoc 视觉能力的公共导出，并负责把图片、PDF 输入整理成 OCR、版面分析与表格识别都能复用的统一输入输出结构。

【在项目中的角色】
  - 位于 DeepDoc 视觉层入口，统一导出 `OCR`、`Recognizer`、`LayoutRecognizer`、`TableStructureRecognizer` 等能力。
  - 还提供 `init_in_out()`，把目录、图片和 PDF 统一转换成图像列表与输出路径列表。

【几个初学者需要知道的概念】
  - PDF 逐页渲染依赖 `pdfplumber`，并通过共享锁控制并发访问。
  - 这里的入口职责是组织能力与准备通用输入，不负责具体识别算法。

【谁调用它？】
  - 本地调试脚本 `t_ocr.py`、`t_recognizer.py` 会直接导入这里的公共能力。
  - 其他视觉模块和上层调用方也会把这里当作统一入口。
================================================================================
"""

import io
import sys
import threading

import pdfplumber

from .ocr import OCR
from .recognizer import Recognizer
from .layout_recognizer import AscendLayoutRecognizer
from .layout_recognizer import LayoutRecognizer4YOLOv10 as LayoutRecognizer
from .table_structure_recognizer import TableStructureRecognizer

LOCK_KEY_pdfplumber = "global_shared_lock_pdfplumber"
if LOCK_KEY_pdfplumber not in sys.modules:
    sys.modules[LOCK_KEY_pdfplumber] = threading.Lock()


def init_in_out(args):
    """根据命令行参数读取图片或 PDF，并生成与输入一一对应的输出路径列表。"""
    import os
    import traceback

    from PIL import Image

    from common.file_utils import traversal_files

    images = []
    outputs = []

    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    def pdf_pages(fnm, zoomin=3):
        """把 PDF 渲染为逐页图像，并为每一页补齐输出文件名。"""
        nonlocal outputs, images
        with sys.modules[LOCK_KEY_pdfplumber]:
            pdf = pdfplumber.open(fnm)
            images = [p.to_image(resolution=72 * zoomin).annotated for i, p in enumerate(pdf.pages)]

        for i, page in enumerate(images):
            outputs.append(os.path.split(fnm)[-1] + f"_{i}.jpg")
        pdf.close()

    def images_and_outputs(fnm):
        """读取单个输入文件，必要时分发到 PDF 渲染逻辑，并登记输出路径。"""
        nonlocal outputs, images
        if fnm.split(".")[-1].lower() == "pdf":
            pdf_pages(fnm)
            return
        try:
            with open(fnm, "rb") as fp:
                binary = fp.read()
            images.append(Image.open(io.BytesIO(binary)).convert("RGB"))
            outputs.append(os.path.split(fnm)[-1])
        except Exception:
            traceback.print_exc()

    if os.path.isdir(args.inputs):
        for fnm in traversal_files(args.inputs):
            images_and_outputs(fnm)
    else:
        images_and_outputs(args.inputs)

    for i in range(len(outputs)):
        outputs[i] = os.path.join(args.output_dir, outputs[i])

    return images, outputs


__all__ = [
    "OCR",
    "Recognizer",
    "LayoutRecognizer",
    "AscendLayoutRecognizer",
    "TableStructureRecognizer",
    "init_in_out",
]
