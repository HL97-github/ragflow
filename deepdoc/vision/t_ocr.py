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
OCR 本地调试脚本模块
================================================================================

【这个文件是干什么的？】
  这是一个本地 OCR 试跑脚本，用来批量读取图片或 PDF，调用 DeepDoc OCR，并把识别结果与可视化图保存到磁盘。

【在项目中的角色】
  - 位于 DeepDoc 视觉调试层，主要服务于开发阶段的手动验证。
  - 负责读取输入、安排多卡并发、执行 OCR 并输出图片和文本文件。

【几个初学者需要知道的概念】
  - 这里的并发控制依赖 `asyncio` 和信号量，用于避免多卡任务互相抢占。
  - 输出目录中既会生成可视化图片，也会生成识别文本，便于肉眼核对。

【谁调用它？】
  - 开发者会从命令行直接执行本脚本验证 OCR 效果。
  - 脚本内部会调用 `deepdoc.vision` 入口导出的 `OCR` 与 `init_in_out()`。
================================================================================
"""

import asyncio
import logging
import os
import sys


from common.misc_utils import thread_pool_exec

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../")))

from deepdoc.vision.seeit import draw_box
from deepdoc.vision import OCR, init_in_out
import argparse
import numpy as np

# os.environ['CUDA_VISIBLE_DEVICES'] = '0,2'  # 2 张 GPU，编号可以不连续
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 使用 1 张 GPU
# os.environ['CUDA_VISIBLE_DEVICES'] = ''  # 使用 CPU


def main(args):
    """执行 OCR 调试脚本，批量处理输入图像并输出可视化与文本文件。"""
    import torch.cuda

    cuda_devices = torch.cuda.device_count()
    limiter = [asyncio.Semaphore(1) for _ in range(cuda_devices)] if cuda_devices > 1 else None
    ocr = OCR()
    images, outputs = init_in_out(args)

    def __ocr(i, id, img):
        """在指定设备上执行单张图像 OCR，并写出图片与文本结果。"""
        print("Task {} start".format(i))
        bxs = ocr(np.array(img), id)
        bxs = [(line[0], line[1][0]) for line in bxs]
        bxs = [{"text": t, "bbox": [b[0][0], b[0][1], b[1][0], b[-1][1]], "type": "ocr", "score": 1} for b, t in bxs if b[0][0] <= b[1][0] and b[0][1] <= b[-1][1]]
        img = draw_box(images[i], bxs, ["ocr"], 1.0)
        img.save(outputs[i], quality=95)
        with open(outputs[i] + ".txt", "w+", encoding="utf-8") as f:
            f.write("\n".join([o["text"] for o in bxs]))

        print("Task {} done".format(i))

    async def __ocr_thread(i, id, img, limiter=None):
        """在线程池中包装单张 OCR 任务，并按设备信号量限制并发。"""
        if limiter:
            async with limiter:
                print(f"Task {i} use device {id}")
                await thread_pool_exec(__ocr, i, id, img)
        else:
            await thread_pool_exec(__ocr, i, id, img)

    async def __ocr_launcher():
        """为全部输入图像创建异步 OCR 任务并等待完成。"""
        tasks = []
        for i, img in enumerate(images):
            dev_id = i % cuda_devices if cuda_devices > 1 else 0
            semaphore = limiter[dev_id] if limiter else None
            tasks.append(asyncio.create_task(__ocr_thread(i, dev_id, img, semaphore)))

        try:
            await asyncio.gather(*tasks, return_exceptions=False)
        except Exception as e:
            logging.error("OCR tasks failed: {}".format(e))
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    asyncio.run(__ocr_launcher())

    print("OCR tasks are all done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", help="Directory where to store images or PDFs, or a file path to a single image or PDF", required=True)
    parser.add_argument("--output_dir", help="Directory where to store the output images. Default: './ocr_outputs'", default="./ocr_outputs")
    args = parser.parse_args()
    main(args)
