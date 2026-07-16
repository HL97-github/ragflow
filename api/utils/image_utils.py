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
Chunk 图片写入对象存储（可纵向拼接）
================================================================================

【这个文件是干什么的？】
  文档分块若带有截图，把图片二进制存到 `settings.STORAGE_IMPL`（如 MinIO）。
  若同名对象已存在，则把旧图与新图上下拼成一张更高的 JPEG 再覆盖写回。

【在项目中的角色】
  - 解析/入库流水线在处理带图 chunk 时调用，保证「同一 key 多张图」合并展示。

【几个初学者需要知道的概念】
  - 对象存储：按 bucket + object name 存取文件，类似网盘 API。
  - PIL.Image：Python 图像库；RGBA 等模式会先转成 RGB 再存 JPEG。
  - BytesIO：把 bytes 当成文件句柄读写，无需落盘。

【谁调用它？】
  - 文档解析、chunk 图片持久化相关服务。
================================================================================
"""

from io import BytesIO

from PIL import Image

from common import settings


def store_chunk_image(bucket, name, image_binary):
    """
    把 chunk 图片存进对象存储。

    若 ``bucket/name`` 已存在：新旧图纵向拼接为一张 JPEG 后 put；
    否则直接 put 本次 ``image_binary``。
    """
    if settings.STORAGE_IMPL.obj_exist(bucket, name):
        old_binary = settings.STORAGE_IMPL.get(bucket, name)
        old_img = Image.open(BytesIO(old_binary))
        new_img = Image.open(BytesIO(image_binary))
        old_img = old_img.convert("RGB")
        new_img = new_img.convert("RGB")
        # 画布宽度取较大者，高度为两者相加
        width = max(old_img.width, new_img.width)
        height = old_img.height + new_img.height
        combined = Image.new("RGB", (width, height), (255, 255, 255))
        combined.paste(old_img, (0, 0))
        combined.paste(new_img, (0, old_img.height))
        buf = BytesIO()
        combined.save(buf, format="JPEG")
        settings.STORAGE_IMPL.put(bucket, name, buf.getvalue())
    else:
        settings.STORAGE_IMPL.put(bucket, name, image_binary)
