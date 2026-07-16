#
# 版权所有 2024 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。
#

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明 `base64_image` 在 RAGFlow 检索与存储工具层中的作用。
  - 提供工具函数、缓存能力或底层适配实现。
  - 尽量把具体连接细节收束在该模块内部。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`image2id`、`parse_storage_composite_id`、`id2image`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import base64
import logging
from functools import partial
from io import BytesIO

from PIL import Image


from common.misc_utils import thread_pool_exec
from rag.utils.lazy_image import open_image_for_processing

test_image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAGQAAABkCAIAAAD/gAIDAAAA6ElEQVR4nO3QwQ3AIBDAsIP9d25XIC+EZE8QZc18w5l9O+AlZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBWYFZgVmBT+IYAHHLHkdEgAAAABJRU5ErkJggg=="
test_image = base64.b64decode(test_image_base64)


async def image2id(d: dict, storage_put_func: partial, objname: str, bucket: str = "imagetemps"):
    """
    概述：
        异步执行`image2id`相关逻辑。
    
    参数：
    - `d`：参数 `d`，含义以当前调用链约定为准。
    - `storage_put_func`：参数 `storage_put_func`，含义以当前调用链约定为准。
    - `objname`：参数 `objname`，含义以当前调用链约定为准。
    - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    import logging
    from io import BytesIO
    from rag.svr.task_executor_limiter import minio_limiter

    if "image" not in d:
        return
    if not d["image"]:
        del d["image"]
        return

    image = d.pop("image")

    def encode_image():
        """
        概述：
            编码`encode_image`相关逻辑。
        
        参数：
        - 无显式参数。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        img, close_after = open_image_for_processing(image, allow_bytes=False)

        if isinstance(img, bytes):
            return bytes(img)

        if not isinstance(img, Image.Image):
            return None

        owned_images = [img] if close_after else []
        try:
            img.load()
            if img.mode in ("RGBA", "P"):
                converted = img.convert("RGB")
                owned_images.append(converted)
                img = converted

            with BytesIO() as buf:
                img.save(buf, format="JPEG")
                return buf.getvalue()
        except (OSError, ValueError) as e:
            logging.warning(f"Saving image exception: {e}")
            return None
        finally:
            for owned_img in owned_images:
                try:
                    owned_img.close()
                except Exception:
                    pass

    jpeg_binary = await thread_pool_exec(encode_image)
    if jpeg_binary is None:
        return

    async with minio_limiter:
        await thread_pool_exec(lambda: storage_put_func(bucket=bucket, fnm=objname, binary=jpeg_binary))

    d["img_id"] = f"{bucket}-{objname}"


def parse_storage_composite_id(composite_id: str) -> tuple[str, str] | None:
    """
    概述：
        执行`parse_storage_composite_id`相关逻辑。
    
    参数：
    - `composite_id`：`composite_id` 对应的标识符。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    parts = composite_id.split("-", 1)
    if len(parts) != 2 or not parts[0] or not parts[1] or composite_id.endswith("-"):
        return None
    return parts[0], parts[1]


def id2image(image_id: str | None, storage_get_func: partial):
    """
    概述：
        执行`id2image`相关逻辑。
    
    参数：
    - `image_id`：`image_id` 对应的标识符。
    - `storage_get_func`：参数 `storage_get_func`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not image_id:
        return
    parsed = parse_storage_composite_id(image_id)
    if not parsed:
        logging.debug("Invalid image_id composite format: %s", image_id)
        return
    bkt, nm = parsed
    try:
        blob = storage_get_func(bucket=bkt, fnm=nm)
        if not blob:
            return
        return Image.open(BytesIO(blob))
    except Exception as e:
        logging.exception(e)
