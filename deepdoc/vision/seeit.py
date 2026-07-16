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
视觉结果可视化模块
================================================================================

【这个文件是干什么的？】
  提供结果可视化辅助函数，把识别出的框和标签绘制到图像上，方便人工检查 OCR 或版面分析结果。

【在项目中的角色】
  - 位于 DeepDoc 视觉调试辅助层，负责把结构化结果转换成可视化图片。
  - 主要处理颜色映射、标签文本绘制和输出文件保存。

【几个初学者需要知道的概念】
  - 可视化代码通常只用于开发调试，不直接参与生产识别逻辑。
  - 不同 Pillow 版本的文本尺寸接口不同，因此这里需要兼容处理。

【谁调用它？】
  - `t_ocr.py`、`t_recognizer.py` 等调试脚本会直接调用本模块。
  - 需要人工核对识别结果的开发者也会复用这里的绘制函数。
================================================================================
"""

import logging
import os
import PIL
from PIL import ImageDraw


def save_results(image_list, results, labels, output_dir="output/", threshold=0.5):
    """批量绘制识别结果并把标注后的图像保存到指定目录。"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    for idx, im in enumerate(image_list):
        im = draw_box(im, results[idx], labels, threshold=threshold)

        out_path = os.path.join(output_dir, f"{idx}.jpg")
        im.save(out_path, quality=95)
        logging.debug("save result to: " + out_path)


def draw_box(im, result, labels, threshold=0.5):
    """在单张图像上绘制检测框与标签文本。"""
    draw_thickness = min(im.size) // 320
    draw = ImageDraw.Draw(im)
    color_list = get_color_map_list(len(labels))
    clsid2color = {n.lower(): color_list[i] for i, n in enumerate(labels)}
    result = [r for r in result if r["score"] >= threshold]

    for dt in result:
        color = tuple(clsid2color[dt["type"]])
        xmin, ymin, xmax, ymax = dt["bbox"]
        draw.line([(xmin, ymin), (xmin, ymax), (xmax, ymax), (xmax, ymin), (xmin, ymin)], width=draw_thickness, fill=color)

        # 绘制标签文本
        text = "{} {:.4f}".format(dt["type"], dt["score"])
        tw, th = imagedraw_textsize_c(draw, text)
        draw.rectangle([(xmin + 1, ymin - th), (xmin + tw + 1, ymin)], fill=color)
        draw.text((xmin + 1, ymin - th), text, fill=(255, 255, 255))
    return im


def get_color_map_list(num_classes):
    """为给定类别数生成稳定的 RGB 颜色映射表。"""

    color_map = num_classes * [0, 0, 0]
    for i in range(0, num_classes):
        j = 0
        lab = i
        while lab:
            color_map[i * 3] |= ((lab >> 0) & 1) << (7 - j)
            color_map[i * 3 + 1] |= ((lab >> 1) & 1) << (7 - j)
            color_map[i * 3 + 2] |= ((lab >> 2) & 1) << (7 - j)
            j += 1
            lab >>= 3
    color_map = [color_map[i : i + 3] for i in range(0, len(color_map), 3)]
    return color_map


def imagedraw_textsize_c(draw, text):
    """兼容不同 Pillow 版本，计算文本绘制区域的宽高。"""
    if int(PIL.__version__.split(".")[0]) < 10:
        tw, th = draw.textsize(text)
    else:
        left, top, right, bottom = draw.textbbox((0, 0), text)
        tw, th = right - left, bottom - top

    return tw, th
