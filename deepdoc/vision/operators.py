#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
视觉预处理算子模块
================================================================================

【这个文件是干什么的？】
  集中定义 DeepDoc 视觉预处理算子，覆盖图像解码、归一化、缩放、补边、维度变换和通用 NMS 等基础步骤。

【在项目中的角色】
  - 位于 DeepDoc 视觉基础层，给 OCR、版面识别和表格识别提供可组合的预处理能力。
  - 很多模型入口都会先通过这里的算子链把原始输入整理成张量格式。

【几个初学者需要知道的概念】
  - 预处理算子通常按配置顺序执行，因此输入输出数据结构约定很重要。
  - 尺寸缩放时会同步记录比例和原始尺寸，后处理阶段要依赖这些信息。

【谁调用它？】
  - `ocr.py`、`recognizer.py` 等运行时模块会实例化并调用这里的算子。
  - 需要构建新视觉流水线的开发者也会参考本模块的算子定义。
================================================================================
"""

import logging
import sys
import ast
import six
import cv2
import numpy as np
import math
from PIL import Image
from rag.utils.lazy_image import ensure_pil_image


class DecodeImage:
    """图像解码算子，把字节流转换为指定通道顺序的数组图像。"""


    def __init__(self, img_mode="RGB", channel_first=False, ignore_orientation=False, **kwargs):
        """记录图像解码模式、通道顺序和方向处理策略。"""
        self.img_mode = img_mode
        self.channel_first = channel_first
        self.ignore_orientation = ignore_orientation

    def __call__(self, data):
        """把输入字节流解码成数组图像并写回数据字典。"""
        img = data["image"]
        if six.PY2:
            assert isinstance(img, str) and len(img) > 0, "invalid input 'img' in DecodeImage"
        else:
            assert isinstance(img, bytes) and len(img) > 0, "invalid input 'img' in DecodeImage"
        img = np.frombuffer(img, dtype="uint8")
        if self.ignore_orientation:
            img = cv2.imdecode(img, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        else:
            img = cv2.imdecode(img, 1)
        if img is None:
            return None
        if self.img_mode == "GRAY":
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif self.img_mode == "RGB":
            assert img.shape[2] == 3, "invalid shape of image[%s]" % (img.shape)
            img = img[:, :, ::-1]

        if self.channel_first:
            img = img.transpose((2, 0, 1))

        data["image"] = img
        return data


class StandardizeImage:
    """标准化算子，按均值方差配置对图像做缩放与归一化。"""


    def __init__(self, mean, std, is_scale=True, norm_type="mean_std"):
        """记录标准化所需的均值、方差与缩放配置。"""
        self.mean = mean
        self.std = std
        self.is_scale = is_scale
        self.norm_type = norm_type

    def __call__(self, im, im_info):
        """对图像执行缩放和均值方差标准化，并同步返回图像信息。"""

        im = im.astype(np.float32, copy=False)
        if self.is_scale:
            scale = 1.0 / 255.0
            im *= scale

        if self.norm_type == "mean_std":
            mean = np.array(self.mean)[np.newaxis, np.newaxis, :]
            std = np.array(self.std)[np.newaxis, np.newaxis, :]
            im -= mean
            im /= std
        return im, im_info


class NormalizeImage:
    """归一化算子，负责把图像缩放到模型期望的数值分布。"""


    def __init__(self, scale=None, mean=None, std=None, order="chw", **kwargs):
        """初始化归一化参数，并兼容字符串形式的缩放配置。"""
        if isinstance(scale, str):
            try:
                scale = float(scale)
            except ValueError:
                if "/" in scale:
                    parts = scale.split("/")
                    scale = ast.literal_eval(parts[0]) / ast.literal_eval(parts[1])
                else:
                    scale = ast.literal_eval(scale)
        self.scale = np.float32(scale if scale is not None else 1.0 / 255.0)
        mean = mean if mean is not None else [0.485, 0.456, 0.406]
        std = std if std is not None else [0.229, 0.224, 0.225]

        shape = (3, 1, 1) if order == "chw" else (1, 1, 3)
        self.mean = np.array(mean).reshape(shape).astype("float32")
        self.std = np.array(std).reshape(shape).astype("float32")

    def __call__(self, data):
        """对数据字典中的图像做归一化处理。"""
        img = data["image"]
        from PIL import Image

        pil = ensure_pil_image(img)
        if isinstance(pil, Image.Image):
            img = np.array(pil)
        assert isinstance(img, np.ndarray), "invalid input 'img' in NormalizeImage"
        data["image"] = (img.astype("float32") * self.scale - self.mean) / self.std
        return data


class ToCHWImage:
    """通道变换算子，把 HWC 图像转换为 CHW 布局。"""


    def __init__(self, **kwargs):
        """初始化通道变换算子。"""
        pass

    def __call__(self, data):
        """把数据字典中的图像从 HWC 改为 CHW 布局。"""
        img = data["image"]
        from PIL import Image

        pil = ensure_pil_image(img)
        if isinstance(pil, Image.Image):
            img = np.array(pil)
        data["image"] = img.transpose((2, 0, 1))
        return data


class KeepKeys:
    """字段筛选算子，只保留后续流程需要的键。"""
    def __init__(self, keep_keys, **kwargs):
        """记录需要保留的字段列表。"""
        self.keep_keys = keep_keys

    def __call__(self, data):
        """按既定顺序提取并返回指定字段。"""
        data_list = []
        for key in self.keep_keys:
            data_list.append(data[key])
        return data_list


class Pad:
    """补边算子，把图像扩展到固定尺寸或步长对齐尺寸。"""
    def __init__(self, size=None, size_div=32, **kwargs):
        """初始化补边目标尺寸或步长约束。"""
        if size is not None and not isinstance(size, (int, list, tuple)):
            raise TypeError("Type of target_size is invalid. Now is {}".format(type(size)))
        if isinstance(size, int):
            size = [size, size]
        self.size = size
        self.size_div = size_div

    def __call__(self, data):

        """对图像做零值补边，使其满足目标尺寸约束。"""
        img = data["image"]
        img_h, img_w = img.shape[0], img.shape[1]
        if self.size:
            resize_h2, resize_w2 = self.size
            assert img_h < resize_h2 and img_w < resize_w2, "(h, w) of target size should be greater than (img_h, img_w)"
        else:
            resize_h2 = max(int(math.ceil(img.shape[0] / self.size_div) * self.size_div), self.size_div)
            resize_w2 = max(int(math.ceil(img.shape[1] / self.size_div) * self.size_div), self.size_div)
        img = cv2.copyMakeBorder(img, 0, resize_h2 - img_h, 0, resize_w2 - img_w, cv2.BORDER_CONSTANT, value=0)
        data["image"] = img
        return data


class LinearResize:
    """线性缩放算子，按目标尺寸调整图像并记录缩放比例。"""


    def __init__(self, target_size, keep_ratio=True, interp=cv2.INTER_LINEAR):
        """初始化目标尺寸、是否保持比例以及插值方式。"""
        if isinstance(target_size, int):
            target_size = [target_size, target_size]
        self.target_size = target_size
        self.keep_ratio = keep_ratio
        self.interp = interp

    def __call__(self, im, im_info):
        """按目标尺寸缩放图像，并记录缩放后的尺寸与比例。"""

        assert len(self.target_size) == 2
        assert self.target_size[0] > 0 and self.target_size[1] > 0
        _im_channel = im.shape[2]
        im_scale_y, im_scale_x = self.generate_scale(im)
        im = cv2.resize(im, None, None, fx=im_scale_x, fy=im_scale_y, interpolation=self.interp)
        im_info["im_shape"] = np.array(im.shape[:2]).astype("float32")
        im_info["scale_factor"] = np.array([im_scale_y, im_scale_x]).astype("float32")
        return im, im_info

    def generate_scale(self, im):
        """根据原图尺寸与目标尺寸计算横纵缩放比例。"""

        origin_shape = im.shape[:2]
        _im_c = im.shape[2]
        if self.keep_ratio:
            im_size_min = np.min(origin_shape)
            im_size_max = np.max(origin_shape)
            target_size_min = np.min(self.target_size)
            target_size_max = np.max(self.target_size)
            im_scale = float(target_size_min) / float(im_size_min)
            if np.round(im_scale * im_size_max) > target_size_max:
                im_scale = float(target_size_max) / float(im_size_max)
            im_scale_x = im_scale
            im_scale_y = im_scale
        else:
            resize_h, resize_w = self.target_size
            im_scale_y = resize_h / float(origin_shape[0])
            im_scale_x = resize_w / float(origin_shape[1])
        return im_scale_y, im_scale_x


class Resize:
    """基础缩放算子，用固定目标尺寸重采样图像及其多边形。"""
    def __init__(self, size=(640, 640), **kwargs):
        """记录固定目标尺寸。"""
        self.size = size

    def resize_image(self, img):
        """按固定尺寸缩放图像，并返回高宽比例。"""
        resize_h, resize_w = self.size
        ori_h, ori_w = img.shape[:2]  # 图像形状为 `(h, w, c)`
        ratio_h = float(resize_h) / ori_h
        ratio_w = float(resize_w) / ori_w
        img = cv2.resize(img, (int(resize_w), int(resize_h)))
        return img, [ratio_h, ratio_w]

    def __call__(self, data):
        """缩放图像，并在存在多边形时同步调整坐标。"""
        img = data["image"]
        if "polys" in data:
            text_polys = data["polys"]

        img_resize, [ratio_h, ratio_w] = self.resize_image(img)
        if "polys" in data:
            new_boxes = []
            for box in text_polys:
                new_box = []
                for cord in box:
                    new_box.append([cord[0] * ratio_w, cord[1] * ratio_h])
                new_boxes.append(new_box)
            data["polys"] = np.array(new_boxes, dtype=np.float32)
        data["image"] = img_resize
        return data


class DetResizeForTest:
    """检测推理缩放算子，按检测模型约束调整图像大小。"""
    def __init__(self, **kwargs):
        """根据配置选择检测模型的缩放模式与参数。"""
        super(DetResizeForTest, self).__init__()
        self.resize_type = 0
        self.keep_ratio = False
        if "image_shape" in kwargs:
            self.image_shape = kwargs["image_shape"]
            self.resize_type = 1
            if "keep_ratio" in kwargs:
                self.keep_ratio = kwargs["keep_ratio"]
        elif "limit_side_len" in kwargs:
            self.limit_side_len = kwargs["limit_side_len"]
            self.limit_type = kwargs.get("limit_type", "min")
        elif "resize_long" in kwargs:
            self.resize_type = 2
            self.resize_long = kwargs.get("resize_long", 960)
        else:
            self.limit_side_len = 736
            self.limit_type = "min"

    def __call__(self, data):
        """执行检测前缩放，并把原始尺寸和缩放比例写回结果。"""
        img = data["image"]
        src_h, src_w, _ = img.shape
        if sum([src_h, src_w]) < 64:
            img = self.image_padding(img)

        if self.resize_type == 0:
            # 旧写法会同时返回图像与形状信息，这里只保留比例结果
            img, [ratio_h, ratio_w] = self.resize_image_type0(img)
        elif self.resize_type == 2:
            img, [ratio_h, ratio_w] = self.resize_image_type2(img)
        else:
            # 旧写法会同时返回图像与形状信息，这里只保留比例结果
            img, [ratio_h, ratio_w] = self.resize_image_type1(img)
        data["image"] = img
        data["shape"] = np.array([src_h, src_w, ratio_h, ratio_w])
        return data

    def image_padding(self, im, value=0):
        """为过小图像补边，避免后续网络输入尺寸过小。"""
        h, w, c = im.shape
        im_pad = np.zeros((max(32, h), max(32, w), c), np.uint8) + value
        im_pad[:h, :w, :] = im
        return im_pad

    def resize_image_type1(self, img):
        """按固定输入形状缩放图像，可选保持宽高比。"""
        resize_h, resize_w = self.image_shape
        ori_h, ori_w = img.shape[:2]  # 图像形状为 `(h, w, c)`
        if self.keep_ratio is True:
            resize_w = ori_w * resize_h / ori_h
            N = math.ceil(resize_w / 32)
            resize_w = N * 32
        ratio_h = float(resize_h) / ori_h
        ratio_w = float(resize_w) / ori_w
        img = cv2.resize(img, (int(resize_w), int(resize_h)))
        # 如需旧接口，也可以返回原始高宽数组
        return img, [ratio_h, ratio_w]

    def resize_image_type0(self, img):
        """把图像缩放到满足 32 倍数约束的尺寸。"""

        limit_side_len = self.limit_side_len
        h, w, c = img.shape

        # 限制最长边或最短边的缩放范围
        if self.limit_type == "max":
            if max(h, w) > limit_side_len:
                if h > w:
                    ratio = float(limit_side_len) / h
                else:
                    ratio = float(limit_side_len) / w
            else:
                ratio = 1.0
        elif self.limit_type == "min":
            if min(h, w) < limit_side_len:
                if h < w:
                    ratio = float(limit_side_len) / h
                else:
                    ratio = float(limit_side_len) / w
            else:
                ratio = 1.0
        elif self.limit_type == "resize_long":
            ratio = float(limit_side_len) / max(h, w)
        else:
            raise Exception("not support limit type, image ")
        resize_h = int(h * ratio)
        resize_w = int(w * ratio)

        resize_h = max(int(round(resize_h / 32) * 32), 32)
        resize_w = max(int(round(resize_w / 32) * 32), 32)

        try:
            if int(resize_w) <= 0 or int(resize_h) <= 0:
                return None, (None, None)
            img = cv2.resize(img, (int(resize_w), int(resize_h)))
        except BaseException:
            logging.exception("{} {} {}".format(img.shape, resize_w, resize_h))
            sys.exit(0)
        ratio_h = resize_h / float(h)
        ratio_w = resize_w / float(w)
        return img, [ratio_h, ratio_w]

    def resize_image_type2(self, img):
        """按长边限制缩放图像，并对齐到大步长尺寸。"""
        h, w, _ = img.shape

        resize_w = w
        resize_h = h

        if resize_h > resize_w:
            ratio = float(self.resize_long) / resize_h
        else:
            ratio = float(self.resize_long) / resize_w

        resize_h = int(resize_h * ratio)
        resize_w = int(resize_w * ratio)

        max_stride = 128
        resize_h = (resize_h + max_stride - 1) // max_stride * max_stride
        resize_w = (resize_w + max_stride - 1) // max_stride * max_stride
        img = cv2.resize(img, (int(resize_w), int(resize_h)))
        ratio_h = resize_h / float(h)
        ratio_w = resize_w / float(w)

        return img, [ratio_h, ratio_w]


class E2EResizeForTest:
    """端到端识别缩放算子，兼顾总文本场景与常规场景的尺寸约束。"""
    def __init__(self, **kwargs):
        """记录端到端识别场景的最大边和数据集类型。"""
        super(E2EResizeForTest, self).__init__()
        self.max_side_len = kwargs["max_side_len"]
        self.valid_set = kwargs["valid_set"]

    def __call__(self, data):
        """按数据集类型选择缩放策略，并记录原始尺寸与比例。"""
        img = data["image"]
        src_h, src_w, _ = img.shape
        if self.valid_set == "totaltext":
            im_resized, [ratio_h, ratio_w] = self.resize_image_for_totaltext(img, max_side_len=self.max_side_len)
        else:
            im_resized, (ratio_h, ratio_w) = self.resize_image(img, max_side_len=self.max_side_len)
        data["image"] = im_resized
        data["shape"] = np.array([src_h, src_w, ratio_h, ratio_w])
        return data

    def resize_image_for_totaltext(self, im, max_side_len=512):
        """为 TotalText 数据集采用专门的缩放规则。"""
        h, w, _ = im.shape
        resize_w = w
        resize_h = h
        ratio = 1.25
        if h * ratio > max_side_len:
            ratio = float(max_side_len) / resize_h
        resize_h = int(resize_h * ratio)
        resize_w = int(resize_w * ratio)

        max_stride = 128
        resize_h = (resize_h + max_stride - 1) // max_stride * max_stride
        resize_w = (resize_w + max_stride - 1) // max_stride * max_stride
        im = cv2.resize(im, (int(resize_w), int(resize_h)))
        ratio_h = resize_h / float(h)
        ratio_w = resize_w / float(w)
        return im, (ratio_h, ratio_w)

    def resize_image(self, im, max_side_len=512):
        """把图像缩放到满足最大边与步长约束的尺寸。"""

        h, w, _ = im.shape

        resize_w = w
        resize_h = h

        # 先固定长边，再推导另一边尺寸
        if resize_h > resize_w:
            ratio = float(max_side_len) / resize_h
        else:
            ratio = float(max_side_len) / resize_w

        resize_h = int(resize_h * ratio)
        resize_w = int(resize_w * ratio)

        max_stride = 128
        resize_h = (resize_h + max_stride - 1) // max_stride * max_stride
        resize_w = (resize_w + max_stride - 1) // max_stride * max_stride
        im = cv2.resize(im, (int(resize_w), int(resize_h)))
        ratio_h = resize_h / float(h)
        ratio_w = resize_w / float(w)

        return im, (ratio_h, ratio_w)


class KieResize:
    """KIE 任务缩放算子，同时同步调整图像与点位坐标。"""
    def __init__(self, **kwargs):
        """记录 KIE 任务的图像缩放上下限。"""
        super(KieResize, self).__init__()
        self.max_side, self.min_side = kwargs["img_scale"][0], kwargs["img_scale"][1]

    def __call__(self, data):
        """同步缩放图像和标注点位，并保留原始信息。"""
        img = data["image"]
        points = data["points"]
        src_h, src_w, _ = img.shape
        im_resized, scale_factor, [ratio_h, ratio_w], [new_h, new_w] = self.resize_image(img)
        resize_points = self.resize_boxes(img, points, scale_factor)
        data["ori_image"] = img
        data["ori_boxes"] = points
        data["points"] = resize_points
        data["image"] = im_resized
        data["shape"] = np.array([new_h, new_w])
        return data

    def resize_image(self, img):
        """把图像缩放并填充到固定画布，同时返回比例信息。"""
        norm_img = np.zeros([1024, 1024, 3], dtype="float32")
        scale = [512, 1024]
        h, w = img.shape[:2]
        max_long_edge = max(scale)
        max_short_edge = min(scale)
        scale_factor = min(max_long_edge / max(h, w), max_short_edge / min(h, w))
        resize_w, resize_h = int(w * float(scale_factor) + 0.5), int(h * float(scale_factor) + 0.5)
        max_stride = 32
        resize_h = (resize_h + max_stride - 1) // max_stride * max_stride
        resize_w = (resize_w + max_stride - 1) // max_stride * max_stride
        im = cv2.resize(img, (resize_w, resize_h))
        new_h, new_w = im.shape[:2]
        w_scale = new_w / w
        h_scale = new_h / h
        scale_factor = np.array([w_scale, h_scale, w_scale, h_scale], dtype=np.float32)
        norm_img[:new_h, :new_w, :] = im
        return norm_img, scale_factor, [h_scale, w_scale], [new_h, new_w]

    def resize_boxes(self, im, points, scale_factor):
        """按缩放比例调整点位坐标并裁剪到图像边界内。"""
        points = points * scale_factor
        img_shape = im.shape[:2]
        points[:, 0::2] = np.clip(points[:, 0::2], 0, img_shape[1])
        points[:, 1::2] = np.clip(points[:, 1::2], 0, img_shape[0])
        return points


class SRResize:
    """超分辨率缩放算子，准备低分辨率与高分辨率图像输入。"""
    def __init__(self, imgH=32, imgW=128, down_sample_scale=4, keep_ratio=False, min_ratio=1, mask=False, infer_mode=False, **kwargs):
        """记录超分辨率任务的输入输出尺寸与运行模式。"""
        self.imgH = imgH
        self.imgW = imgW
        self.keep_ratio = keep_ratio
        self.min_ratio = min_ratio
        self.down_sample_scale = down_sample_scale
        self.mask = mask
        self.infer_mode = infer_mode

    def __call__(self, data):
        """准备超分辨率任务所需的低分辨率与高分辨率输入。"""
        imgH = self.imgH
        imgW = self.imgW
        images_lr = data["image_lr"]
        transform2 = ResizeNormalize((imgW // self.down_sample_scale, imgH // self.down_sample_scale))
        images_lr = transform2(images_lr)
        data["img_lr"] = images_lr
        if self.infer_mode:
            return data

        images_HR = data["image_hr"]
        _label_strs = data["label"]
        transform = ResizeNormalize((imgW, imgH))
        images_HR = transform(images_HR)
        data["img_hr"] = images_HR
        return data


class ResizeNormalize:
    """把 PIL 图像缩放并标准化为模型可直接使用的数组。"""
    def __init__(self, size, interpolation=Image.BICUBIC):
        """记录目标尺寸与插值方式。"""
        self.size = size
        self.interpolation = interpolation

    def __call__(self, img):
        """把 PIL 图像缩放后转换为归一化数组。"""
        img = img.resize(self.size, self.interpolation)
        img_numpy = np.array(img).astype("float32")
        img_numpy = img_numpy.transpose((2, 0, 1)) / 255
        return img_numpy


class GrayImageChannelFormat:
    """灰度通道格式化算子，把彩色图转换为单通道表示。"""


    def __init__(self, inverse=False, **kwargs):
        """记录是否需要反相灰度图。"""
        self.inverse = inverse

    def __call__(self, data):
        """把彩色图转换成单通道灰度图，并保留原图副本。"""
        img = data["image"]
        img_single_channel = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_expanded = np.expand_dims(img_single_channel, 0)

        if self.inverse:
            data["image"] = np.abs(img_expanded - 1)
        else:
            data["image"] = img_expanded

        data["src_image"] = img
        return data


class Permute:
    """排列算子，把图像维度重排为模型期望的通道顺序。"""


    def __init__(
        self,
    ):
        """初始化维度排列算子。"""
        super(Permute, self).__init__()

    def __call__(self, im, im_info):
        """把图像从 HWC 重排为 CHW，并保留图像信息字典。"""

        im = im.transpose((2, 0, 1)).copy()
        return im, im_info


class PadStride:
    """步长补边算子，保证特征金字塔模型输入尺寸满足步长约束。"""


    def __init__(self, stride=0):
        """记录特征金字塔模型需要的最粗步长。"""
        self.coarsest_stride = stride

    def __call__(self, im, im_info):
        """把图像补齐到步长对齐后的尺寸。"""

        coarsest_stride = self.coarsest_stride
        if coarsest_stride <= 0:
            return im, im_info
        im_c, im_h, im_w = im.shape
        pad_h = int(np.ceil(float(im_h) / coarsest_stride) * coarsest_stride)
        pad_w = int(np.ceil(float(im_w) / coarsest_stride) * coarsest_stride)
        padding_im = np.zeros((im_c, pad_h, pad_w), dtype=np.float32)
        padding_im[:, :im_h, :im_w] = im
        return padding_im, im_info


def decode_image(im_file, im_info):
    """读取图像路径或数组输入，并初始化基础图像信息。"""

    if isinstance(im_file, str):
        with open(im_file, "rb") as f:
            im_read = f.read()
        data = np.frombuffer(im_read, dtype="uint8")
        im = cv2.imdecode(data, 1)  # `cv2` 读入默认是 BGR，这里转换成后续流程需要的 RGB
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    else:
        im = im_file
    im_info["im_shape"] = np.array(im.shape[:2], dtype=np.float32)
    im_info["scale_factor"] = np.array([1.0, 1.0], dtype=np.float32)
    return im, im_info


def preprocess(im, preprocess_ops):
    # 按预处理算子序列依次处理图像
    """按给定算子序列依次处理输入图像。"""
    im_info = {
        "scale_factor": np.array([1.0, 1.0], dtype=np.float32),
        "im_shape": None,
    }
    im, im_info = decode_image(im, im_info)
    for operator in preprocess_ops:
        im, im_info = operator(im, im_info)
    return im, im_info


def nms(bboxes, scores, iou_thresh):
    """对候选框执行非极大值抑制，返回保留索引。"""
    import numpy as np

    x1 = bboxes[:, 0]
    y1 = bboxes[:, 1]
    x2 = bboxes[:, 2]
    y2 = bboxes[:, 3]
    areas = (y2 - y1) * (x2 - x1)

    indices = []
    index = scores.argsort()[::-1]
    while index.size > 0:
        i = index[0]
        indices.append(i)
        x11 = np.maximum(x1[i], x1[index[1:]])
        y11 = np.maximum(y1[i], y1[index[1:]])
        x22 = np.minimum(x2[i], x2[index[1:]])
        y22 = np.minimum(y2[i], y2[index[1:]])
        w = np.maximum(0, x22 - x11 + 1)
        h = np.maximum(0, y22 - y11 + 1)
        overlaps = w * h
        ious = overlaps / (areas[i] + areas[index[1:]] - overlaps)
        idx = np.where(ious <= iou_thresh)[0]
        index = index[idx + 1]
    return indices
