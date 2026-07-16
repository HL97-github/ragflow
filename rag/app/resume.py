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
模块概述：
================================================================================

【这个文件是干什么的？】
  模块概述：
  简历文本融合、结构化抽取与字段切分策略。
  核心对象：
  以 chunk 入口为主，并按需补充解析器包装类与辅助函数。
  处理流程：
  先按文档类型抽取原始结构，再归一化文本、媒体或表格结果，最后输出 chunk。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  该文件位于 rag/app 策略层，本次仅补中文学习注释，不调整任何业务逻辑。
================================================================================
"""

import json
import re
import random
import datetime
import unicodedata
import concurrent.futures
from io import BytesIO
from typing import Optional
import numpy as np

from common import settings
from common.constants import MAXIMUM_PAGE_NUMBER

# 用于过滤超长随机字符串的 tiktoken 编码器（参考 SmartResume 的 should_remove 策略）
try:
    import tiktoken

    _tiktoken_encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
except ImportError:
    _tiktoken_encoding = None

# 超长随机字符串模式：匹配 40 个以上的数字字母混合串（如哈希、令牌、追踪 ID 等）
_LONG_RANDOM_PATTERN = re.compile(r"[a-zA-Z0-9\-~_]{40,}")

import logging as logger
from rag.nlp import rag_tokenizer
from deepdoc.parser.utils import get_text

# 用于修复 LLM 返回畸形 JSON 的 json_repair（参考 SmartResume 容错策略）
try:
    import json_repair
except ImportError:
    json_repair = None

# YOLOv10 版面检测器（懒加载，避免未使用时加载模型）
_layout_recognizer = None


def _get_layout_recognizer():
    """
    懒加载版面识别器，并复用单例避免重复初始化。
    """
    global _layout_recognizer
    if _layout_recognizer is None:
        try:
            from deepdoc.vision import LayoutRecognizer

            _layout_recognizer = LayoutRecognizer("layout")
            logger.info("YOLOv10 layout detector loaded successfully")
        except Exception as e:
            logger.warning(f"YOLOv10 layout detector loading failed, falling back to heuristic sorting: {e}")
            _layout_recognizer = False  # Mark as failed to avoid repeated attempts
    return _layout_recognizer if _layout_recognizer is not False else None


# ==================== 常量定义 ====================

# 简历场景中禁止作为筛选字段使用的字段
FORBIDDEN_SELECT_FIELDS = ["name_pinyin_kwd", "edu_first_fea_kwd", "degree_kwd", "sch_rank_kwd", "edu_fea_kwd"]

# 字段名到说明文本的映射（中英双语，用于构造 chunk）
FIELD_MAP_ZH = {
    "name_kwd": "姓名/名字",
    "name_pinyin_kwd": "姓名拼音/名字拼音",
    "gender_kwd": "性别（男，女）",
    "age_int": "年龄/岁/年纪",
    "phone_kwd": "电话/手机/微信",
    "email_tks": "email/e-mail/邮箱",
    "position_name_tks": "职位/职能/岗位/职责",
    "expect_city_names_tks": "期望城市",
    "work_exp_flt": "工作年限/工作年份/N年经验/毕业了多少年",
    "corporation_name_tks": "最近就职(上班)的公司/上一家公司",
    "first_school_name_tks": "第一学历毕业学校",
    "first_degree_kwd": "第一学历",
    "highest_degree_kwd": "最高学历",
    "first_major_tks": "第一学历专业",
    "edu_first_fea_kwd": "第一学历标签",
    "degree_kwd": "过往学历",
    "major_tks": "学过的专业/过往专业",
    "school_name_tks": "学校/毕业院校",
    "sch_rank_kwd": "学校标签",
    "edu_fea_kwd": "教育标签",
    "corp_nm_tks": "就职过的公司/之前的公司/上过班的公司",
    "edu_end_int": "毕业年份",
    "industry_name_tks": "所在行业",
    "birth_dt": "生日/出生年份",
    "expect_position_name_tks": "期望职位/期望职能/期望岗位",
    "skill_tks": "技能/技术栈/编程语言/框架/工具",
    "language_tks": "语言能力/外语水平",
    "certificate_tks": "证书/资质/认证",
    "project_tks": "项目经验/项目名称",
    "work_desc_tks": "工作职责/工作描述",
    "project_desc_tks": "项目描述/项目职责",
    "self_evaluation_tks": "自我评价/个人优势/个人总结",
}

FIELD_MAP_EN = {
    "name_kwd": "Name",
    "name_pinyin_kwd": "Name Pinyin",
    "gender_kwd": "Gender (Male, Female)",
    "age_int": "Age",
    "phone_kwd": "Phone/Mobile/WeChat",
    "email_tks": "Email",
    "position_name_tks": "Position/Title/Role",
    "expect_city_names_tks": "Preferred City",
    "work_exp_flt": "Years of Experience",
    "corporation_name_tks": "Most Recent Company",
    "first_school_name_tks": "First Degree School",
    "first_degree_kwd": "First Degree",
    "highest_degree_kwd": "Highest Degree",
    "first_major_tks": "First Degree Major",
    "edu_first_fea_kwd": "First Degree Tag",
    "degree_kwd": "Past Degrees",
    "major_tks": "Past Majors",
    "school_name_tks": "School/University",
    "sch_rank_kwd": "School Tag",
    "edu_fea_kwd": "Education Tag",
    "corp_nm_tks": "Past Companies",
    "edu_end_int": "Graduation Year",
    "industry_name_tks": "Industry",
    "birth_dt": "Date of Birth",
    "expect_position_name_tks": "Preferred Position/Role",
    "skill_tks": "Skills/Tech Stack/Languages/Frameworks/Tools",
    "language_tks": "Language Proficiency",
    "certificate_tks": "Certificates/Qualifications",
    "project_tks": "Project Experience/Project Name",
    "work_desc_tks": "Job Responsibilities/Description",
    "project_desc_tks": "Project Description/Responsibilities",
    "self_evaluation_tks": "Self-Evaluation/Personal Strengths/Summary",
}


def _is_english(lang: str | None) -> bool:
    """
    判断当前语言配置是否属于英文简历场景。
    """
    if not isinstance(lang, str):
        return False
    return lang.strip().lower() in ("english", "en")


def get_field_map(lang: str) -> dict:
    """
    按语言返回简历字段到检索字段的映射表。
    """
    return FIELD_MAP_EN if _is_english(lang) else FIELD_MAP_ZH


# 向后兼容：默认使用中文版本
FIELD_MAP = FIELD_MAP_ZH


# ==================== 并行 LLM 抽取提示词模板 ====================
# 参考 SmartResume 的任务拆解策略，将抽取过程拆成独立子任务
# 每个提示词末尾都带有 /no_think 标记，用于抑制推理模型输出思维链
# 提示词从 rag/prompts/ 下的 md 文件加载，并支持中英双语版本

from rag.prompts.template import load_prompt


def _load_resume_prompt(name: str, lang: str) -> str:
    """
    加载指定语言的简历抽取提示词模板。
    """
    suffix = "_en" if _is_english(lang) else ""
    return load_prompt(f"{name}{suffix}")


def get_system_prompt(lang: str) -> str:
    """
    获取通用系统提示词。
    """
    return _load_resume_prompt("resume_system", lang)


def get_basic_info_prompt(lang: str) -> str:
    """
    获取基础信息抽取提示词。
    """
    return _load_resume_prompt("resume_basic_info", lang)


def get_work_exp_prompt(lang: str) -> str:
    """
    获取工作经历抽取提示词。
    """
    return _load_resume_prompt("resume_work_exp", lang)


def get_education_prompt(lang: str) -> str:
    """
    获取教育经历抽取提示词。
    """
    return _load_resume_prompt("resume_education", lang)


def get_project_exp_prompt(lang: str) -> str:
    """
    获取项目经历抽取提示词。
    """
    return _load_resume_prompt("resume_project_exp", lang)


# 向后兼容：保留默认中文常量，兼容外部直接引用
SYSTEM_PROMPT = load_prompt("resume_system")
BASIC_INFO_PROMPT = load_prompt("resume_basic_info")
WORK_EXP_PROMPT = load_prompt("resume_work_exp")
EDUCATION_PROMPT = load_prompt("resume_education")
PROJECT_EXP_PROMPT = load_prompt("resume_project_exp")

# LLM 调用的最大重试次数（参考 SmartResume 重试策略）
_LLM_MAX_RETRIES = 2


def _normalize_whitespace(text: str) -> str:
    """
    统一空白字符表现，减少后续匹配中的格式噪声。
    """
    if not text:
        return ""
    # 执行 NFKC 归一化（如全角转半角等）
    text = unicodedata.normalize("NFKC", text)
    # 将各种 Unicode 空格统一成普通空格
    text = re.sub(r"[\u0020\u00A0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000\u00A7]", " ", text)
    # 合并连续空格
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _should_remove_random_str(match: re.Match) -> bool:
    """
    判断当前匹配到的长随机串是否应当从文本中移除。
    """
    if _tiktoken_encoding is None:
        # 当 tiktoken 不可用时，退化为大小写/数字交替频率的简易启发式判断
        s = match.group(0)
        changes = sum(1 for i in range(1, len(s)) if s[i].isdigit() != s[i - 1].isdigit() or (s[i].isalpha() and s[i - 1].isalpha() and s[i].isupper() != s[i - 1].isupper()))
        return changes / len(s) > 0.3
    encoded = _tiktoken_encoding.encode(match.group(0))
    return len(encoded) > len(match.group(0)) * 0.5


def _clean_line_content(text: str) -> str:
    """
    清洗单行文本中的乱码、随机串与多余空白。
    """
    if not text:
        return ""
    # 统一处理 Unicode 空白字符
    text = _normalize_whitespace(text)
    # 过滤超长随机字符串（如哈希、令牌等无意义内容）
    text = _LONG_RANDOM_PATTERN.sub(lambda m: "" if _should_remove_random_str(m) else m.group(0), text)
    # 过滤后顺带清理多余空格
    text = re.sub(r" {2,}", " ", text).strip()
    return text


# ==================== 阶段一：PDF 文本融合与版面重建 ====================


def _is_noise_char(obj: dict) -> bool:
    """
    判断 PDF 元字符是否属于装饰层噪声。
    """
    # 白名单条件 1：使用嵌入字体（字体名带有 “+” 前缀）
    fontname = obj.get("fontname", "")
    if "+" in fontname:
        return False  # Embedded font = body content

    # 白名单条件 2：存在 PDF 结构标签
    tag = obj.get("tag")
    if tag in ("Span", "NonStruct", "P", "H1", "H2", "H3", "H4", "H5", "H6", "TD", "TH", "LI", "L", "Table", "TR", "Figure", "Caption"):
        return False  # Has semantic structure tag = body content

    # 不满足任何白名单条件时，按噪声字符处理
    return True


def _extract_metadata_text(binary: bytes) -> list[dict]:
    """
    优先从 PDF 元数据层抽取带坐标的文本块。
    """
    try:
        import pdfplumber

        blocks = []
        with pdfplumber.open(BytesIO(binary)) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                page_width = page.width or 600

                # 过滤装饰层噪声字符（基于嵌入字体与结构标签的白名单策略）
                # 安全回退：若过滤掉的字符不足原始字符的 30%，说明正文可能使用了
                # 未嵌入且无结构标签的字体，此时跳过过滤以避免误判
                try:
                    original_char_count = len(page.chars)
                    filtered_page = page.filter(lambda obj: not _is_noise_char(obj))
                    filtered_char_count = len(filtered_page.chars)
                    if original_char_count > 0 and filtered_char_count < original_char_count * 0.3:
                        # 若过滤掉超过 70% 的字符，极可能误判，回退到原始页面文本
                        filtered_page = page
                except Exception:
                    filtered_page = page

                # 优先使用 extract_words 抽取文本（可保留真实坐标）
                words = []
                try:
                    words = filtered_page.extract_words(keep_blank_chars=False, use_text_flow=True)
                except Exception:
                    pass

                if words:
                    # 按 Y 坐标将相邻单词聚合成行级文本块
                    # 判定同一行的条件：top 坐标差异不超过阈值
                    line_threshold = 5  # Y coordinate difference threshold (unit: PDF points)
                    current_line_words = [words[0]]

                    def _flush_line(line_words):
                        """
                        在元数据抽取阶段输出并清空当前缓存行。
                        """
                        # 按 x0 排序，保证从左到右的阅读顺序
                        line_words.sort(key=lambda w: float(w.get("x0", 0)))
                        texts = []
                        for w in line_words:
                            texts.append(w.get("text", ""))
                        merged_text = " ".join(texts)
                        if not merged_text.strip():
                            return None
                        return {
                            "text": merged_text.strip(),
                            "x0": float(min(w.get("x0", 0) for w in line_words)),
                            "top": float(min(w.get("top", 0) for w in line_words)),
                            "x1": float(max(w.get("x1", 0) for w in line_words)),
                            "bottom": float(max(w.get("bottom", 0) for w in line_words)),
                            "page": page_idx,
                        }

                    for w in words[1:]:
                        w_top = float(w.get("top", 0))
                        cur_top = float(current_line_words[0].get("top", 0))
                        if abs(w_top - cur_top) <= line_threshold:
                            current_line_words.append(w)
                        else:
                            block = _flush_line(current_line_words)
                            if block:
                                blocks.append(block)
                            current_line_words = [w]

                    # 处理最后一行残留内容
                    if current_line_words:
                        block = _flush_line(current_line_words)
                        if block:
                            blocks.append(block)
                else:
                    # extract_words 失败时回退到 extract_text
                    page_text = None
                    try:
                        page_text = page.extract_text()
                    except Exception:
                        pass
                    if page_text and page_text.strip():
                        raw_lines = page_text.split("\n")
                        line_height = 16
                        for i, line in enumerate(raw_lines):
                            cleaned = line.strip()
                            if not cleaned:
                                continue
                            blocks.append(
                                {
                                    "text": cleaned,
                                    "x0": 0,
                                    "top": i * line_height,
                                    "x1": page_width,
                                    "bottom": i * line_height + line_height - 2,
                                    "page": page_idx,
                                }
                            )

                # 从页面中提取表格内容
                # 很多简历会用表格布局（如个人信息区），单靠 extract_words 可能遗漏表格结构
                try:
                    tables = page.extract_tables()
                    if tables:
                        page_blocks = [b for b in blocks if b["page"] == page_idx]
                        max_top = max((b["top"] for b in page_blocks), default=0) + 20
                        row_height = 16

                        for table in tables:
                            for row in table:
                                if not row:
                                    continue
                                cells = [str(c).strip() for c in row if c and str(c).strip()]
                                if not cells:
                                    continue
                                row_text = " | ".join(cells)
                                # 去重：检查表格内容是否已被 extract_words 提取过
                                is_dup = False
                                for pb in page_blocks:
                                    if all(c in pb["text"] for c in cells[:2]):
                                        is_dup = True
                                        break
                                if is_dup:
                                    continue
                                blocks.append(
                                    {
                                        "text": row_text,
                                        "x0": 0,
                                        "top": max_top,
                                        "x1": page_width,
                                        "bottom": max_top + row_height - 2,
                                        "page": page_idx,
                                    }
                                )
                                max_top += row_height
                except Exception as e:
                    logger.debug(f"PDF table extraction skipped (page {page_idx}): {e}")
        return blocks
    except Exception as e:
        logger.warning(f"PDF metadata extraction failed: {e}")
        return []


def _extract_ocr_text(binary: bytes, meta_blocks: list[dict] | None = None) -> list[dict]:
    """
    在需要时通过 OCR 补齐 PDF 页面文本块。
    """
    if meta_blocks is None:
        meta_blocks = []
    try:
        import pdfplumber
        from deepdoc.vision.ocr import OCR
        import numpy as np

        ocr = OCR()
        blocks = []

        with pdfplumber.open(BytesIO(binary)) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                # 将页面渲染成图片（resolution=216，即默认 72 DPI 的 3 倍）
                img = page.to_image(resolution=216)
                page_img = np.array(img.annotated)

                # 计算 PDF 坐标到图像坐标的缩放系数
                pdf_to_img_scale = 216.0 / 72.0  # = 3.0

                # 在 OCR 前先对元数据抽取出的文本区域做遮挡
                page_meta_blocks = [b for b in meta_blocks if b.get("page") == page_idx]
                if page_meta_blocks:
                    page_img = _blackout_text_regions(page_img, meta_blocks, page_idx, pdf_to_img_scale)

                ocr_result = ocr(page_img)
                if not ocr_result:
                    continue
                for box_info in ocr_result:
                    if isinstance(box_info, (list, tuple)) and len(box_info) >= 2:
                        coords = box_info[0]  # Coordinate points
                        text_info = box_info[1]
                        text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
                        if text.strip() and isinstance(coords, (list, tuple)) and len(coords) >= 4:
                            # 根据四个角点坐标反推出包围框
                            xs = [p[0] for p in coords if isinstance(p, (list, tuple))]
                            ys = [p[1] for p in coords if isinstance(p, (list, tuple))]
                            if xs and ys:
                                blocks.append(
                                    {
                                        "text": text.strip(),
                                        "x0": min(xs),
                                        "top": min(ys),
                                        "x1": max(xs),
                                        "bottom": max(ys),
                                        "page": page_idx,
                                    }
                                )
        return blocks
    except Exception as e:
        logger.warning(f"OCR extraction failed: {e}")
        return []


def _fuse_text_blocks(meta_blocks: list[dict], ocr_blocks: list[dict]) -> list[dict]:
    """
    融合元数据抽取与 OCR 抽取的文本块。
    """
    if not ocr_blocks:
        return meta_blocks
    if not meta_blocks:
        return ocr_blocks

    # 过滤元数据中的乱码文本块
    valid_meta = []
    garbled_count = 0
    for b in meta_blocks:
        if _is_valid_line(b.get("text", "")):
            valid_meta.append(b)
        else:
            garbled_count += 1

    if garbled_count:
        logger.info(f"Detected {garbled_count} garbled blocks in metadata, filtered out")

    # 在遮挡策略下，OCR 不会重复识别已有文本，因此可以直接合并
    fused = valid_meta + ocr_blocks
    return fused


def _layout_aware_reorder(blocks: list[dict]) -> list[dict]:
    """
    结合版面信息重排文本块，恢复更接近阅读顺序的输出。
    """
    if not blocks:
        return blocks

    # 先按页号分组
    pages = {}
    for b in blocks:
        pg = b.get("page", 0)
        pages.setdefault(pg, []).append(b)

    sorted_blocks = []
    for pg in sorted(pages.keys()):
        page_blocks = pages[pg]

        # 通过 X 坐标中位数检测是否为多栏布局
        if len(page_blocks) > 5:
            x_centers = [(b["x0"] + b["x1"]) / 2 for b in page_blocks]
            x_min, x_max = min(x_centers), max(x_centers)
            page_width = x_max - x_min if x_max > x_min else 1

            # 简单双栏检测：若文本块明显分布在左右两侧，则视为双栏
            mid_x = (x_min + x_max) / 2
            left_count = sum(1 for x in x_centers if x < mid_x - page_width * 0.1)
            right_count = sum(1 for x in x_centers if x > mid_x + page_width * 0.1)

            if left_count > 3 and right_count > 3:
                # 多栏布局下按“先左后右、列内自上而下”的顺序重排
                left_blocks = [b for b in page_blocks if (b["x0"] + b["x1"]) / 2 < mid_x]
                right_blocks = [b for b in page_blocks if (b["x0"] + b["x1"]) / 2 >= mid_x]
                left_blocks.sort(key=lambda b: (b["top"], b["x0"]))
                right_blocks.sort(key=lambda b: (b["top"], b["x0"]))
                sorted_blocks.extend(left_blocks)
                sorted_blocks.extend(right_blocks)
                continue

        # 单栏布局下按“自上而下、同行从左到右”的顺序重排
        page_blocks.sort(key=lambda b: (b["top"], b["x0"]))
        sorted_blocks.extend(page_blocks)

    return sorted_blocks


def _build_indexed_text(blocks: list[dict]) -> tuple[str, list[str], list[dict]]:
    """
    把文本块整理成带行号与坐标索引的中间表示。
    """
    if not blocks:
        return "", [], []

    raw_lines = []
    raw_positions = []
    current_line_parts = []
    current_line_blocks = []
    current_top = blocks[0].get("top", 0)
    current_layoutno = blocks[0].get("layoutno", "")
    threshold = 10

    def _merge_line_position(line_blocks: list[dict]) -> dict:
        """
        合并同一行文本的多个坐标片段。
        """
        return {
            "page": line_blocks[0].get("page", 0),
            "x0": min(b.get("x0", 0) for b in line_blocks),
            "x1": max(b.get("x1", 0) for b in line_blocks),
            "top": min(b.get("top", 0) for b in line_blocks),
            "bottom": max(b.get("bottom", 0) for b in line_blocks),
        }

    for b in blocks:
        b_layoutno = b.get("layoutno", "")
        y_changed = abs(b.get("top", 0) - current_top) > threshold
        layout_changed = b_layoutno != current_layoutno and current_layoutno and b_layoutno
        if (y_changed or layout_changed) and current_line_parts:
            raw_lines.append(" ".join(current_line_parts))
            raw_positions.append(_merge_line_position(current_line_blocks))
            current_line_parts = []
            current_line_blocks = []
            current_top = b.get("top", 0)
            current_layoutno = b_layoutno
        current_line_parts.append(b["text"])
        current_line_blocks.append(b)

    if current_line_parts:
        raw_lines.append(" ".join(current_line_parts))
        raw_positions.append(_merge_line_position(current_line_blocks))

    # 过滤空行与乱码行，并同步裁剪坐标信息
    lines = []
    line_positions = []
    for line, pos in zip(raw_lines, raw_positions):
        # 执行 Unicode 归一化并过滤超长随机串（参考 SmartResume 的 _clean_text_content）
        line = _clean_line_content(line)
        if not line:
            continue
        # 乱码检测：若有效字符（中文、ASCII 字母数字、常用标点）占比过低则跳过
        if not _is_valid_line(line):
            continue
        lines.append(line)
        line_positions.append(pos)

    # 修复字段标签被拆分的问题
    # 该步骤不影响坐标信息，保留原始位置
    lines = _fix_split_labels(lines)

    # 构建带行号索引的文本表示
    indexed_parts = [f"[{i}]: {line}" for i, line in enumerate(lines)]
    indexed_text = "\n".join(indexed_parts)

    return indexed_text, lines, line_positions


def _is_valid_line(line: str) -> bool:
    """
    判断一行文本是否足够像正常简历内容。
    """
    if len(line) <= 3:
        # 短行也可能是姓名等有效内容，因此需要保留
        return True

    cid_count = len(re.findall(r"\(cid:\d+\)", line))
    if cid_count >= 3:
        return False
    # 有效字符包括：中文（含扩展区）、ASCII 字母数字、常用标点与空格、全角字符以及 CJK 标点
    valid_chars = re.findall(
        r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"
        r"a-zA-Z0-9\s@.,:;!?()（）【】\-_/\\|·•"
        r"、，。：；！？\u201c\u201d\u2018\u2019《》"
        r"\uff01-\uff5e"
        r"\u3000-\u303f"
        r"#%&+=~`\u00b7\u2022\u2013\u2014"
        r"]",
        line,
    )
    ratio = len(valid_chars) / len(line) if len(line) > 0 else 0
    if ratio < 0.5:
        return False

    # 检测 PDF 自定义字体映射导致的“单字符间隔异常”模式
    # 特征：存在大量“单字符 空格 单字符”的序列，例如 “O U W Z_W V 2 X 3”
    # 统计指标：空格分隔的单字符在非空白字符中的占比
    spaced_singles = re.findall(r"(?:^|\s)([a-zA-Z0-9])(?:\s|$)", line)
    non_space_len = len(line.replace(" ", ""))
    if non_space_len > 5 and len(spaced_singles) > 0:
        # 若该占比过高，则判定为乱码
        single_ratio = len(spaced_singles) / non_space_len
        if single_ratio > 0.3:
            return False

    # 检测连续的无意义大小写数字混合串（如 “UJqZX9V2”）
    # 正常英文单词不会出现如此频繁的大小写切换模式
    garbled_seqs = re.findall(r"[a-zA-Z0-9]{4,}", line.replace(" ", ""))
    if garbled_seqs:
        garbled_count = 0
        for seq in garbled_seqs:
            # 统计大小写切换次数
            case_changes = sum(1 for i in range(1, len(seq)) if (seq[i].isupper() != seq[i - 1].isupper() and seq[i].isalpha() and seq[i - 1].isalpha()) or (seq[i].isdigit() != seq[i - 1].isdigit()))
            # 切换频率过高即可视为乱码序列（例如 “Spring” 只会出现 1 次切换）
            if len(seq) >= 4 and case_changes / len(seq) > 0.5:
                garbled_count += 1
        # 若乱码序列占比过高
        if len(garbled_seqs) > 0 and garbled_count / len(garbled_seqs) > 0.4:
            return False

    return True


def _fix_split_labels(lines: list[str]) -> list[str]:
    """
    修复跨行拆开的字段标签，提升后续抽取稳定性。
    """
    # 常见字段标签拆分模式：由“上行末尾片段 + 下行开头片段”拼成完整标签
    split_patterns = {
        ("姓", "名"): "姓名",
        ("性", "别"): "性别",
        ("年", "龄"): "年龄",
        ("电", "话"): "电话",
        ("邮", "箱"): "邮箱",
        ("学", "历"): "学历",
        ("专", "业"): "专业",
        ("地", "址"): "地址",
        ("籍", "贯"): "籍贯",
        ("民", "族"): "民族",
    }

    fixed = []
    for line in lines:
        # 检测行内拆分模式，例如 “X：内容 Y”，其中 (Y, X) 构成可拼接字段对。
        for (suffix_char, prefix_char), full_label in split_patterns.items():
            # 模式一：“前半标签：内容 后半标签”，即前半部分在行首、后半部分在行尾。
            pattern = rf"^({re.escape(prefix_char)})\s*[:：]\s*(.+?)\s+{re.escape(suffix_char)}\s*$"
            m = re.match(pattern, line)
            if m:
                content = m.group(2).strip()
                line = f"{full_label}：{content}"
                break
            # 模式二：“后半标签 内容 前半标签：”，即后半部分在行首、前半部分在行尾。
            pattern2 = rf"^{re.escape(suffix_char)}\s*[:：]?\s*(.+?)\s+{re.escape(prefix_char)}\s*$"
            m2 = re.match(pattern2, line)
            if m2:
                content = m2.group(1).strip()
                line = f"{full_label}：{content}"
                break
        fixed.append(line)
    return fixed


def extract_text(filename: str, binary: bytes) -> tuple[str, list[str], list[dict]]:
    """
    按文件类型抽取简历文本，并返回行文本与位置信息。
    """
    fname_lower = filename.lower()

    try:
        if fname_lower.endswith(".pdf"):
            # 执行双路径文本抽取
            meta_blocks = _extract_metadata_text(binary)
            ocr_blocks = []

            # 判断是否需要 OCR 补充：
            # 1. 元数据文本过短（少于 100 个字符）
            # 2. 元数据乱码比例过高（常由自定义字体映射导致）
            meta_text_len = sum(len(b["text"]) for b in meta_blocks)
            need_ocr = False

            if meta_text_len < 100:
                logger.info("PDF metadata text too short, enabling OCR supplementation")
                need_ocr = True
            else:
                # 检查元数据文本质量，计算有效行占比
                # 若大量行被 _is_valid_line 判定为乱码，说明 PDF 字体映射存在问题
                valid_line_count = 0
                total_line_count = 0
                for b in meta_blocks:
                    text = b.get("text", "").strip()
                    if not text:
                        continue
                    total_line_count += 1
                    if _is_valid_line(text):
                        valid_line_count += 1
                if total_line_count > 0:
                    valid_ratio = valid_line_count / total_line_count
                    if valid_ratio < 0.6:
                        logger.info(f"PDF metadata text quality low (valid line ratio {valid_ratio:.1%}), enabling OCR supplementation")
                        need_ocr = True

            if need_ocr:
                # Blackout strategy: black out metadata-extracted regions before OCR
                ocr_blocks = _extract_ocr_text(binary, meta_blocks=meta_blocks)

            # 融合多路文本结果
            fused_blocks = _fuse_text_blocks(meta_blocks, ocr_blocks)

            # 执行版面感知排序，优先使用 YOLOv10，失败时回退到启发式方法
            sorted_blocks = _layout_detect_reorder(fused_blocks, binary)

            # 构建带坐标信息的行号索引文本
            return _build_indexed_text(sorted_blocks)

        elif fname_lower.endswith(".docx"):
            from docx import Document

            doc = Document(BytesIO(binary))
            lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

            # 从 DOCX 中提取表格内容
            # 参考 naive.py 中 Docx 类的表格处理逻辑
            # 很多简历会用表格承载个人信息，仅遍历段落会漏掉这些内容
            for table in doc.tables:
                for row in table.rows:
                    cells = []
                    for cell in row.cells:
                        cell_text = cell.text.strip()
                        if cell_text:
                            cells.append(cell_text)
                    if not cells:
                        continue
                    row_text = " | ".join(cells)
                    # 去重：如果该行文本已出现在 lines 中则跳过
                    if row_text not in lines:
                        lines.append(row_text)

            indexed = "\n".join(f"[{i}]: {line}" for i, line in enumerate(lines))
            # DOCX 不提供坐标信息，因此返回空列表
            return indexed, lines, []

        else:
            text = get_text(filename, binary)
            lines = [line.strip() for line in text.split("\n") if line.strip()]
            indexed = "\n".join(f"[{i}]: {line}" for i, line in enumerate(lines))
            return indexed, lines, []

    except Exception:
        logger.exception(f"Text extraction failed: {filename}")
        return "", [], []


# ==================== 阶段二：并行 LLM 结构化抽取 ====================


def _clean_llm_json_response(response: str) -> str:
    """
    清理 LLM 返回中的思考标签、代码块包裹与多余转义。
    """
    text = response.strip()
    # 移除 Markdown 代码块包裹标记
    text = text.replace("```json", "").replace("```", "").strip()
    # 移除推理模型的思考标签
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # 按 SmartResume 的方式清理转义引号
    text = text.replace('\\"', '"')
    # 按 SmartResume 的策略定位首个 { 与最后一个 }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _parse_json_with_repair(text: str) -> dict:
    """
    尽量修复并解析 LLM 返回的 JSON 结果。
    """
    # 第一次尝试：按标准 JSON 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 第二次尝试：替换 Python 风格字面量（参考 SmartResume）
    repaired = text.replace("'", '"')
    repaired = repaired.replace("True", "true")
    repaired = repaired.replace("False", "false")
    repaired = repaired.replace("None", "null")
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    # 第三次尝试：借助 json_repair 修复
    if json_repair is not None:
        try:
            return json_repair.loads(text)
        except Exception:
            pass

    # 所有修复策略均失败
    raise json.JSONDecodeError("All JSON repair strategies failed", text, 0)


def _call_llm(prompt: str, tenant_id, lang: str) -> Optional[dict]:
    """
    调用 LLM 执行单项简历抽取任务，并带重试策略。
    """
    try:
        from api.db.services.llm_service import LLMBundle
        from common.constants import LLMType

        llm = LLMBundle(tenant_id, LLMType.CHAT, lang=lang)

        for attempt in range(_LLM_MAX_RETRIES + 1):
            try:
                # 重试时提高 temperature，以增加输出多样性（参考 SmartResume）
                temperature = 0.1 if attempt == 0 else 1.0
                gen_conf = {"temperature": temperature, "max_tokens": 2048}
                if attempt > 0:
                    gen_conf["seed"] = random.randint(0, 1000000)

                response = llm._run_coroutine_sync(
                    llm.async_chat(
                        system=get_system_prompt(lang),
                        history=[{"role": "user", "content": prompt}],
                        gen_conf=gen_conf,
                    )
                )
                cleaned = _clean_llm_json_response(response)
                return _parse_json_with_repair(cleaned)

            except json.JSONDecodeError as e:
                if attempt < _LLM_MAX_RETRIES:
                    logger.info(f"LLM JSON parse failed (attempt {attempt + 1}), retrying: {e}")
                    continue
                else:
                    logger.warning(f"LLM JSON parse failed (retries exhausted): {e}")
                    return None

    except Exception as e:
        logger.warning(f"LLM call failed: {e}")
        return None


def _normalize_for_comparison(text: str) -> str:
    """
    对文本做标准化，便于去重与相似度比较。
    """
    if not text:
        return ""
    # 执行 Unicode NFKC 归一化（如全角转半角）
    text = unicodedata.normalize("NFKC", text)
    # 移除所有空白字符
    text = re.sub(r"\s+", "", text)
    return text.lower()


def _calc_single_exp_years(start_str: str, end_str: str) -> float:
    """
    计算单段经历的时间跨度。
    """
    from datetime import datetime

    start_str = str(start_str).strip()
    end_str = str(end_str).strip()
    if not start_str:
        return 0

    start_date = _parse_date_str(start_str)
    if not start_date:
        return 0

    if end_str in ("至今", "现在", "present", "Present", "now", "Now", ""):
        end_date = datetime.now()
    else:
        end_date = _parse_date_str(end_str)
        if not end_date:
            end_date = datetime.now()

    months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    if months <= 0:
        return 0
    return round(months / 12.0, 1)


def _calculate_work_years(experiences: list[dict]) -> float:
    """
    汇总多段工作经历，推算总工龄。
    """
    total = 0.0
    for exp in experiences:
        total += _calc_single_exp_years(exp.get("start_date", ""), exp.get("end_date", ""))
    return round(total, 1)


def _parse_date_str(date_str: str) -> Optional[datetime.datetime]:
    """
    解析简历里常见的中英文日期字符串。
    """
    from datetime import datetime

    date_str = date_str.strip()
    # 尝试匹配 year.month、year-month、year/month、year年month月 等日期格式
    patterns = [
        (r"((?:19|20)\d{2})[.\-/年](\d{1,2})", "%Y-%m"),
        (r"^((?:19|20)\d{2})$", "%Y"),
    ]
    for pattern, _ in patterns:
        m = re.search(pattern, date_str)
        if m:
            try:
                year = int(m.group(1))
                month = int(m.group(2)) if len(m.groups()) > 1 else 1
                # 校验月份取值范围
                if month < 1 or month > 12:
                    month = 1
                return datetime(year, month, 1)
            except (ValueError, IndexError):
                continue
    return None


def _extract_description_from_range(index_range: list, lines: list[str], company: str = "", position: str = "") -> str:
    """
    根据行号范围回抽工作或项目描述原文。
    """
    if not index_range or len(index_range) != 2:
        return ""

    start_idx, end_idx = int(index_range[0]), int(index_range[1])

    # 执行边界安全检查
    if start_idx < 0 or end_idx >= len(lines) or start_idx > end_idx:
        return ""

    extracted_lines = lines[start_idx : end_idx + 1]

    # 过滤同时包含公司名和职位名的行（参考 SmartResume）
    if company or position:
        norm_company = _normalize_for_comparison(company)
        norm_position = _normalize_for_comparison(position)
        filtered = []
        for line in extracted_lines:
            norm_line = _normalize_for_comparison(line)
            # 若一行同时含公司名与职位名，通常是标题行，应跳过
            if norm_company and norm_position and norm_company in norm_line and norm_position in norm_line:
                continue
            # 若一行恰好等于公司名或职位名，也一并跳过
            if norm_line == norm_company or norm_line == norm_position:
                continue
            filtered.append(line)
        extracted_lines = filtered

    if not extracted_lines:
        return ""

    return "\n".join(line.strip() for line in extracted_lines if line.strip())


def _extract_basic_info(indexed_text: str, tenant_id, lang: str) -> Optional[dict]:
    """
    调用 LLM 抽取基础信息字段。
    """
    prompt = get_basic_info_prompt(lang).format(indexed_text=indexed_text[:8000])
    return _call_llm(prompt, tenant_id, lang)


def _extract_work_experience(indexed_text: str, tenant_id, lang: str) -> Optional[dict]:
    """
    调用 LLM 抽取工作经历字段。
    """
    prompt = get_work_exp_prompt(lang).format(indexed_text=indexed_text)
    return _call_llm(prompt, tenant_id, lang)


def _extract_education(indexed_text: str, tenant_id, lang: str) -> Optional[dict]:
    """
    调用 LLM 抽取教育背景字段。
    """
    prompt = get_education_prompt(lang).format(indexed_text=indexed_text)
    return _call_llm(prompt, tenant_id, lang)


def _extract_project_experience(indexed_text: str, tenant_id, lang: str) -> Optional[dict]:
    """
    调用 LLM 抽取项目经历字段。
    """
    prompt = get_project_exp_prompt(lang).format(indexed_text=indexed_text)
    return _call_llm(prompt, tenant_id, lang)


def parse_with_llm(indexed_text: str, lines: list[str], tenant_id, lang: str) -> Optional[dict]:
    """
    并行组织多项 LLM 抽取，并合并为统一简历结构。
    """
    try:
        # 并行执行四个子任务
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_basic = executor.submit(_extract_basic_info, indexed_text, tenant_id, lang)
            future_work = executor.submit(_extract_work_experience, indexed_text, tenant_id, lang)
            future_edu = executor.submit(_extract_education, indexed_text, tenant_id, lang)
            future_project = executor.submit(_extract_project_experience, indexed_text, tenant_id, lang)

            basic_info = future_basic.result(timeout=60)
            work_exp = future_work.result(timeout=60)
            education = future_edu.result(timeout=60)
            project_exp = future_project.result(timeout=60)

        # 合并各子任务结果
        resume = {}

        # 合并基础信息结果
        if basic_info:
            resume.update(basic_info)
            logger.info(f"Basic info extraction succeeded: {len(basic_info)} fields")

        # 处理工作经历结果（基于行号指针抽取）
        if work_exp and "workExperience" in work_exp:
            experiences = work_exp["workExperience"]
            companies = []
            positions = []
            work_descs = []
            # 保存每段经历的详细信息（日期、年限），供后续 chunk 构造使用
            work_exp_details = []
            for exp in experiences:
                company = exp.get("company", "")
                position = exp.get("position", "")
                start_date = exp.get("start_date", "")
                end_date = exp.get("end_date", "")
                # 计算当前经历条目的年限
                years = _calc_single_exp_years(start_date, end_date)
                if company:
                    companies.append(company)
                if position:
                    positions.append(position)
                # Save detailed info for each experience entry
                work_exp_details.append(
                    {
                        "company": company,
                        "position": position,
                        "start_date": start_date,
                        "end_date": end_date,
                        "years": years,
                    }
                )
                # 使用行号指针机制，从原文按行范围回抽描述文本
                # 借助 _extract_description_from_range 过滤标题行（参考 SmartResume）
                desc_lines = exp.get("desc_lines", [])
                if isinstance(desc_lines, list) and len(desc_lines) == 2:
                    desc = _extract_description_from_range(desc_lines, lines, company=company, position=position)
                    if desc.strip():
                        work_descs.append(desc.strip())

            if companies:
                resume["corp_nm_tks"] = companies
                resume["corporation_name_tks"] = companies[0]
            if positions:
                resume["position_name_tks"] = positions
            if work_descs:
                resume["work_desc_tks"] = work_descs
            # 将经历详情保存给 _build_chunk_document 使用
            if work_exp_details:
                resume["_work_exp_details"] = work_exp_details
            # 根据各段经历的日期计算总工龄，覆盖基础信息里 LLM 的估算值
            calculated_years = _calculate_work_years(experiences)
            if calculated_years > 0:
                resume["work_exp_flt"] = calculated_years
            logger.info(f"Work experience extraction succeeded: {len(experiences)} entries, calculated total years: {calculated_years}")

        # 处理教育背景结果
        if education and "education" in education:
            edu_list = education["education"]
            schools = []
            majors = []
            degrees = []
            for edu in edu_list:
                if edu.get("school"):
                    schools.append(edu["school"])
                if edu.get("major"):
                    majors.append(edu["major"])
                if edu.get("degree"):
                    degrees.append(edu["degree"])
                # 提取毕业年份
                end_date = edu.get("end_date", "")
                if end_date and not resume.get("edu_end_int"):
                    year_match = re.search(r"(19|20)\d{2}", str(end_date))
                    if year_match:
                        resume["edu_end_int"] = int(year_match.group(0))

            if schools:
                resume["school_name_tks"] = schools
                resume["first_school_name_tks"] = schools[-1]  # Earliest school is usually last
            if majors:
                resume["major_tks"] = majors
                resume["first_major_tks"] = majors[-1]
            if degrees:
                resume["degree_kwd"] = degrees
                # 推断最高学历，兼容中英文学历名称
                degree_rank = {
                    "博士": 5,
                    "PhD": 5,
                    "Doctor": 5,
                    "硕士": 4,
                    "Master": 4,
                    "MBA": 4,
                    "EMBA": 4,
                    "MPA": 4,
                    "本科": 3,
                    "Bachelor": 3,
                    "大专": 2,
                    "专科": 2,
                    "Associate": 2,
                    "Diploma": 2,
                    "高中": 1,
                    "High School": 1,
                }
                highest = max(degrees, key=lambda d: degree_rank.get(d, 0), default="")
                if highest:
                    resume["highest_degree_kwd"] = highest
                resume["first_degree_kwd"] = degrees[-1] if degrees else ""
            logger.info(f"Education extraction succeeded: {len(edu_list)} entries")

        # 处理项目经历结果（与工作经历相同的行号指针抽取思路）
        if project_exp and "projectExperience" in project_exp:
            projects = project_exp["projectExperience"]
            project_names = []
            project_descs = []
            for proj in projects:
                name = proj.get("project_name", "")
                if name:
                    project_names.append(name)
                # Index pointer mechanism: extract project description from original text by line range
                desc_lines = proj.get("desc_lines", [])
                if isinstance(desc_lines, list) and len(desc_lines) == 2:
                    desc = _extract_description_from_range(desc_lines, lines, company=name, position=proj.get("role", ""))
                    if desc.strip():
                        project_descs.append(desc.strip())

            if project_names:
                resume["project_tks"] = project_names
            if project_descs:
                resume["project_desc_tks"] = project_descs
            logger.info(f"Project experience extraction succeeded: {len(projects)} entries")

        if not resume.get("name_kwd"):
            resume["name_kwd"] = "Unknown" if _is_english(lang) else "未知"

        return resume if len(resume) > 2 else None

    except concurrent.futures.TimeoutError:
        logger.warning("LLM parallel extraction timed out")
        return None
    except Exception as e:
        logger.warning(f"LLM parallel extraction failed: {e}")
        return None


# ==================== 阶段三：正则回退解析 ====================


def parse_with_regex(text: str, lang: str = "Chinese") -> dict:
    """
    当 LLM 不可用或失败时，使用正则规则兜底解析简历。
    """
    resume: dict = {}
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    # --- 提取姓名 ---
    if _is_english(lang):
        # 英文简历：优先匹配 “Name: XXX” 形式
        for line in lines[:30]:
            name_match = re.search(r"(?:Name|Full\s*Name)\s*[:：]\s*([A-Za-z][A-Za-z\s\-\.]{1,40})", line, re.IGNORECASE)
            if name_match:
                resume["name_kwd"] = name_match.group(1).strip()
                break
        # 英文简历策略 2：首行若较短且不含数字，则可能是姓名
        if "name_kwd" not in resume and lines:
            first = lines[0].strip()
            if len(first) <= 40 and not re.search(r"\d", first) and re.match(r"^[A-Za-z][A-Za-z\s\-\.]+$", first):
                resume["name_kwd"] = first
    else:
        # 中文简历：按中文字段规则执行匹配。
        for line in lines[:30]:
            name_match = re.search(r"姓\s*名\s*[:：]\s*([\u4e00-\u9fa5]{2,4})", line)
            if name_match:
                resume["name_kwd"] = name_match.group(1)
                break

        # 策略 2：在前 20 行中查找独立中文姓名（2 到 4 字），并排除常见头衔词
        if "name_kwd" not in resume:
            title_words = {
                "个人",
                "简历",
                "求职",
                "应聘",
                "基本",
                "信息",
                "概述",
                "简介",
                "教育",
                "工作",
                "经历",
                "经验",
                "技能",
                "项目",
                "自我",
                "评价",
                "专业",
                "技术",
                "证书",
                "语言",
                "能力",
                "培训",
                "荣誉",
                "奖项",
            }
            for line in lines[:20]:
                if any(w in line for w in title_words):
                    continue
                if re.search(r"[:：]", line) and len(line) > 6:
                    continue
                cleaned = re.sub(r"^[A-Za-z_\-\d\s]+\s+", "", line)
                cleaned = re.sub(r"\s+[A-Za-z_\-\d\s]+$", "", cleaned).strip()
                if 2 <= len(cleaned) <= 4 and re.match(r"^[\u4e00-\u9fa5]{2,4}$", cleaned):
                    resume["name_kwd"] = cleaned
                    break

        # 策略 3：若首行较短且不含数字，也视作潜在姓名
        if "name_kwd" not in resume and lines:
            first = lines[0].strip()
            if len(first) <= 10 and not re.search(r"\d", first):
                cn_part = re.findall(r"[\u4e00-\u9fa5]+", first)
                if cn_part and 2 <= len(cn_part[0]) <= 4:
                    resume["name_kwd"] = cn_part[0]

    # --- 提取电话号码 ---
    phones = re.findall(r"1[3-9]\d{9}", text)
    if phones:
        resume["phone_kwd"] = phones[0]

    # --- 提取邮箱 ---
    emails = re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    if emails:
        resume["email_tks"] = emails[0]

    # --- 提取性别 ---
    if _is_english(lang):
        # 英文简历：优先匹配 “Gender: Male/Female” 形式
        gender_label = re.search(r"(?:Gender|Sex)\s*[:：]\s*(Male|Female|M|F)", text, re.IGNORECASE)
        if gender_label:
            raw = gender_label.group(1).strip().upper()
            resume["gender_kwd"] = "Male" if raw in ("M", "MALE") else "Female"
        else:
            gender_match = re.search(r"\b(Male|Female)\b", text[:500], re.IGNORECASE)
            if gender_match:
                resume["gender_kwd"] = gender_match.group(1).capitalize()
    else:
        # 中文简历：按中文字段规则执行匹配。
        gender_label = re.search(r"性\s*别\s*[:：]\s*(男|女)", text)
        if gender_label:
            resume["gender_kwd"] = gender_label.group(1)
        else:
            gender_match = re.search(r"(男|女)", text[:500])
            if gender_match:
                resume["gender_kwd"] = gender_match.group(1)

    # --- 提取年龄 ---
    if _is_english(lang):
        # 英文简历：匹配 “25 years old” 或 “Age: 25” 形式
        age_match = re.search(r"(?:Age)\s*[:：]\s*(\d{1,2})", text, re.IGNORECASE)
        if not age_match:
            age_match = re.search(r"(\d{1,2})\s*years?\s*old", text, re.IGNORECASE)
        if age_match:
            resume["age_int"] = int(age_match.group(1))
    else:
        # 中文简历：按中文字段规则执行匹配。
        age_match = re.search(r"(\d{1,2})\s*岁", text)
        if age_match:
            resume["age_int"] = int(age_match.group(1))

    # --- 提取出生日期 ---
    if _is_english(lang):
        # 英文简历：匹配 “1990-01-15” 或 “Jan 15, 1990” 等格式
        birth_match = re.search(r"(?:Birth|DOB|Date\s*of\s*Birth)\s*[:：]\s*(.{6,20})", text, re.IGNORECASE)
        if birth_match:
            resume["birth_dt"] = birth_match.group(1).strip()
        else:
            birth_match = re.search(r"(19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}", text)
            if birth_match:
                resume["birth_dt"] = birth_match.group(0)
    else:
        # 中文简历：按中文字段规则执行匹配。
        birth_match = re.search(r"(19|20)\d{2}[年/-]\d{1,2}[月/-]\d{1,2}", text)
        if birth_match:
            resume["birth_dt"] = birth_match.group(0)

    # --- 提取学历层次 ---
    degree_keywords_zh = ["博士", "硕士", "本科", "大专", "专科", "高中", "MBA", "EMBA", "MPA"]
    degree_keywords_en = ["PhD", "Master", "Bachelor", "Associate", "Diploma", "High School", "MBA", "EMBA", "MPA", "Doctor"]
    degree_keywords = degree_keywords_en if _is_english(lang) else degree_keywords_zh
    found_degrees = [d for d in degree_keywords if d in text]
    if found_degrees:
        resume["degree_kwd"] = found_degrees

    # --- 提取毕业院校 ---
    if _is_english(lang):
        # 英文简历：匹配 “University/College/Institute/School” 等关键词
        schools = re.findall(r"([A-Z][A-Za-z\s\-&]{2,40}(?:University|College|Institute|School|Academy))", text)
        # 移除多余空白字符
        schools = [re.sub(r"\s+", " ", s).strip() for s in schools]
    else:
        # 中文简历：按中文字段规则执行匹配。
        schools = re.findall(r"[\u4e00-\u9fa5]{2,15}(?:大学|学院|职业技术学院)", text)
    if schools:
        resume["school_name_tks"] = list(set(schools))
        resume["first_school_name_tks"] = schools[0]

    # --- 提取专业 ---
    if _is_english(lang):
        # 英文简历：匹配 “Major: XXX” / “Field of Study: XXX” / “Specialization: XXX” 等形式
        majors = re.findall(r"(?:Major|Field\s*of\s*Study|Specialization|Concentration)\s*[:：]\s*([A-Za-z\s\-&,]{2,40})", text, re.IGNORECASE)
        majors = [m.strip() for m in majors if m.strip()]
    else:
        # 中文简历：按中文字段规则执行匹配。
        majors = re.findall(r"专业[:：]\s*([\u4e00-\u9fa5]{2,20})", text)
    if majors:
        resume["major_tks"] = majors
        resume["first_major_tks"] = majors[0]

    # --- 提取公司名称 ---
    if _is_english(lang):
        # 英文简历：匹配常见公司后缀
        en_company_patterns = [
            r"([A-Z][A-Za-z\s\-&,\.]{2,40}(?:Inc\.|Corp\.|Ltd\.|LLC|Co\.|Company|Group|Technologies|Technology|Solutions|Consulting|Services|Bank))",
        ]
        companies = []
        for pattern in en_company_patterns:
            companies.extend(re.findall(pattern, text))
        companies = [re.sub(r"\s+", " ", c).strip() for c in companies]
    else:
        # 中文简历：按中文字段规则执行匹配。
        company_patterns = [
            r"[\u4e00-\u9fa5]{2,20}[（(][\u4e00-\u9fa5]{2,10}[)）](?:科技|信息技术|网络科技)?(?:股份)?有限公司",
            r"[\u4e00-\u9fa5]{4,20}(?:科技|信息技术|网络科技|银行)?(?:股份)?有限公司",
        ]
        companies = []
        for pattern in company_patterns:
            companies.extend(re.findall(pattern, text))

    unique_companies = []
    seen = set()
    # 动词过滤词表（中英双语）
    filter_verbs = ["completed", "conducted", "implemented", "responsible", "participated", "developed"] if _is_english(lang) else ["完成", "进行", "实施", "负责", "参与", "开发"]
    min_len = 3 if _is_english(lang) else 6
    for c in companies:
        if len(c) < min_len or any(v in c.lower() for v in filter_verbs) or c in seen:
            continue
        is_sub = False
        for existing in list(unique_companies):
            if c in existing:
                is_sub = True
                break
            if existing in c:
                unique_companies.remove(existing)
                seen.discard(existing)
        if not is_sub:
            unique_companies.append(c)
            seen.add(c)

    if unique_companies:
        resume["corp_nm_tks"] = unique_companies
        resume["corporation_name_tks"] = unique_companies[0]

    # --- 提取职位（增强上下文约束以降低噪声） ---
    if _is_english(lang):
        # 英文简历：策略 1，匹配 “Title/Position/Role: XXX” 形式
        position_label_matches = re.findall(r"(?:Title|Position|Role|Job\s*Title)\s*[:：]\s*([A-Za-z\s\-/&]{2,30})", text, re.IGNORECASE)
        positions = [p.strip() for p in position_label_matches if p.strip()]

        # 英文简历：策略 2，匹配常见职位后缀关键词
        en_position_suffixes = [
            "Engineer",
            "Manager",
            "Director",
            "Supervisor",
            "Specialist",
            "Designer",
            "Consultant",
            "Assistant",
            "Architect",
            "Analyst",
            "Developer",
            "Lead",
            "Officer",
            "Coordinator",
            "Administrator",
            "Intern",
            "VP",
            "President",
        ]
        for line in lines:
            if len(line) > 60:
                continue  # Skip overly long lines (usually description text)
            for suffix in en_position_suffixes:
                match = re.search(rf"([A-Za-z\s\-]{{1,25}}{suffix})\b", line, re.IGNORECASE)
                if match:
                    pos = match.group(1).strip()
                    # 过滤明显不是职位名称的匹配结果（如包含动作动词）
                    filter_pos_verbs = ["responsible", "participated", "completed", "developed", "designed"]
                    if not any(v in pos.lower() for v in filter_pos_verbs) and len(pos) > 3:
                        positions.append(pos)
    else:
        # 中文简历：策略 1，匹配“职位/岗位：XXX”形式
        position_label_matches = re.findall(r"(?:职位|岗位|职务|职称|担任)\s*[:：]\s*([\u4e00-\u9fa5a-zA-Z]{2,15})", text)
        positions = list(position_label_matches)

        # 中文简历：策略 2，从工作经历段落中抽取“公司名 + 职位”组合
        for line in lines:
            pos_match = re.search(r"(?:有限公司|集团|银行)\s+([\u4e00-\u9fa5]{2,8}(?:工程师|经理|总监|主管|专员|设计师|顾问|助理|架构师|分析师|运营|产品))", line)
            if pos_match:
                positions.append(pos_match.group(1))

        # 中文简历：策略 3，在独立短行中匹配职位关键词，避免误命中描述文本
        position_suffixes = ["工程师", "经理", "总监", "主管", "专员", "设计师", "顾问", "助理", "架构师", "分析师", "开发者", "负责人"]
        for line in lines:
            if len(line) > 20:
                continue  # Skip overly long lines
            for suffix in position_suffixes:
                match = re.search(rf"([\u4e00-\u9fa5]{{1,6}}{suffix})", line)
                if match:
                    pos = match.group(1)
                    if not any(v in pos for v in ["负责", "参与", "完成", "开发了", "设计了"]):
                        positions.append(pos)

    if positions:
        # 在保序前提下执行去重
        seen_pos = set()
        unique_positions = []
        for p in positions:
            if p not in seen_pos:
                seen_pos.add(p)
                unique_positions.append(p)
        resume["position_name_tks"] = unique_positions

    # --- 提取工作年限 ---
    if _is_english(lang):
        # 英文简历：匹配 “5 years experience” / “5+ years of experience” 等形式
        work_exp_match = re.search(r"(\d+)\+?\s*years?\s*(?:of\s*)?(?:experience|work)", text, re.IGNORECASE)
        if work_exp_match:
            resume["work_exp_flt"] = float(work_exp_match.group(1))
    else:
        # 中文简历：按中文字段规则执行匹配。
        work_exp_match = re.search(r"(\d+)\s*年.*?经验", text)
        if work_exp_match:
            resume["work_exp_flt"] = float(work_exp_match.group(1))

    # --- 提取毕业年份 ---
    if _is_english(lang):
        # 英文简历：按英文字段规则执行匹配。
        grad_match = re.search(r"(?:Graduat(?:ed|ion)|Class\s*of)\s*[:：]?\s*((?:19|20)\d{2})", text, re.IGNORECASE)
        if grad_match:
            resume["edu_end_int"] = int(grad_match.group(1))
    else:
        # 中文简历：按中文字段规则执行匹配。
        grad_match = re.search(r"((?:19|20)\d{2})\s*年.*?毕业", text)
        if grad_match:
            resume["edu_end_int"] = int(grad_match.group(1))

    if "name_kwd" not in resume:
        resume["name_kwd"] = "Unknown" if _is_english(lang) else "未知"

    return resume


# ==================== Phase 4: Post-processing Pipeline ====================


def _postprocess_resume(resume: dict, lines: list[str], lang: str = "Chinese") -> dict:
    """
    对简历结构结果做清洗、补全、去重与字段修正。
    """
    _en = _is_english(lang)
    full_text = "\n".join(lines) if lines else ""
    # Normalize full text for comparison (ref: SmartResume _validate_fields_in_text)
    norm_full_text = _normalize_for_comparison(full_text)

    # --- Phase 1: Source text validation (prune hallucinations, ref: SmartResume _validate_fields_in_text) ---
    # Name validation: clear if not found in source text (SmartResume strategy: discard hallucinated fields)
    _unknown_names = ("未知", "Unknown")
    if resume.get("name_kwd") and resume["name_kwd"] not in _unknown_names:
        norm_name = _normalize_for_comparison(resume["name_kwd"])
        if norm_full_text and norm_name and norm_name not in norm_full_text:
            logger.warning(f"Name '{resume['name_kwd']}' not found in source text, classified as LLM hallucination, cleared")
            resume["name_kwd"] = ""

    # Validate company names (strict matching: full name must appear in source text, no longer using loose 4-char prefix matching)
    if resume.get("corp_nm_tks") and norm_full_text:
        verified_companies = []
        for company in resume["corp_nm_tks"]:
            norm_company = _normalize_for_comparison(company)
            if norm_company and norm_company in norm_full_text:
                verified_companies.append(company)
            else:
                logger.debug(f"Company '{company}' not found in source text, filtered out")
        # Update even if all filtered out (SmartResume strategy: prefer missing over wrong)
        resume["corp_nm_tks"] = verified_companies
        if verified_companies:
            resume["corporation_name_tks"] = verified_companies[0]
        else:
            resume["corporation_name_tks"] = ""

    # Validate school names (ref: SmartResume _validate_fields_in_text)
    if resume.get("school_name_tks") and norm_full_text:
        verified_schools = []
        for school in resume["school_name_tks"]:
            norm_school = _normalize_for_comparison(school)
            if norm_school and norm_school in norm_full_text:
                verified_schools.append(school)
            else:
                logger.debug(f"School '{school}' not found in source text, filtered out")
        resume["school_name_tks"] = verified_schools
        if verified_schools:
            if resume.get("first_school_name_tks"):
                # Ensure first_school is also in the verified list
                if resume["first_school_name_tks"] not in verified_schools:
                    resume["first_school_name_tks"] = verified_schools[-1]
        else:
            resume["first_school_name_tks"] = ""

    # Validate position names
    if resume.get("position_name_tks") and norm_full_text:
        verified_positions = []
        for pos in resume["position_name_tks"]:
            norm_pos = _normalize_for_comparison(pos)
            if norm_pos and norm_pos in norm_full_text:
                verified_positions.append(pos)
        if verified_positions:
            resume["position_name_tks"] = verified_positions

    # --- Phase 2: Domain normalization ---
    # Standardize date format
    if resume.get("birth_dt"):
        resume["birth_dt"] = re.sub(r"[年月]", "-", str(resume["birth_dt"])).rstrip("-")

    # Clean non-digit characters from phone number (keep + sign)
    if resume.get("phone_kwd"):
        phone = re.sub(r"[^\d+]", "", str(resume["phone_kwd"]))
        if phone:
            resume["phone_kwd"] = phone

    # Standardize gender (output format determined by language parameter)
    if resume.get("gender_kwd"):
        gender = str(resume["gender_kwd"]).strip()
        if gender in ("male", "Male", "M", "m", "男"):
            resume["gender_kwd"] = "Male" if _en else "男"
        elif gender in ("female", "Female", "F", "f", "女"):
            resume["gender_kwd"] = "Female" if _en else "女"

    # --- Phase 3: Contextual deduplication ---
    for list_field in ["corp_nm_tks", "school_name_tks", "major_tks", "position_name_tks", "skill_tks"]:
        if isinstance(resume.get(list_field), list):
            # Order-preserving deduplication
            seen = set()
            deduped = []
            for item in resume[list_field]:
                item_str = str(item).strip()
                if item_str and item_str not in seen:
                    seen.add(item_str)
                    deduped.append(item_str)
            resume[list_field] = deduped
    # --- Phase 3.4: work_desc_tks dedup by company name + time period ---
    # LLM often extracts the same company's content twice: once from the "Work Experience"
    # section and once from the "Project Experience" section, producing entries like
    # These have different descriptions (daily work vs project details), so content-based
    # Jaccard dedup cannot catch them. Instead, we detect duplicate companies by checking
    # if one company name is a substring of another AND their time periods overlap.
    # This also fixes the inflated work_exp_flt (e.g. 25.5 years instead of ~14).
    work_descs = resume.get("work_desc_tks", [])
    if len(work_descs) > 1:
        corp_names = resume.get("corp_nm_tks", [])
        work_details = resume.get("_work_exp_details", [])
        positions = resume.get("position_name_tks", [])
        kept_indices = []
        for i in range(len(work_descs)):
            is_dup = False
            corp_i = _normalize_for_comparison(corp_names[i]) if i < len(corp_names) else ""
            detail_i = work_details[i] if i < len(work_details) else {}
            start_i = detail_i.get("start_date", "")
            end_i = detail_i.get("end_date", "")
            # Parse dates for entry i once (reused across inner loop)
            dt_start_i = _parse_date_str(start_i) if start_i else None
            dt_end_i = _parse_date_str(end_i) if end_i else None
            for j in kept_indices:
                # Strategy A: company name substring + time period overlap
                corp_j = _normalize_for_comparison(corp_names[j]) if j < len(corp_names) else ""
                if corp_i and corp_j:
                    shorter_c, longer_c = (corp_i, corp_j) if len(corp_i) <= len(corp_j) else (corp_j, corp_i)
                    if shorter_c in longer_c:
                        # Check time period overlap using parsed dates
                        # Two intervals [s1,e1] and [s2,e2] overlap iff s1 <= e2 and s2 <= e1
                        # Use <= because resume dates are month-granularity (e.g. "2018.03" means "sometime in March 2018")
                        detail_j = work_details[j] if j < len(work_details) else {}
                        start_j = detail_j.get("start_date", "")
                        end_j = detail_j.get("end_date", "")
                        dt_start_j = _parse_date_str(start_j) if start_j else None
                        dt_end_j = _parse_date_str(end_j) if end_j else None
                        # Need at least one valid date on each side to compare
                        if dt_start_i and dt_start_j:
                            # Use far-future as default end if missing
                            eff_end_i = dt_end_i or datetime.datetime(2099, 12, 1)
                            eff_end_j = dt_end_j or datetime.datetime(2099, 12, 1)
                            if dt_start_i <= eff_end_j and dt_start_j <= eff_end_i:
                                is_dup = True
                                break
                        elif (start_i and start_j and start_i == start_j) or (end_i and end_j and end_i == end_j):
                            # Fallback: exact string match if date parsing fails
                            is_dup = True
                            break
                # Strategy B: content-based Jaccard similarity (fallback)
                norm_i = _normalize_for_comparison(work_descs[i])
                norm_j = _normalize_for_comparison(work_descs[j])
                shorter, longer = (norm_i, norm_j) if len(norm_i) <= len(norm_j) else (norm_j, norm_i)
                if shorter and longer and shorter in longer:
                    is_dup = True
                    break
                jac = _shingling_jaccard(work_descs[i], work_descs[j], n=5)
                if jac > 0.5:
                    is_dup = True
                    break
            if is_dup:
                dup_corp = corp_names[i] if i < len(corp_names) else f"#{i + 1}"
                logger.debug(f"Work desc internal duplicate removed: {dup_corp}")
            else:
                kept_indices.append(i)
        # Only update when entries were actually removed
        if len(kept_indices) < len(work_descs):
            resume["work_desc_tks"] = [work_descs[i] for i in kept_indices]
            if corp_names:
                resume["corp_nm_tks"] = [corp_names[i] for i in kept_indices if i < len(corp_names)]
            if work_details:
                resume["_work_exp_details"] = [work_details[i] for i in kept_indices if i < len(work_details)]
            if positions:
                resume["position_name_tks"] = [positions[i] for i in kept_indices if i < len(positions)]
            # Recalculate work years based on deduplicated entries
            new_details = resume.get("_work_exp_details", [])
            if new_details:
                recalc_years = sum(d.get("years", 0) for d in new_details)
                recalc_years = round(recalc_years, 1)
                if recalc_years > 0:
                    resume["work_exp_flt"] = recalc_years
                    logger.info(
                        f"Work years recalculated: {recalc_years} yrs (before dedup: {_calculate_work_years([{'start_date': d.get('start_date', ''), 'end_date': d.get('end_date', '')} for d in work_details])} yrs)"
                    )
            new_corps = resume.get("corp_nm_tks", [])
            if new_corps:
                resume["corporation_name_tks"] = new_corps[0]

    # --- Phase 3.5: Merge project_desc_tks into work_desc_tks ---
    # Instead of complex cross-dedup, we simply merge unique project descriptions into
    # work_desc_tks and clear project_desc_tks. This avoids the problem where LLM extracts
    # the same content into both fields with slightly different wording.
    # After merge, project_desc_tks is emptied so _build_chunk_document won't generate
    # duplicate chunks. Project names are preserved in project_tks for reference.
    work_descs = resume.get("work_desc_tks", [])
    project_descs = resume.get("project_desc_tks", [])
    # Save pre-merge project descriptions for debugging
    resume["_raw_project_descs"] = list(project_descs) if project_descs else []
    if project_descs:
        project_names = resume.get("project_tks", [])
        merged_count = 0
        skipped_count = 0
        for i, proj_desc in enumerate(project_descs):
            norm_proj = _normalize_for_comparison(proj_desc)
            if not norm_proj:
                continue
            # Check if this project desc already exists in work_descs (exact or near-duplicate)
            already_exists = False
            for wd in work_descs:
                norm_wd = _normalize_for_comparison(wd)
                if not norm_wd:
                    continue
                # Substring containment check
                shorter, longer = (norm_proj, norm_wd) if len(norm_proj) <= len(norm_wd) else (norm_wd, norm_proj)
                if shorter in longer:
                    already_exists = True
                    break
                # Jaccard similarity check
                if _shingling_jaccard(proj_desc, wd, n=5) > 0.5:
                    already_exists = True
                    break
            if already_exists:
                skipped_count += 1
                proj_name = project_names[i] if i < len(project_names) else f"#{i + 1}"
                logger.debug(f"Project desc already in work_desc, skipped: {proj_name}")
            else:
                # Append to work_desc_tks with project name prefix for context
                proj_name = project_names[i] if i < len(project_names) else ""
                if proj_name:
                    proj_desc_with_prefix = f"[{proj_name}] {proj_desc}"
                else:
                    proj_desc_with_prefix = proj_desc
                work_descs.append(proj_desc_with_prefix)
                merged_count += 1
        resume["work_desc_tks"] = work_descs
        # Clear project_desc_tks — all content is now in work_desc_tks
        resume["project_desc_tks"] = []
        logger.info(f"Merged project descs into work_desc_tks: {merged_count} merged, {skipped_count} skipped (duplicate)")
    # --- 阶段四：字段补全 ---
    required_fields = [
        "name_kwd",
        "gender_kwd",
        "phone_kwd",
        "email_tks",
        "position_name_tks",
        "school_name_tks",
        "major_tks",
    ]
    for field in required_fields:
        if field not in resume:
            if field.endswith("_tks"):
                resume[field] = []
            elif field.endswith("_int") or field.endswith("_flt"):
                resume[field] = 0
            else:
                resume[field] = ""

    # 清理内部标记字段（阶段一通常已处理，这里作为安全兜底）
    resume.pop("_name_confidence", None)

    return resume


# ==================== 流程编排与 Chunk 构建 ====================


def parse_resume(filename: str, binary: bytes, tenant_id, lang: str = "Chinese") -> tuple[dict, list[str], list[dict]]:
    """
    串联文本抽取、结构化抽取与后处理，得到完整简历对象。
    """
    # 阶段一：文本抽取
    indexed_text, lines, line_positions = extract_text(filename, binary)
    if not indexed_text or not lines:
        logger.warning(f"Text extraction returned empty: {filename}")
        default_name = "Unknown" if _is_english(lang) else "未知"
        return {"name_kwd": default_name}, [], []

    # 阶段二：并行 LLM 结构化抽取
    resume = parse_with_llm(indexed_text, lines, tenant_id, lang)

    # 阶段三：当 LLM 失败时回退到正则解析
    if not resume:
        logger.info(f"LLM parsing failed, falling back to regex parsing: {filename}")
        plain_text = "\n".join(lines)
        resume = parse_with_regex(plain_text, lang)

    # 阶段四：后处理流水线
    resume = _postprocess_resume(resume, lines, lang)

    return resume, lines, line_positions


def _build_chunk_document(filename: str, resume: dict, lang: str = "Chinese") -> list[dict]:
    """
    把结构化简历转换成适合检索的字段级 chunk 文档。
    """
    chunks = []
    # 根据语言参数选择对应版本的字段映射表
    field_map = get_field_map(lang)
    doc = {
        "docnm_kwd": filename,
        "title_tks": rag_tokenizer.tokenize(re.sub(r"\.[a-zA-Z]+$", "", filename)),
    }
    doc["title_sm_tks"] = rag_tokenizer.fine_grained_tokenize(doc["title_tks"])

    # 提取关键身份字段，并冗余写入到每个 chunk 中
    # 这些字段虽短但信息密度高，检索命中后可立即识别候选人
    _IDENTITY_FIELDS = ("name_kwd", "phone_kwd", "email_tks", "gender_kwd", "highest_degree_kwd", "work_exp_flt")
    identity_meta = {}
    for ik in _IDENTITY_FIELDS:
        iv = resume.get(ik)
        if not iv:
            continue
        if ik.endswith("_tks"):
            identity_meta[ik] = rag_tokenizer.tokenize(" ".join(iv) if isinstance(iv, list) else str(iv))
        elif ik.endswith("_kwd"):
            identity_meta[ik] = iv if isinstance(iv, list) else str(iv)
        elif ik.endswith("_flt"):
            try:
                identity_meta[ik] = float(iv)
            except (ValueError, TypeError):
                pass
        else:
            identity_meta[ik] = str(iv)

    # 构建简历摘要文本，并追加到每个 chunk 内容中，以提升语义检索召回
    summary_parts = []
    _en = _is_english(lang)
    if resume.get("name_kwd"):
        summary_parts.append(f"{'Name' if _en else '姓名'}:{resume['name_kwd']}")
    if resume.get("phone_kwd"):
        summary_parts.append(f"{'Phone' if _en else '电话'}:{resume['phone_kwd']}")
    if resume.get("corporation_name_tks"):
        corp = resume["corporation_name_tks"]
        summary_parts.append(f"{'Company' if _en else '公司'}:{corp if isinstance(corp, str) else ' '.join(corp)}")
    if resume.get("highest_degree_kwd"):
        summary_parts.append(f"{'Degree' if _en else '学历'}:{resume['highest_degree_kwd']}")
    if resume.get("work_exp_flt"):
        if _en:
            summary_parts.append(f"Experience:{resume['work_exp_flt']}yrs")
        else:
            summary_parts.append(f"经验:{resume['work_exp_flt']}年")
    resume_summary = " | ".join(summary_parts) if summary_parts else ""

    # 列出需要按元素拆分的字段（每段经历/项目单独成 chunk，避免合并后过大）
    _SPLIT_LIST_FIELDS = {"work_desc_tks", "project_desc_tks"}

    # 基础信息字段集合：这些字段应合并为一个 chunk，避免姓名、电话、邮箱等被拆散
    _BASIC_INFO_FIELDS = {
        "name_kwd",
        "name_pinyin_kwd",
        "gender_kwd",
        "age_int",
        "phone_kwd",
        "email_tks",
        "birth_dt",
        "work_exp_flt",
        "position_name_tks",
        "expect_city_names_tks",
        "expect_position_name_tks",
    }

    # 教育字段集合：学历、院校、专业、标签等应合并为一个 chunk
    _EDUCATION_FIELDS = {
        "first_school_name_tks",
        "first_degree_kwd",
        "highest_degree_kwd",
        "first_major_tks",
        "edu_first_fea_kwd",
        "degree_kwd",
        "major_tks",
        "school_name_tks",
        "sch_rank_kwd",
        "edu_fea_kwd",
        "edu_end_int",
    }

    # 技能与证书字段集合：技能、语言、证书都较短，适合合并为一个 chunk
    _SKILL_CERT_FIELDS = {
        "skill_tks",
        "language_tks",
        "certificate_tks",
    }

    # 工作概览字段集合：公司列表、行业、最近公司等合并为一个 chunk
    _WORK_OVERVIEW_FIELDS = {
        "corporation_name_tks",
        "corp_nm_tks",
        "industry_name_tks",
    }

    # 所有合并分组，以 (field_set, group_title) 元组列表表示
    _MERGE_GROUPS = [
        (_BASIC_INFO_FIELDS, "Basic Info" if _en else "基本信息"),
        (_EDUCATION_FIELDS, "Education" if _en else "教育背景"),
        (_SKILL_CERT_FIELDS, "Skills & Certificates" if _en else "技能与证书"),
        (_WORK_OVERVIEW_FIELDS, "Work Overview" if _en else "工作概况"),
    ]

    # 收集所有需要合并处理的字段，后续逐字段遍历时跳过它们
    _ALL_MERGED_FIELDS = set()
    for fields_set, _ in _MERGE_GROUPS:
        _ALL_MERGED_FIELDS.update(fields_set)

    # 按分组执行字段合并，每个分组生成一个 chunk
    for fields_set, group_title in _MERGE_GROUPS:
        group_parts = []
        group_field_values = {}  # Store structured values for each field, to be written into chunk
        for field_key in field_map:
            if field_key not in fields_set:
                continue
            value = resume.get(field_key)
            if not value:
                continue
            field_desc = field_map[field_key]
            if isinstance(value, list):
                text_value = " ".join(str(v) for v in value if v)
            else:
                text_value = str(value)
            if not text_value.strip():
                continue
            group_parts.append(f"{field_desc}: {text_value}")
            group_field_values[field_key] = value

        if not group_parts:
            continue

        content = f"{group_title}\n" + "\n".join(group_parts)
        if resume_summary:
            content += f"\n[{resume_summary}]"
        chunk = {
            "content_with_weight": content,
            "content_ltks": rag_tokenizer.tokenize(content),
            "content_sm_ltks": rag_tokenizer.fine_grained_tokenize(rag_tokenizer.tokenize(content)),
        }
        chunk.update(doc)
        # 冗余写入身份识别字段
        for mk, mv in identity_meta.items():
            chunk[mk] = mv
        # 将每个字段的结构化值写入 chunk，便于结构化检索
        for fk, fv in group_field_values.items():
            if fk.endswith("_tks"):
                text_val = " ".join(str(v) for v in fv) if isinstance(fv, list) else str(fv)
                chunk[fk] = rag_tokenizer.tokenize(text_val)
            elif fk.endswith("_kwd"):
                chunk[fk] = fv if isinstance(fv, list) else str(fv)
            elif fk.endswith("_int"):
                try:
                    chunk[fk] = int(fv)
                except (ValueError, TypeError):
                    pass
            elif fk.endswith("_flt"):
                try:
                    chunk[fk] = float(fv)
                except (ValueError, TypeError):
                    pass
            else:
                chunk[fk] = str(fv)
        chunks.append(chunk)

    # 遍历字段映射，为每个未合并且有值的字段生成 chunk
    for field_key, field_desc in field_map.items():
        # 跳过已在合并分组中处理过的字段
        if field_key in _ALL_MERGED_FIELDS:
            continue
        value = resume.get(field_key)
        if not value:
            continue

        # 对于工作/项目描述这类长文本列表，按元素拆成多个 chunk
        if field_key in _SPLIT_LIST_FIELDS and isinstance(value, list):
            # 获取公司名称列表，为每段工作描述补充上下文
            corp_list = resume.get("corp_nm_tks", []) if field_key == "work_desc_tks" else []
            project_list = resume.get("project_tks", []) if field_key == "project_desc_tks" else []
            # 获取每段工作经历的详细信息（时间区间、年限）
            work_details = resume.get("_work_exp_details", []) if field_key == "work_desc_tks" else []

            for idx, item in enumerate(value):
                item_text = str(item).strip()
                if not item_text:
                    continue

                # 给每段描述补充公司名/项目名前缀，增强上下文
                if field_key == "work_desc_tks" and idx < len(work_details):
                    # 使用详细信息构造前缀，包括公司、时间范围和年限
                    detail = work_details[idx]
                    company = detail.get("company", "")
                    start_d = detail.get("start_date", "")
                    end_d = detail.get("end_date", "")
                    years = detail.get("years", 0)
                    # 构造时间范围文本
                    time_parts = []
                    if start_d:
                        time_range = f"{start_d}-{end_d}" if end_d else str(start_d)
                        time_parts.append(time_range)
                    if years > 0:
                        time_parts.append(f"{years}{'yrs' if _en else '年'}")
                    time_text = " ".join(time_parts)
                    if company and time_text:
                        content_prefix = f"{field_desc}（{company} {time_text}）"
                    elif company:
                        content_prefix = f"{field_desc}（{company}）"
                    else:
                        content_prefix = f"{field_desc}（{'#' if _en else '第'}{idx + 1}{'' if _en else '段'}）"
                elif field_key == "work_desc_tks" and idx < len(corp_list):
                    content_prefix = f"{field_desc}（{corp_list[idx]}）"
                elif field_key == "project_desc_tks" and idx < len(project_list):
                    content_prefix = f"{field_desc}（{project_list[idx]}）"
                else:
                    content_prefix = f"{field_desc}（{'#' if _en else '第'}{idx + 1}{'' if _en else '段'}）"

                if resume_summary:
                    content = f"{content_prefix}: {item_text}\n[{resume_summary}]"
                else:
                    content = f"{content_prefix}: {item_text}"

                chunk = {
                    "content_with_weight": content,
                    "content_ltks": rag_tokenizer.tokenize(content),
                    "content_sm_ltks": rag_tokenizer.fine_grained_tokenize(rag_tokenizer.tokenize(content)),
                }
                chunk.update(doc)

                # 冗余写入身份识别字段
                for mk, mv in identity_meta.items():
                    if mk != field_key:
                        chunk[mk] = mv

                # Tokenization result for current segment
                chunk[field_key] = rag_tokenizer.tokenize(item_text)
                chunks.append(chunk)
            continue

        # Merge list values into text
        if isinstance(value, list):
            text_value = " ".join(str(v) for v in value if v)
        else:
            text_value = str(value)

        if not text_value.strip():
            continue

        # Build chunk content: "field_desc: field_value", append summary for semantic association
        if resume_summary and field_key not in ("name_kwd", "phone_kwd"):
            content = f"{field_desc}: {text_value}\n[{resume_summary}]"
        else:
            content = f"{field_desc}: {text_value}"

        chunk = {
            "content_with_weight": content,
            "content_ltks": rag_tokenizer.tokenize(content),
            "content_sm_ltks": rag_tokenizer.fine_grained_tokenize(rag_tokenizer.tokenize(content)),
        }
        chunk.update(doc)

        # 冗余写入身份字段，但不覆盖当前字段自身的值
        for mk, mv in identity_meta.items():
            if mk != field_key:
                chunk[mk] = mv

        # 将简历字段值写入 chunk 对应字段，便于结构化检索
        if field_key.endswith("_tks"):
            chunk[field_key] = rag_tokenizer.tokenize(text_value)
        elif field_key.endswith("_kwd"):
            if isinstance(value, list):
                chunk[field_key] = value
            else:
                chunk[field_key] = text_value
        elif field_key.endswith("_int"):
            try:
                chunk[field_key] = int(value)
            except (ValueError, TypeError):
                pass
        elif field_key.endswith("_flt"):
            try:
                chunk[field_key] = float(value)
            except (ValueError, TypeError):
                pass
        else:
            chunk[field_key] = text_value

        chunks.append(chunk)

    # 如果最终未生成任何 chunk，也至少创建一个包含姓名的 chunk
    if not chunks:
        name = resume.get("name_kwd", "Unknown" if _en else "未知")
        content = f"{'Name' if _en else '姓名'}: {name}"
        chunk = {
            "content_with_weight": content,
            "content_ltks": rag_tokenizer.tokenize(content),
            "content_sm_ltks": rag_tokenizer.fine_grained_tokenize(rag_tokenizer.tokenize(content)),
        }
        chunk.update(doc)
        chunks.append(chunk)

    # 为每个 chunk 写入坐标信息（position_int、page_num_int、top_int）
    #
    # 简历 chunk 按语义字段拆分（基础信息、教育、工作描述等），
    # 而不是按 PDF 物理区域拆分；字段值可能散落在页面的多个位置，
    # 若靠文本反查坐标会导致排序混乱。
    #
    # 因此这里按 chunk 生成顺序（即语义逻辑顺序）递增分配伪坐标，
    # 从而保证展示顺序为：基础信息 -> 教育 -> 技能/证书 -> 工作概览 -> 工作描述 -> 项目描述……
    #
    # add_positions 的输入格式为：[(page, left, right, top, bottom), ...]
    #   - page starts from 0, function internally stores +1
    #   - task_executor sorts by page_num_int and top_int (page first, then Y coordinate)
    from rag.nlp import add_positions

    for i, ck in enumerate(chunks):
        # 所有 chunk 都放在 page=0 上，top 随索引递增，以保证逻辑顺序
        add_positions(ck, [[0, 0, 0, i, i]])

    return chunks


def _blackout_text_regions(image: "np.ndarray", meta_blocks: list[dict], page_idx: int, pdf_to_img_scale: float) -> "np.ndarray":
    """
    在页面图像上遮挡已识别文本区域，避免 OCR 重复识别。
    """
    import cv2

    blacked = image.copy()
    page_blocks = [b for b in meta_blocks if b.get("page") == page_idx]
    # 在每个元数据文本块上绘制实心黑色矩形进行遮挡
    padding = 2  # Extra pixels to ensure full coverage
    for b in page_blocks:
        x0 = int(b["x0"] * pdf_to_img_scale) - padding
        y0 = int(b["top"] * pdf_to_img_scale) - padding
        x1 = int(b["x1"] * pdf_to_img_scale) + padding
        y1 = int(b["bottom"] * pdf_to_img_scale) + padding
        # 将坐标限制在图像边界之内
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(blacked.shape[1], x1)
        y1 = min(blacked.shape[0], y1)
        cv2.rectangle(blacked, (x0, y0), (x1, y1), (0, 0, 0), -1)
    return blacked


def chunk(filename, binary, tenant_id, from_page=0, to_page=MAXIMUM_PAGE_NUMBER, lang="Chinese", callback=None, **kwargs):
    """
    作为简历策略入口，输出可直接入库的简历 chunk。
    """
    if callback is None:

        def callback(prog, msg):
            """
            提供默认空回调，兼容未传入回调函数的调用场景。
            """
            return None

    if settings.DOC_ENGINE.lower() != "elasticsearch":
        raise Exception("Resume is supported only with Elasticsearch.")

    try:
        callback(0.1, "Starting resume parsing...")
        rag_tokenizer.tokenizer.set_language(lang)

        # 解析简历内容
        resume, lines, line_positions = parse_resume(filename, binary, tenant_id, lang)
        callback(0.6, "Resume structured extraction complete")

        # 构建文档 chunk，并补齐坐标信息
        chunks = _build_chunk_document(filename, resume, lang)
        callback(0.9, f"Document chunk construction complete, {len(chunks)} chunks total")

        callback(1.0, "Resume parsing complete")
        return chunks

    except Exception as e:
        logger.exception(f"Resume parsing exception: {filename}")
        callback(-1, f"Resume parsing failed: {str(e)}")
        return []


def _resort_page_with_layout(page_blocks: list[dict], layout_regions: list[dict]) -> list[dict]:
    """
    结合版面区域对单页文本块重新排序。
    """
    if not page_blocks:
        return []

    if not layout_regions:
        return sorted(
            page_blocks,
            key=lambda b: (
                (b.get("top", 0) + b.get("bottom", 0)) / 2,
                (b.get("x0", 0) + b.get("x1", 0)) / 2,
            ),
        )

    type_groups: dict[str, list] = {}
    for lt in layout_regions:
        tp = lt.get("type", "")
        type_groups.setdefault(tp, []).append(lt)
    entries = []
    for tp, group in type_groups.items():
        for idx, lt in enumerate(group):
            key = f"{tp}-{idx}"
            x0, x1 = lt.get("x0", 0), lt.get("x1", 0)
            top, bottom = lt.get("top", 0), lt.get("bottom", 0)
            entries.append(
                {
                    "key": key,
                    "type": tp,
                    "x0": x0,
                    "top": top,
                    "x1": x1,
                    "bottom": bottom,
                    "cy": (top + bottom) / 2,
                    "cx": (x0 + x1) / 2,
                }
            )

    for b in page_blocks:
        if b.get("layoutno"):
            continue
        b_cx = (b.get("x0", 0) + b.get("x1", 0)) / 2
        b_cy = (b.get("top", 0) + b.get("bottom", 0)) / 2
        for entry in entries:
            if entry["x0"] <= b_cx <= entry["x1"] and entry["top"] <= b_cy <= entry["bottom"]:
                b["layoutno"] = entry["key"]
                b["layout_type"] = entry["type"]
                break

    for entry in entries:
        layout_key = entry["key"]
        layout_area = (entry["x1"] - entry["x0"]) * (entry["bottom"] - entry["top"])
        if layout_area <= 0:
            continue
        layout_blocks = [b for b in page_blocks if b.get("layoutno") == layout_key]
        if not layout_blocks:
            continue
        text_total_area = sum((b.get("x1", 0) - b.get("x0", 0)) * (b.get("bottom", 0) - b.get("top", 0)) for b in layout_blocks)
        if text_total_area / layout_area < 0.075:
            for b in layout_blocks:
                b["layoutno"] = ""
                b["layout_type"] = ""

    entry_map = {e["key"]: e for e in entries}
    for b in page_blocks:
        b_cx = (b.get("x0", 0) + b.get("x1", 0)) / 2
        b_cy = (b.get("top", 0) + b.get("bottom", 0)) / 2
        b["_x_center"] = b_cx
        b["_y_center"] = b_cy
        layoutno = b.get("layoutno", "")
        if layoutno and layoutno in entry_map:
            b["_lx_center"] = entry_map[layoutno]["cx"]
            b["_ly_center"] = entry_map[layoutno]["cy"]
        else:
            b["_lx_center"] = b_cx
            b["_ly_center"] = b_cy

    active_keys = {b.get("layoutno") for b in page_blocks if b.get("layoutno")}
    active_entries = [e for e in entries if e["key"] in active_keys]

    for b in page_blocks:
        if b.get("layoutno"):
            continue
        if not active_entries:
            continue
        b_cx, b_cy = b["_x_center"], b["_y_center"]
        min_dist = float("inf")
        best_cx, best_cy = b_cx, b_cy
        for ae in active_entries:
            lx1, ly1, lx2, ly2 = ae["x0"], ae["top"], ae["x1"], ae["bottom"]
            if b_cy < ly1:
                dy = ly1 - b_cy
            elif b_cy > ly2:
                dy = b_cy - ly2
            else:
                dy = 0
            if b_cx < lx1:
                dx = lx1 - b_cx
            elif b_cx > lx2:
                dx = b_cx - lx2
            else:
                dx = 0
            dist = (dx**2 + dy**2) ** 0.5
            if dist < min_dist:
                min_dist = dist
                best_cx, best_cy = ae["cx"], ae["cy"]
        b["_lx_center"] = best_cx
        b["_ly_center"] = best_cy

    sorted_blocks = sorted(
        page_blocks,
        key=lambda b: (
            b.get("_ly_center", 0),
            b.get("_lx_center", 0),
            b.get("_y_center", 0),
            b.get("_x_center", 0),
        ),
    )

    for b in sorted_blocks:
        b.pop("_ly_center", None)
        b.pop("_lx_center", None)
        b.pop("_y_center", None)
        b.pop("_x_center", None)

    return sorted_blocks


def _layout_detect_reorder(blocks: list[dict], binary: bytes) -> list[dict]:
    """
    利用版面检测结果对整份简历块列表进行重排。
    """
    if not blocks:
        return blocks

    recognizer = _get_layout_recognizer()
    if recognizer is None:
        logger.info("Layout detector unavailable, falling back to heuristic sorting")
        return _layout_aware_reorder(blocks)

    try:
        import pdfplumber

        pages_blocks: dict[int, list[dict]] = {}
        for b in blocks:
            pg = b.get("page", 0)
            pages_blocks.setdefault(pg, []).append(b)

        page_indices = sorted(pages_blocks.keys())
        image_list = []
        ocr_res_per_page = []

        with pdfplumber.open(BytesIO(binary)) as pdf:
            for pg in page_indices:
                if pg >= len(pdf.pages):
                    continue
                page = pdf.pages[pg]
                pil_img = page.to_image(resolution=72 * 3).annotated
                image_list.append(pil_img)

                page_bxs = []
                for b in pages_blocks[pg]:
                    page_bxs.append(
                        {
                            "x0": float(b["x0"]),
                            "top": float(b["top"]),
                            "x1": float(b["x1"]),
                            "bottom": float(b["bottom"]),
                            "text": b["text"],
                            "page": pg,
                        }
                    )
                ocr_res_per_page.append(page_bxs)

        if not image_list:
            return _layout_aware_reorder(blocks)

        tagged_blocks, page_layouts = recognizer(image_list, ocr_res_per_page, scale_factor=3, thr=0.2, drop=False)

        if not tagged_blocks:
            logger.warning("Layout detector unavailable, falling back to heuristic sorting")
            return _layout_aware_reorder(blocks)

        tagged_per_page: dict[int, list[dict]] = {}
        for b in tagged_blocks:
            pg = b.get("page", 0)
            tagged_per_page.setdefault(pg, []).append(b)

        sorted_all = []
        total_layout_count = 0
        for pn, pg in enumerate(page_indices):
            page_bxs = tagged_per_page.get(pg, [])
            lts = page_layouts[pn] if pn < len(page_layouts) else []
            total_layout_count += len(lts)
            sorted_page = _resort_page_with_layout(page_bxs, lts)
            sorted_all.extend(sorted_page)

        for b in sorted_all:
            if "page" not in b:
                b["page"] = 0

        logger.info(f"YOLOv10 detector completed， {len(sorted_all)} total chunks，checked {total_layout_count} layout")
        return sorted_all

    except Exception as e:
        logger.warning(f"Layout detector unavailable, falling back to heuristic sorting: {e}")
        return _layout_aware_reorder(blocks)


def _text_shingles(text: str, n: int = 5) -> set[tuple[int, ...]]:
    """
    把文本切成 shingle 集合，供相似度计算使用。
    """
    if not text or _tiktoken_encoding is None:
        return set()
    tokens = _tiktoken_encoding.encode(text)
    if len(tokens) < n:
        # 文本过短时，直接将整段 token 序列视作一个 shingle
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _shingling_jaccard(text1: str, text2: str, n: int = 5) -> float:
    """
    计算两段文本的 shingling Jaccard 相似度。
    """
    s1 = _text_shingles(text1, n=n)
    s2 = _text_shingles(text2, n=n)
    union = s1 | s2
    if not union:
        return 1.0
    return len(s1 & s2) / len(union)
