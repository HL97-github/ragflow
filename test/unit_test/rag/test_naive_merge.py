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
模块概述：
本模块收集 `test/unit_test/rag/test_naive_merge.py` 的单元测试，围绕 `naive merge` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import re

import pytest

import rag.nlp as nlp
from rag.nlp import naive_merge, naive_merge_with_images

DEFAULT_DELIMITER = "\n!?。；！？"


@pytest.fixture(autouse=True)
def word_count_tokens(monkeypatch):
    """执行 `word 计数 token` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""

    def fake_num_tokens(s):
        """提供 `伪造 num token` 的测试替身逻辑，减少外部依赖干扰。"""
        s = re.sub(r"@@[0-9]+\t[^\t\n]*", "", s or "")
        return len(s.split())

    monkeypatch.setattr(nlp, "num_tokens_from_string", fake_num_tokens)
    return fake_num_tokens


def _tok(s):
    """执行 `tok` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return len(re.sub(r"@@[0-9]+\t[^\t\n]*", "", s or "").split())


def _nonempty(chunks):
    """执行 `nonempty` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return [c for c in chunks if c.strip()]


# --------------------------------------------------------------------------- #
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# --------------------------------------------------------------------------- #


@pytest.mark.p2
def test_oversized_section_is_split_at_sentence_boundaries():
    # 一次 chunk_token_num, '\n'.
    """验证 `测试 oversized section 是 切分 at sentence boundaries` 场景的行为与断言结果保持一致。"""
    sentence = " ".join(["word"] * 10)  # 10 token
    section = "\n".join([sentence] * 20)  # 200 token, 单个
    assert _tok(section) == 200

    chunks = _nonempty(naive_merge([section], chunk_token_num=50, delimiter=DEFAULT_DELIMITER))

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    assert len(chunks) > 1
    # 没有 分块 (一次 的).
    assert all(_tok(c) <= 50 + 10 for c in chunks)
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    assert "".join(chunks).count("word") == 200


@pytest.mark.p2
def test_small_sections_are_merged_not_oversplit():
    """验证 `测试 small sections 会 合并 不 oversplit` 场景的行为与断言结果保持一致。"""
    sentences = ["alpha beta gamma delta" for _ in range(8)]  # 4 token 每个
    chunks = _nonempty(naive_merge(sentences, chunk_token_num=50, delimiter=DEFAULT_DELIMITER))
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    assert len(chunks) == 1
    assert _tok(chunks[0]) == 32


@pytest.mark.p2
def test_default_delimiters_are_honored_without_backticks():
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    """验证 `测试 默认 delimiters 会 honored 不依赖 backticks` 场景的行为与断言结果保持一致。"""
    section = ("q " * 10).strip() + "?" + ("r " * 10).strip() + "!" + ("s " * 10).strip()
    chunks = _nonempty(naive_merge([section], chunk_token_num=12, delimiter=DEFAULT_DELIMITER))
    assert len(chunks) >= 2


@pytest.mark.p2
def test_empty_delimiter_falls_back_to_token_size_merge():
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    """验证 `测试 empty delimiter falls back 到 token size merge` 场景的行为与断言结果保持一致。"""
    sections = [f"sentence number {i} here" for i in range(30)]  # 4 token 每个
    chunks = _nonempty(naive_merge(sections, chunk_token_num=20, delimiter=""))
    assert len(chunks) >= 1
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    assert len(chunks) < len(sections)


@pytest.mark.p2
def test_overlap_prefix_is_counted_in_token_budget():
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    """验证 `测试 overlap prefix 是 counted 在 token budget` 场景的行为与断言结果保持一致。"""
    sentences = [" ".join(["w"] * 10) for _ in range(30)]
    chunks = _nonempty(naive_merge(sentences, chunk_token_num=50, delimiter=DEFAULT_DELIMITER, overlapped_percent=20))
    assert len(chunks) > 1
    # 每个 10-token chunk_token_num， 从而 一个
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    # (到 63). 一个 分词器。
    assert all(_tok(c) <= 50 + 2 for c in chunks)


# --------------------------------------------------------------------------- #
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# --------------------------------------------------------------------------- #


@pytest.mark.p2
def test_custom_delimiter_ignores_chunk_size():
    """验证 `测试 custom delimiter ignores 分块 size` 场景的行为与断言结果保持一致。"""
    text = "partA##partB##partC"
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 无论 的 分块 token num
    chunks = [c.strip() for c in naive_merge([text], chunk_token_num=1000, delimiter="\n。`##`")]
    assert chunks == ["partA", "partB", "partC"]


@pytest.mark.p2
def test_custom_delimiter_does_not_size_merge():
    """验证 `测试 custom delimiter 会 不 size merge` 场景的行为与断言结果保持一致。"""
    parts = [f"seg{i}" for i in range(5)]
    text = "##".join(parts)
    chunks = [c.strip() for c in naive_merge([text], chunk_token_num=1000, delimiter="`##`")]
    assert chunks == parts


# --------------------------------------------------------------------------- #
# 中文学习注释：这里确认图片信息在切分、合并后仍与文本保持对齐。
# --------------------------------------------------------------------------- #


@pytest.mark.p2
def test_images_oversized_section_is_split():
    """验证 `测试 images oversized section 是 切分` 场景的行为与断言结果保持一致。"""
    sentence = " ".join(["word"] * 10)
    section = "\n".join([sentence] * 20)  # 200 token
    texts = [(section, "")]
    images = [None]

    chunks, imgs = naive_merge_with_images(texts, images, chunk_token_num=50, delimiter=DEFAULT_DELIMITER)
    nonempty = _nonempty(chunks)
    assert len(nonempty) > 1
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    assert len(chunks) == len(imgs)
    assert all(_tok(c) <= 50 + 10 for c in nonempty)


@pytest.mark.p2
def test_images_custom_delimiter_preserved():
    """验证 `测试 images custom delimiter 保留` 场景的行为与断言结果保持一致。"""
    chunks, imgs = naive_merge_with_images([("x##y##z", "")], [None], chunk_token_num=1000, delimiter="`##`")
    assert [c.strip() for c in chunks] == ["x", "y", "z"]
    assert len(chunks) == len(imgs)


@pytest.mark.p2
def test_images_plain_string_input():
    # (不).
    """验证 `测试 images plain 字符串 输入` 场景的行为与断言结果保持一致。"""
    sentence = " ".join(["word"] * 10)
    section = "\n".join([sentence] * 20)
    chunks, imgs = naive_merge_with_images([section], [None], chunk_token_num=50, delimiter=DEFAULT_DELIMITER)
    assert len(_nonempty(chunks)) > 1
    assert len(chunks) == len(imgs)


@pytest.mark.p2
def test_images_mismatched_lengths_returns_empty():
    """验证 `测试 images mismatched lengths 返回 empty` 场景的行为与断言结果保持一致。"""
    assert naive_merge_with_images(["a"], [], chunk_token_num=50) == ([], [])


@pytest.mark.p2
def test_images_shared_lazyimage_not_stacked_across_split_sentences():
    # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
    # 一次 分块, 必须 不 /
    # (concat_img 列表).
    """验证 `测试 images shared lazyimage 不 stacked across 切分 sentences` 场景的行为与断言结果保持一致。"""
    from rag.utils.lazy_image import LazyImage

    image = LazyImage([b"FAKEBLOB"])
    section = "\n".join([" ".join(["word"] * 10)] * 20)

    _, imgs = naive_merge_with_images([(section, "")], [image], chunk_token_num=50, delimiter=DEFAULT_DELIMITER)
    for im in imgs:
        if isinstance(im, LazyImage):
            assert len(im._blobs) == 1  # 绝不能 grows beyond 单个 source blob


@pytest.mark.p2
def test_images_distinct_lazyimages_are_concatenated():
    # 两个 (到 在 一次 分块)
    # 中文学习注释：这里确认图片信息在切分、合并后仍与文本保持对齐。
    """验证 `测试 images distinct lazyimages 会 concatenated` 场景的行为与断言结果保持一致。"""
    from rag.utils.lazy_image import LazyImage

    a = LazyImage([b"BLOB_A"])
    b = LazyImage([b"BLOB_B"])
    texts = [("alpha beta gamma", ""), ("delta epsilon zeta", "")]
    _, imgs = naive_merge_with_images(texts, [a, b], chunk_token_num=100, delimiter=DEFAULT_DELIMITER)
    nonempty_imgs = [im for im in imgs if im is not None]
    assert len(nonempty_imgs) == 1
    merged = nonempty_imgs[0]
    assert isinstance(merged, LazyImage)
    assert merged._blobs == [b"BLOB_A", b"BLOB_B"]
