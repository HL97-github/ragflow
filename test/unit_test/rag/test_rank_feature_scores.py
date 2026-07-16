"""
模块概述：
本模块收集 `test/unit_test/rag/test_rank_feature_scores.py` 的单元测试，围绕 `rank feature scores` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import sys
import types

import numpy as np

from common.constants import PAGERANK_FLD, TAG_FLD


class _DummyTokenizer:
    """定义 `DummyTokenizer` 相关的测试辅助类型，服务当前单元测试。"""
    def tag(self, *args, **kwargs):
        """执行 `tag` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return []

    def freq(self, *args, **kwargs):
        """执行 `freq` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return 0

    def _tradi2simp(self, text):
        """执行 `tradi2simp` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return text

    def _strQ2B(self, text):
        """执行 `strQ2B` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return text


fake_infinity = types.ModuleType("infinity")
fake_infinity_tokenizer = types.ModuleType("infinity.rag_tokenizer")
fake_infinity_tokenizer.RagTokenizer = _DummyTokenizer
fake_infinity_tokenizer.is_chinese = lambda text: False
fake_infinity_tokenizer.is_number = lambda text: False
fake_infinity_tokenizer.is_alphabet = lambda text: True
fake_infinity_tokenizer.naive_qie = lambda text: text.split()
fake_infinity.rag_tokenizer = fake_infinity_tokenizer
sys.modules.setdefault("infinity", fake_infinity)
sys.modules.setdefault("infinity.rag_tokenizer", fake_infinity_tokenizer)

fake_query = types.ModuleType("rag.nlp.query")


class _DummyFulltextQueryer:
    """定义 `DummyFulltextQueryer` 相关的测试辅助类型，服务当前单元测试。"""
    pass


fake_query.FulltextQueryer = _DummyFulltextQueryer
sys.modules.setdefault("rag.nlp.query", fake_query)

fake_settings = types.ModuleType("common.settings")
sys.modules.setdefault("common.settings", fake_settings)

from rag.nlp.search import Dealer


def _make_search_res(tag_feas):
    """构造 `make search res` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return Dealer.SearchResult(
        total=1,
        ids=["c1"],
        field={"c1": {TAG_FLD: tag_feas, PAGERANK_FLD: 0}},
    )


def test_rank_feature_scores_parses_python_dict_string():
    """验证 `测试 rank feature scores parses python dict 字符串` 场景的行为与断言结果保持一致。"""
    dealer = Dealer.__new__(Dealer)
    sres = _make_search_res("{'apple': 2.0}")
    scores = dealer._rank_feature_scores({"apple": 1.0}, sres)
    assert np.isclose(scores[0], 10.0)


def test_rank_feature_scores_parses_json_string():
    """验证 `测试 rank feature scores parses json 字符串` 场景的行为与断言结果保持一致。"""
    dealer = Dealer.__new__(Dealer)
    sres = _make_search_res('{"apple": 2.0}')
    scores = dealer._rank_feature_scores({"apple": 1.0}, sres)
    assert np.isclose(scores[0], 10.0)


def test_rank_feature_scores_handles_dict_value():
    """验证 `测试 rank feature scores handles dict 值` 场景的行为与断言结果保持一致。"""
    dealer = Dealer.__new__(Dealer)
    sres = _make_search_res({"apple": 2.0})
    scores = dealer._rank_feature_scores({"apple": 1.0}, sres)
    assert np.isclose(scores[0], 10.0)


def test_rank_feature_scores_ignores_invalid_tag_feas_string():
    """验证 `测试 rank feature scores ignores invalid tag feas 字符串` 场景的行为与断言结果保持一致。"""
    dealer = Dealer.__new__(Dealer)
    sres = _make_search_res("not a dict")
    scores = dealer._rank_feature_scores({"apple": 1.0}, sres)
    assert np.isclose(scores[0], 0.0)


def test_rank_feature_scores_ignores_executable_tag_feas_string():
    """验证 `测试 rank feature scores ignores executable tag feas 字符串` 场景的行为与断言结果保持一致。"""
    dealer = Dealer.__new__(Dealer)
    sres = _make_search_res('{"apple": (__import__("time").sleep(1) or 1.0)}')
    scores = dealer._rank_feature_scores({"apple": 1.0}, sres)
    assert np.isclose(scores[0], 0.0)


def test_rank_feature_scores_returns_pagerank_when_no_tag_feature():
    """验证 `测试 rank feature scores 返回 pagerank when 没有 tag feature` 场景的行为与断言结果保持一致。"""
    dealer = Dealer.__new__(Dealer)
    sres = _make_search_res("{'apple': 2.0}")
    scores = dealer._rank_feature_scores({PAGERANK_FLD: 10}, sres)
    assert np.isclose(scores[0], 0.0)
