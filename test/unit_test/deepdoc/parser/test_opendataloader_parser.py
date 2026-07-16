"""
模块概述：
本模块收集 `test/unit_test/deepdoc/parser/test_opendataloader_parser.py` 的单元测试，围绕 `opendataloader parser` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from unittest import mock

import pytest
import requests

# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------
import types as _types

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
for _m in ("pdfplumber", "PIL", "PIL.Image"):
    if _m not in sys.modules:
        sys.modules[_m] = mock.MagicMock()

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
_pdf_parser_mod = _types.ModuleType("deepdoc.parser.pdf_parser")


class _RAGFlowPdfParserStub:  # noqa: E302
    """定义 `RAGFlowPdfParserStub` 相关的测试辅助类型，服务当前单元测试。"""
    pass


_pdf_parser_mod.RAGFlowPdfParser = _RAGFlowPdfParserStub
sys.modules.setdefault("deepdoc.parser.pdf_parser", _pdf_parser_mod)
sys.modules.setdefault("deepdoc", mock.MagicMock())
sys.modules.setdefault("deepdoc.parser", mock.MagicMock())

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
_utils_mod = _types.ModuleType("deepdoc.parser.utils")
_utils_mod.extract_pdf_outlines = mock.MagicMock(return_value=[])
sys.modules.setdefault("deepdoc.parser.utils", _utils_mod)

# 加载 模块 低于 测试
_REPO = Path(__file__).parents[4]
_spec = importlib.util.spec_from_file_location(
    "opendataloader_parser",
    _REPO / "deepdoc" / "parser" / "opendataloader_parser.py",
)
_mod = importlib.util.module_from_spec(_spec)
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
sys.modules["opendataloader_parser"] = _mod
_spec.loader.exec_module(_mod)

OpenDataLoaderParser = _mod.OpenDataLoaderParser


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def _make_parser(api_url: str = "http://odl:9383") -> OpenDataLoaderParser:
    """构造 `make parser` 所需的测试数据或替身对象，便于复用场景搭建。"""
    p = OpenDataLoaderParser()
    p.api_url = api_url
    return p


def _fake_page_image(width: int = 600, height: int = 800):
    """提供 `伪造 页 image` 的测试替身逻辑，减少外部依赖干扰。"""
    img = mock.MagicMock()
    img.size = (width, height)
    img.crop = mock.MagicMock(return_value=img)
    img.convert = mock.MagicMock(return_value=img)
    return img


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


class TestCheckInstallation:
    """归类 `TestCheckInstallation` 相关的测试场景，便于集中阅读断言意图。"""
    def test_no_api_url_returns_false(self):
        """验证 `测试 没有 API url 返回 false` 场景的行为与断言结果保持一致。"""
        p = OpenDataLoaderParser()
        p.api_url = ""
        assert p.check_installation() is False

    def test_health_200_returns_true(self):
        """验证 `测试 health 200 返回 true` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = mock.MagicMock(status_code=200)
        with mock.patch("requests.get", return_value=resp):
            assert p.check_installation() is True

    def test_health_503_returns_false(self):
        """验证 `测试 health 503 返回 false` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = mock.MagicMock(status_code=503, text="unavailable")
        with mock.patch("requests.get", return_value=resp):
            assert p.check_installation() is False

    def test_connection_error_returns_false(self):
        """验证 `测试 connection 错误 返回 false` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        with mock.patch("requests.get", side_effect=requests.ConnectionError("refused")):
            assert p.check_installation() is False


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


class TestParsePdf:
    """归类 `TestParsePdf` 相关的测试场景，便于集中阅读断言意图。"""
    def _mock_response(self, json_doc=None, md_text=None) -> mock.MagicMock:
        """提供 `模拟 响应` 的测试替身逻辑，减少外部依赖干扰。"""
        resp = mock.MagicMock()
        resp.raise_for_status = mock.MagicMock()
        resp.json.return_value = {"json_doc": json_doc, "md_text": md_text}
        return resp

    def test_raises_when_api_url_not_set(self, tmp_path):
        """验证 `测试 raises when API url 不 set` 场景的行为与断言结果保持一致。"""
        p = OpenDataLoaderParser()
        p.api_url = ""
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-dummy")
        with pytest.raises(RuntimeError, match="OPENDATALOADER_APISERVER"):
            p.parse_pdf(filepath=str(pdf))

    def test_posts_to_file_parse_endpoint(self, tmp_path):
        """验证 `测试 posts 到 文件 parse endpoint` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-dummy")
        resp = self._mock_response(md_text="hello world")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp) as mock_post:
            p.parse_pdf(filepath=str(pdf))

        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert "/file_parse" in call_kwargs.kwargs.get("url", call_kwargs.args[0] if call_kwargs.args else "")

    def test_binary_bytes_sent_as_multipart(self, tmp_path):
        """验证 `测试 binary bytes sent 作为 multipart` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        pdf_bytes = b"%PDF-binary"
        resp = self._mock_response(md_text="section text")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp) as mock_post:
            p.parse_pdf(filepath="file.pdf", binary=pdf_bytes)

        files_arg = mock_post.call_args.kwargs.get("files", {})
        assert "file" in files_arg
        _, sent_bytes, mime = files_arg["file"]
        assert sent_bytes == pdf_bytes
        assert mime == "application/pdf"

    def test_bytesio_binary_sent_correctly(self, tmp_path):
        """验证 `测试 bytesio binary sent 正确地` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        pdf_bytes = b"%PDF-bytesio"
        resp = self._mock_response(md_text="text from bytesio")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp) as mock_post:
            p.parse_pdf(filepath="file.pdf", binary=io.BytesIO(pdf_bytes))

        files_arg = mock_post.call_args.kwargs.get("files", {})
        _, sent_bytes, _ = files_arg["file"]
        assert sent_bytes == pdf_bytes

    def test_json_doc_response_returns_sections(self, tmp_path):
        """验证 `测试 json doc 响应 返回 sections` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        json_doc = {
            "type": "paragraph",
            "content": "Hello from JSON",
            "page_number": 1,
            "bounding_box": [0, 0, 100, 20],
        }
        resp = self._mock_response(json_doc=json_doc)

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp):
            sections, tables = p.parse_pdf(filepath="doc.pdf", binary=b"%PDF", parse_method="pipeline")

        assert any("Hello from JSON" in s[0] for s in sections)

    def test_md_text_fallback_when_no_json(self, tmp_path):
        """验证 `测试 md 文本 回退 when 没有 json` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = self._mock_response(json_doc=None, md_text="# Markdown heading\n\nBody text.")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp):
            sections, tables = p.parse_pdf(filepath="doc.pdf", binary=b"%PDF", parse_method="pipeline")

        assert len(sections) > 0
        assert tables == []

    def test_sanitize_true_sends_string_true(self):
        """验证 `测试 sanitize true sends 字符串 true` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = self._mock_response(md_text="ok")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp) as mock_post:
            p.parse_pdf(filepath="doc.pdf", binary=b"%PDF", sanitize=True)

        data_arg = mock_post.call_args.kwargs.get("data", {})
        assert data_arg.get("sanitize") == "true"

    def test_sanitize_false_sends_string_false(self):
        """验证 `测试 sanitize false sends 字符串 false` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = self._mock_response(md_text="ok")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp) as mock_post:
            p.parse_pdf(filepath="doc.pdf", binary=b"%PDF", sanitize=False)

        data_arg = mock_post.call_args.kwargs.get("data", {})
        assert data_arg.get("sanitize") == "false"

    def test_hybrid_and_image_output_forwarded(self):
        """验证 `测试 hybrid 并且 image output forwarded` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = self._mock_response(md_text="ok")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp) as mock_post:
            p.parse_pdf(filepath="doc.pdf", binary=b"%PDF", hybrid="docling-fast", image_output="embedded")

        data_arg = mock_post.call_args.kwargs.get("data", {})
        assert data_arg.get("hybrid") == "docling-fast"
        assert data_arg.get("image_output") == "embedded"

    def test_optional_params_omitted_when_none(self):
        """验证 `测试 可选 params omitted when none` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = self._mock_response(md_text="ok")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp) as mock_post:
            p.parse_pdf(filepath="doc.pdf", binary=b"%PDF")

        data_arg = mock_post.call_args.kwargs.get("data", {})
        assert "hybrid" not in data_arg
        assert "image_output" not in data_arg
        assert "sanitize" not in data_arg

    def test_callback_called_at_progress_points(self):
        """验证 `测试 callback called at progress points` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = self._mock_response(md_text="text")
        cb = mock.MagicMock()

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp):
            p.parse_pdf(filepath="doc.pdf", binary=b"%PDF", callback=cb)

        progress_values = [call.args[0] for call in cb.call_args_list]
        assert 0.1 in progress_values
        assert 1.0 in progress_values

    def test_http_error_raises_runtime_error(self):
        """验证 `测试 HTTP 错误 raises runtime 错误` 场景的行为与断言结果保持一致。"""
        p = _make_parser()

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", side_effect=requests.ConnectionError("down")):
            with pytest.raises(RuntimeError, match="service call failed"):
                p.parse_pdf(filepath="doc.pdf", binary=b"%PDF")

    def test_non_200_status_raises_runtime_error(self):
        """验证 `测试 non 200 status raises runtime 错误` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        resp = mock.MagicMock()
        resp.raise_for_status.side_effect = requests.HTTPError("500 Server Error")

        with mock.patch.object(p, "__images__"), mock.patch("requests.post", return_value=resp):
            with pytest.raises(RuntimeError, match="service call failed"):
                p.parse_pdf(filepath="doc.pdf", binary=b"%PDF")


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


class TestCrop:
    """归类 `TestCrop` 相关的测试场景，便于集中阅读断言意图。"""
    def test_returns_none_when_no_page_images(self):
        """验证 `测试 返回 none when 没有 页 images` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        p.page_images = []
        result = p.crop("@@1\t10.0\t100.0\t20.0\t80.0##")
        assert result is None

    def test_returns_none_when_no_position_tags(self):
        """验证 `测试 返回 none when 没有 position tags` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        p.page_images = [_fake_page_image()]
        result = p.crop("no tags here")
        assert result is None

    def test_out_of_range_page_index_filtered_returns_none(self):
        """验证 `测试 超出 的 range 页 index filtered 返回 none` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        p.page_images = [_fake_page_image()]
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        tag = "@@5\t10.0\t100.0\t20.0\t80.0##"
        result = p.crop(tag)
        assert result is None

    def test_valid_page_index_does_not_raise(self):
        """验证 `测试 valid 页 index 会 不 raise` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        img = _fake_page_image(width=200, height=300)
        p.page_images = [img, img, img]
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 补丁 Image 新的 并且 模块 到
        # 真实 ImagingCore 从 已模拟 PIL
        tag = "@@2\t10.0\t100.0\t20.0\t80.0##"
        canvas = mock.MagicMock()
        canvas.paste = mock.MagicMock()
        try:
            with mock.patch.object(_mod.Image, "new", return_value=canvas), mock.patch.object(_mod.Image, "alpha_composite", return_value=img):
                p.crop(tag)
        except IndexError:
            pytest.fail("crop() raised IndexError for a valid page index")

    def test_need_position_false_returns_image_or_none(self):
        """验证 `测试 need position false 返回 image 或 none` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        p.page_images = []
        result = p.crop("@@1\t10.0\t100.0\t20.0\t80.0##", need_position=False)
        assert result is None

    def test_need_position_true_returns_tuple_when_no_images(self):
        """验证 `测试 need position true 返回 tuple when 没有 images` 场景的行为与断言结果保持一致。"""
        p = _make_parser()
        p.page_images = []
        result = p.crop("@@1\t10.0\t100.0\t20.0\t80.0##", need_position=True)
        assert result == (None, None)
