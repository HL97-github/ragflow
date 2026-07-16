"""
模块概述：
本模块收集 `test/unit_test/data_source/test_outlook_connector_unit.py` 的单元测试，围绕 `outlook connector unit` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from unittest.mock import MagicMock, patch

from common.data_source.outlook_connector import (
    OutlookCheckpoint,
    OutlookConnector,
    _redact,
    _strip_html,
)
from common.data_source.models import SlimDocument
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
    InsufficientPermissionsError,
    UnexpectedValidationError,
)


_GOOD_CREDS = {
    "tenant_id": "tenant-123",
    "client_id": "client-abc",
    "client_secret": "secret-xyz",
}


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p3
def test_strip_html_removes_tags_and_script():
    """验证 `测试 strip html removes tags 并且 script` 场景的行为与断言结果保持一致。"""
    html = "<html><body><script>evil()</script><p>Hello <b>world</b></p></body></html>"
    assert "evil" not in _strip_html(html)
    assert "Hello world" in _strip_html(html)


@pytest.mark.p3
def test_strip_html_empty_returns_empty():
    """验证 `测试 strip html empty 返回 empty` 场景的行为与断言结果保持一致。"""
    assert _strip_html("") == ""


# ---------------------------------------------------------------------------
# 加载
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_load_credentials_missing_fields_raises():
    """验证 `测试 加载 credentials missing fields raises` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    with pytest.raises(ConnectorMissingCredentialError):
        connector.load_credentials({"tenant_id": "t", "client_id": "c"})


@pytest.mark.p1
def test_load_credentials_success():
    """验证 `测试 加载 credentials success` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    mock_app = MagicMock()
    mock_app.acquire_token_for_client.return_value = {"access_token": "tok"}

    with patch(
        "common.data_source.outlook_connector.msal.ConfidentialClientApplication",
        return_value=mock_app,
    ):
        result = connector.load_credentials(_GOOD_CREDS)

    assert result is None
    assert connector._access_token == "tok"
    assert connector._tenant_id == "tenant-123"


@pytest.mark.p2
def test_load_credentials_msal_failure_raises():
    """验证 `测试 加载 credentials msal failure raises` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    mock_app = MagicMock()
    mock_app.acquire_token_for_client.return_value = {
        "error": "invalid_client",
        "error_description": "AADSTS70011",
    }

    with patch(
        "common.data_source.outlook_connector.msal.ConfidentialClientApplication",
        return_value=mock_app,
    ):
        with pytest.raises(ConnectorMissingCredentialError, match="AADSTS70011"):
            connector.load_credentials(_GOOD_CREDS)


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_validate_without_credentials_raises():
    """验证 `测试 validate 不依赖 credentials raises` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    with pytest.raises(ConnectorMissingCredentialError):
        connector.validate_connector_settings()


@pytest.mark.p1
def test_validate_success_tenant_wide():
    """验证 `测试 validate success tenant wide` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    connector._access_token = "tok"

    mock_resp = MagicMock(status_code=200, ok=True)
    mock_resp.json.return_value = {"value": [{"id": "user-1"}]}

    with patch.object(connector, "_get", return_value=mock_resp) as mock_get:
        connector.validate_connector_settings()
        called_url = mock_get.call_args[0][0]
        assert "/users?$top=1" in called_url


@pytest.mark.p1
def test_validate_success_specific_user():
    """验证 `测试 validate success specific user` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(user_ids=["alice@example.com"])
    connector._access_token = "tok"

    mock_resp = MagicMock(status_code=200, ok=True)
    mock_resp.json.return_value = {"id": "user-1"}

    with patch.object(connector, "_get", return_value=mock_resp) as mock_get:
        connector.validate_connector_settings()
        called_url = mock_get.call_args[0][0]
        assert "alice@example.com" in called_url


@pytest.mark.p2
def test_validate_401_raises_missing_credential():
    """验证 `测试 validate 401 raises missing credential` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    connector._access_token = "bad"
    mock_resp = MagicMock(status_code=401, ok=False)
    with patch.object(connector, "_get", return_value=mock_resp):
        with pytest.raises(ConnectorMissingCredentialError):
            connector.validate_connector_settings()


@pytest.mark.p2
def test_validate_403_raises_insufficient_permissions():
    """验证 `测试 validate 403 raises insufficient permissions` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    connector._access_token = "tok"
    mock_resp = MagicMock(status_code=403, ok=False)
    with patch.object(connector, "_get", return_value=mock_resp):
        with pytest.raises(InsufficientPermissionsError):
            connector.validate_connector_settings()


@pytest.mark.p2
def test_validate_404_with_user_ids_raises_validation_error():
    """验证 `测试 validate 404 with user ids raises validation 错误` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(user_ids=["ghost@example.com"])
    connector._access_token = "tok"
    mock_resp = MagicMock(status_code=404, ok=False)
    with patch.object(connector, "_get", return_value=mock_resp):
        with pytest.raises(ConnectorValidationError, match="ghost@example.com"):
            connector.validate_connector_settings()


@pytest.mark.p2
def test_validate_5xx_raises_unexpected():
    """验证 `测试 validate 5xx raises 意外的` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    connector._access_token = "tok"
    mock_resp = MagicMock(status_code=503, ok=False)
    mock_resp.text = "service unavailable"
    with patch.object(connector, "_get", return_value=mock_resp):
        with pytest.raises(UnexpectedValidationError):
            connector.validate_connector_settings()


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_build_dummy_checkpoint():
    """验证 `测试 构造 dummy checkpoint` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    ckpt = connector.build_dummy_checkpoint()
    assert isinstance(ckpt, OutlookCheckpoint)
    assert ckpt.has_more is True
    assert ckpt.delta_links == {}


@pytest.mark.p2
def test_validate_checkpoint_json_invalid_returns_dummy():
    """验证 `测试 validate checkpoint json invalid 返回 dummy` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    ckpt = connector.validate_checkpoint_json("garbage")
    assert isinstance(ckpt, OutlookCheckpoint)


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_list_user_ids_returns_configured_ids():
    """验证 `测试 列表 user ids 返回 已配置 ids` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(user_ids=["a@x.com", "b@x.com"])
    connector._access_token = "tok"
    assert connector._list_user_ids() == ["a@x.com", "b@x.com"]


@pytest.mark.p2
def test_list_user_ids_paginates_when_unset():
    """验证 `测试 列表 user ids paginates when unset` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    connector._access_token = "tok"

    page_1 = MagicMock(ok=True)
    page_1.json.return_value = {
        "value": [
            {"id": "u1", "userPrincipalName": "u1@x.com", "mail": "u1@x.com"},
            {"id": "u2-no-mail"},  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ],
        "@odata.nextLink": "https://graph.example/next",
    }
    page_2 = MagicMock(ok=True)
    page_2.json.return_value = {
        "value": [{"id": "u3", "userPrincipalName": "u3@x.com"}],
    }

    with patch.object(connector, "_get", side_effect=[page_1, page_2]):
        ids = connector._list_user_ids()
    assert ids == ["u1", "u3"]


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p1
def test_poll_source_yields_messages():
    """验证 `测试 poll source yields messages` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"

    delta_resp = MagicMock(ok=True)
    delta_resp.json.return_value = {
        "value": [
            {
                "id": "msg-1",
                "subject": "Hello",
                "body": {"contentType": "text", "content": "Body text"},
                "receivedDateTime": "2026-05-20T10:00:00Z",
                "webLink": "https://outlook.office.com/mail/1",
                "from": {"emailAddress": {"name": "Bob", "address": "bob@example.com"}},
                "toRecipients": [{"emailAddress": {"address": "alice@example.com"}}],
                "ccRecipients": [],
                "hasAttachments": False,
                "conversationId": "conv-1",
            }
        ],
        "@odata.deltaLink": "https://graph.example/delta-1",
    }

    with patch.object(connector, "_get", return_value=delta_resp):
        batches = list(connector.poll_source(0.0, 9999999999.0))

    assert len(batches) == 1
    doc = batches[0][0]
    assert doc.semantic_identifier == "Hello"
    body = doc.blob.decode("utf-8")
    assert "Bob" in body
    assert "Body text" in body
    assert doc.metadata["conversation_id"] == "conv-1"


@pytest.mark.p2
def test_poll_source_filters_old_messages():
    """验证 `测试 poll source 过滤条件 旧的 messages` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"

    delta_resp = MagicMock(ok=True)
    delta_resp.json.return_value = {
        "value": [
            {
                "id": "old-msg",
                "subject": "old",
                "body": {"contentType": "text", "content": "x"},
                "receivedDateTime": "2020-01-01T00:00:00Z",
            }
        ],
    }

    with patch.object(connector, "_get", return_value=delta_resp):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        batches = list(connector.poll_source(1893456000.0, 9999999999.0))
    assert batches == []


@pytest.mark.p2
def test_poll_source_skips_removed_messages():
    """验证 `测试 poll source skips removed messages` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"

    delta_resp = MagicMock(ok=True)
    delta_resp.json.return_value = {
        "value": [
            {"id": "removed", "@removed": {"reason": "deleted"}},
            {
                "id": "kept",
                "subject": "kept",
                "body": {"contentType": "text", "content": "y"},
                "receivedDateTime": "2026-05-20T10:00:00Z",
            },
        ],
    }

    with patch.object(connector, "_get", return_value=delta_resp):
        batches = list(connector.poll_source(0.0, 9999999999.0))

    ids = [d.id for batch in batches for d in batch]
    assert ids == ["kept"]


@pytest.mark.p2
def test_poll_source_html_body_is_stripped():
    """验证 `测试 poll source html 主体 是 stripped` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"

    delta_resp = MagicMock(ok=True)
    delta_resp.json.return_value = {
        "value": [
            {
                "id": "html-msg",
                "subject": "html",
                "body": {
                    "contentType": "html",
                    "content": "<p>Hello <b>world</b></p>",
                },
                "receivedDateTime": "2026-05-20T10:00:00Z",
            }
        ],
    }

    with patch.object(connector, "_get", return_value=delta_resp):
        batches = list(connector.poll_source(0.0, 9999999999.0))

    text = batches[0][0].blob.decode("utf-8")
    assert "<p>" not in text
    assert "Hello world" in text


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def _ok(json_value):
    """执行 `ok` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    resp = MagicMock(ok=True, status_code=200)
    resp.json.return_value = json_value
    return resp


def _err(status, text=""):
    """执行 `err` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    resp = MagicMock(ok=False, status_code=status)
    resp.text = text
    return resp


@pytest.mark.p1
def test_iter_documents_raises_on_http_500():
    """验证 `测试 iter 文档 raises on HTTP 500` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"
    with patch.object(connector, "_get", side_effect=[_err(500, "boom")]):
        with pytest.raises(UnexpectedValidationError):
            list(connector.poll_source(0.0, 9999999999.0))


@pytest.mark.p1
def test_iter_documents_raises_on_http_429():
    """验证 `测试 iter 文档 raises on HTTP 429` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"
    with patch.object(connector, "_get", side_effect=[_err(429, "throttled")]):
        with pytest.raises(UnexpectedValidationError):
            list(connector.poll_source(0.0, 9999999999.0))


@pytest.mark.p1
def test_list_user_ids_raises_on_http_error():
    """验证 `测试 列表 user ids raises on HTTP 错误` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    connector._access_token = "tok"
    with patch.object(connector, "_get", side_effect=[_err(503, "down")]):
        with pytest.raises(UnexpectedValidationError):
            connector._list_user_ids()


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p1
def test_retrieve_slim_docs_yields_slimdocument_batches():
    """验证 `测试 retrieve slim docs yields slimdocument 分批` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=2, user_ids=["alice@example.com"])
    connector._access_token = "tok"

    delta_resp = _ok(
        {
            "value": [
                {"id": "m1", "subject": "a"},
                {"id": "m2", "subject": "b"},
                {"id": "m3", "subject": "c"},
            ],
        }
    )

    with patch.object(connector, "_get", return_value=delta_resp):
        batches = list(connector.retrieve_all_slim_docs_perm_sync())

    assert len(batches) == 2
    assert [len(b) for b in batches] == [2, 1]
    flat = [item for batch in batches for item in batch]
    assert all(isinstance(item, SlimDocument) for item in flat)
    assert {item.id for item in flat} == {"m1", "m2", "m3"}


@pytest.mark.p2
def test_retrieve_slim_docs_skips_removed():
    """验证 `测试 retrieve slim docs skips removed` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"

    delta_resp = _ok(
        {
            "value": [
                {"id": "del", "@removed": {"reason": "deleted"}},
                {"id": "keep", "subject": "kept"},
            ],
        }
    )
    with patch.object(connector, "_get", return_value=delta_resp):
        batches = list(connector.retrieve_all_slim_docs_perm_sync())
    flat = [item for batch in batches for item in batch]
    assert [item.id for item in flat] == ["keep"]


@pytest.mark.p2
def test_retrieve_slim_docs_raises_on_http_error():
    """验证 `测试 retrieve slim docs raises on HTTP 错误` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"
    with patch.object(connector, "_get", side_effect=[_err(502, "bad gateway")]):
        with pytest.raises(UnexpectedValidationError):
            list(connector.retrieve_all_slim_docs_perm_sync())


@pytest.mark.p2
def test_retrieve_slim_docs_requires_credentials():
    """验证 `测试 retrieve slim docs requires credentials` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector()
    with pytest.raises(ConnectorMissingCredentialError):
        list(connector.retrieve_all_slim_docs_perm_sync())


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p1
def test_load_from_checkpoint_uses_persisted_delta_link():
    """验证 `测试 加载 从 checkpoint 使用 persisted delta link` 场景的行为与断言结果保持一致。"""
    connector = OutlookConnector(batch_size=10, user_ids=["alice@example.com"])
    connector._access_token = "tok"

    saved = "https://graph.microsoft.com/v1.0/users/alice@example.com/delta?$skiptoken=ABC"
    ckpt = OutlookCheckpoint(has_more=True, delta_links={"alice@example.com": saved})

    visited: list[str] = []

    def _stub(url):
        """执行 `桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        visited.append(url)
        return _ok({"value": [], "@odata.deltaLink": "next-link"})

    with patch.object(connector, "_get", side_effect=_stub):
        list(connector.load_from_checkpoint(0.0, 0.0, ckpt))

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert visited == [saved]
    assert ckpt.delta_links == {"alice@example.com": "next-link"}


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p3
def test_redact_email_masks_local_and_domain():
    """验证 `测试 redact email masks 本地 并且 domain` 场景的行为与断言结果保持一致。"""
    assert _redact("alice@example.com") == "al***@***"


@pytest.mark.p3
def test_redact_short_email_keeps_local():
    """验证 `测试 redact 短 email keeps 本地` 场景的行为与断言结果保持一致。"""
    assert _redact("a@x.com") == "a@***"


@pytest.mark.p3
def test_redact_object_id_keeps_prefix():
    """验证 `测试 redact 对象 id keeps prefix` 场景的行为与断言结果保持一致。"""
    assert _redact("12345678-1234-1234-1234-123456789012") == "1234***"


@pytest.mark.p3
def test_redact_empty_value():
    """验证 `测试 redact empty 值` 场景的行为与断言结果保持一致。"""
    assert _redact("") == "<empty>"
    assert _redact(None) == "<empty>"
