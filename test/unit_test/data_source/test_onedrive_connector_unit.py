"""
模块概述：
本模块收集 `test/unit_test/data_source/test_onedrive_connector_unit.py` 的单元测试，围绕 `onedrive connector unit` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from unittest.mock import MagicMock, patch

from common.data_source.onedrive_connector import OneDriveConnector, OneDriveCheckpoint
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

_GRAPH_BASE = "https://graph.microsoft.com/v1.0"


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_folder_path_prepends_leading_slash_for_delta_url():
    """验证 `测试 folder 路径 prepends leading slash 用于 delta url` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(folder_path="Documents/Reports")
    assert connector.folder_path == "/Documents/Reports"
    assert connector._delta_url("drive-1") == (f"{_GRAPH_BASE}/drives/drive-1/root:/Documents/Reports:/delta")


@pytest.mark.p2
def test_folder_path_preserves_leading_slash():
    """验证 `测试 folder 路径 preserves leading slash` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(folder_path="/Documents/Reports/")
    assert connector.folder_path == "/Documents/Reports"
    assert connector._delta_url("drive-1") == (f"{_GRAPH_BASE}/drives/drive-1/root:/Documents/Reports:/delta")


@pytest.mark.p2
def test_folder_path_rejects_parent_segments():
    """验证 `测试 folder 路径 rejects parent segments` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ConnectorValidationError, match="\\.\\."):
        OneDriveConnector(folder_path="/Documents/../secret")


@pytest.mark.p2
def test_folder_path_normalizes_consecutive_slashes():
    """验证 `测试 folder 路径 normalizes consecutive slashes` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(folder_path="//Documents//Reports")
    assert connector.folder_path == "/Documents/Reports"
    assert connector._delta_url("drive-1") == (f"{_GRAPH_BASE}/drives/drive-1/root:/Documents/Reports:/delta")


@pytest.mark.p2
def test_folder_path_strips_whitespace():
    """验证 `测试 folder 路径 strips whitespace` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(folder_path="  Documents/Reports  ")
    assert connector.folder_path == "/Documents/Reports"


@pytest.mark.p2
def test_folder_path_root_uses_drive_root_delta():
    """验证 `测试 folder 路径 root 使用 drive root delta` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(folder_path="/")
    assert connector.folder_path is None
    assert connector._delta_url("drive-1") == f"{_GRAPH_BASE}/drives/drive-1/root/delta"


@pytest.mark.p2
def test_folder_path_double_slash_only_uses_drive_root_delta():
    """验证 `测试 folder 路径 double slash 仅 使用 drive root delta` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(folder_path="//")
    assert connector.folder_path is None
    assert connector._delta_url("drive-1") == f"{_GRAPH_BASE}/drives/drive-1/root/delta"


# ---------------------------------------------------------------------------
# 加载
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_load_credentials_missing_fields_raises():
    """验证 `测试 加载 credentials missing fields raises` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    with pytest.raises(ConnectorMissingCredentialError):
        connector.load_credentials({"tenant_id": "t", "client_id": "c"})  # 中文学习注释：说明当前测试场景或辅助步骤的目的。


@pytest.mark.p1
def test_load_credentials_success():
    """验证 `测试 加载 credentials success` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    mock_app = MagicMock()
    mock_app.acquire_token_for_client.return_value = {"access_token": "tok-abc"}

    with patch("common.data_source.onedrive_connector.msal.ConfidentialClientApplication", return_value=mock_app):
        result = connector.load_credentials(_GOOD_CREDS)

    assert result is None
    assert connector._access_token == "tok-abc"
    assert connector._tenant_id == "tenant-123"


@pytest.mark.p2
def test_load_credentials_msal_failure_raises():
    """验证 `测试 加载 credentials msal failure raises` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    mock_app = MagicMock()
    mock_app.acquire_token_for_client.return_value = {
        "error": "invalid_client",
        "error_description": "AADSTS70011",
    }

    with patch("common.data_source.onedrive_connector.msal.ConfidentialClientApplication", return_value=mock_app):
        with pytest.raises(ConnectorMissingCredentialError, match="AADSTS70011"):
            connector.load_credentials(_GOOD_CREDS)


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_validate_without_credentials_raises():
    """验证 `测试 validate 不依赖 credentials raises` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    with pytest.raises(ConnectorMissingCredentialError):
        connector.validate_connector_settings()


@pytest.mark.p1
def test_validate_success():
    """验证 `测试 validate success` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    connector._access_token = "tok"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.ok = True
    mock_resp.json.return_value = {"value": [{"id": "drive-1"}]}

    with patch.object(connector, "_get", return_value=mock_resp):
        connector.validate_connector_settings()  # 不


@pytest.mark.p2
def test_validate_401_raises_missing_credential():
    """验证 `测试 validate 401 raises missing credential` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    connector._access_token = "expired"

    mock_resp = MagicMock()
    mock_resp.status_code = 401
    mock_resp.ok = False

    with patch.object(connector, "_get", return_value=mock_resp):
        with pytest.raises(ConnectorMissingCredentialError):
            connector.validate_connector_settings()


@pytest.mark.p2
def test_validate_403_raises_insufficient_permissions():
    """验证 `测试 validate 403 raises insufficient permissions` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    connector._access_token = "tok"

    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.ok = False

    with patch.object(connector, "_get", return_value=mock_resp):
        with pytest.raises(InsufficientPermissionsError):
            connector.validate_connector_settings()


@pytest.mark.p2
def test_validate_unexpected_status_raises():
    """验证 `测试 validate 意外的 status raises` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    connector._access_token = "tok"

    mock_resp = MagicMock()
    mock_resp.status_code = 500
    mock_resp.ok = False
    mock_resp.text = "internal error"

    with patch.object(connector, "_get", return_value=mock_resp):
        with pytest.raises(UnexpectedValidationError):
            connector.validate_connector_settings()


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_build_dummy_checkpoint():
    """验证 `测试 构造 dummy checkpoint` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    ckpt = connector.build_dummy_checkpoint()
    assert isinstance(ckpt, OneDriveCheckpoint)
    assert ckpt.has_more is True
    assert ckpt.delta_links == {}


@pytest.mark.p2
def test_validate_checkpoint_json_invalid_returns_dummy():
    """验证 `测试 validate checkpoint json invalid 返回 dummy` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    ckpt = connector.validate_checkpoint_json("not-json")
    assert isinstance(ckpt, OneDriveCheckpoint)


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def _ok(json_value):
    """执行 `ok` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    resp = MagicMock()
    resp.ok = True
    resp.status_code = 200
    resp.json.return_value = json_value
    return resp


def _err(status: int, text: str = ""):
    """执行 `err` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    resp = MagicMock()
    resp.ok = False
    resp.status_code = status
    resp.text = text
    return resp


@pytest.mark.p1
def test_poll_source_yields_supported_files():
    """验证 `测试 poll source yields supported files` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    delta_resp = _ok(
        {
            "value": [
                {
                    "id": "file-1",
                    "name": "report.docx",
                    "file": {},
                    "lastModifiedDateTime": "2026-05-20T10:00:00Z",
                    "webUrl": "https://example.com/report.docx",
                    "size": 1024,
                    "createdBy": {"user": {"displayName": "Alice"}},
                }
            ],
            "@odata.deltaLink": "https://graph.microsoft.com/delta-link",
        }
    )

    with patch.object(connector, "_get", side_effect=[drives_resp, delta_resp]):
        batches = list(connector.poll_source(0.0, 9999999999.0))

    assert len(batches) == 1
    assert len(batches[0]) == 1
    assert batches[0][0].semantic_identifier == "report.docx"


@pytest.mark.p2
def test_poll_source_skips_unsupported_extensions():
    """验证 `测试 poll source skips unsupported extensions` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    delta_resp = _ok(
        {
            "value": [
                {
                    "id": "img-1",
                    "name": "photo.png",  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
                    "file": {},
                    "lastModifiedDateTime": "2026-05-20T10:00:00Z",
                    "webUrl": "https://example.com/photo.png",
                    "size": 512,
                }
            ],
        }
    )

    with patch.object(connector, "_get", side_effect=[drives_resp, delta_resp]):
        batches = list(connector.poll_source(0.0, 9999999999.0))

    assert batches == []


@pytest.mark.p2
def test_poll_source_skips_deleted_items():
    """验证 `测试 poll source skips deleted items` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    delta_resp = _ok(
        {
            "value": [
                {
                    "id": "file-del",
                    "name": "gone.docx",
                    "file": {},
                    "deleted": {"state": "deleted"},
                }
            ],
        }
    )

    with patch.object(connector, "_get", side_effect=[drives_resp, delta_resp]):
        batches = list(connector.poll_source(0.0, 9999999999.0))

    assert batches == []


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p1
def test_iter_documents_raises_on_graph_http_500():
    """验证 `测试 iter 文档 raises on graph HTTP 500` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    delta_resp = _err(500, "internal error")

    with patch.object(connector, "_get", side_effect=[drives_resp, delta_resp]):
        with pytest.raises(UnexpectedValidationError):
            list(connector.poll_source(0.0, 9999999999.0))


@pytest.mark.p1
def test_iter_documents_raises_on_graph_http_429():
    """验证 `测试 iter 文档 raises on graph HTTP 429` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    throttled = _err(429, "Too Many Requests")

    with patch.object(connector, "_get", side_effect=[drives_resp, throttled]):
        with pytest.raises(UnexpectedValidationError):
            list(connector.poll_source(0.0, 9999999999.0))


@pytest.mark.p1
def test_list_drive_ids_raises_on_http_error():
    """验证 `测试 列表 drive ids raises on HTTP 错误` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    connector._access_token = "tok"

    with patch.object(connector, "_get", side_effect=[_err(503, "unavailable")]):
        with pytest.raises(UnexpectedValidationError):
            connector._list_drive_ids()


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p1
def test_retrieve_slim_docs_yields_slimdocument_batches():
    """验证 `测试 retrieve slim docs yields slimdocument 分批` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=2)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    delta_resp = _ok(
        {
            "value": [
                {"id": "f1", "name": "a.docx", "file": {}},
                {"id": "f2", "name": "b.pdf", "file": {}},
                {"id": "f3", "name": "c.txt", "file": {}},
            ],
        }
    )

    with patch.object(connector, "_get", side_effect=[drives_resp, delta_resp]):
        batches = list(connector.retrieve_all_slim_docs_perm_sync())

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert len(batches) == 2
    assert [len(b) for b in batches] == [2, 1]
    flat = [item for batch in batches for item in batch]
    assert all(isinstance(item, SlimDocument) for item in flat)
    assert {item.id for item in flat} == {"f1", "f2", "f3"}


@pytest.mark.p2
def test_retrieve_slim_docs_skips_folders_and_deleted():
    """验证 `测试 retrieve slim docs skips folders 并且 deleted` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    delta_resp = _ok(
        {
            "value": [
                {"id": "folder-1", "name": "Docs", "folder": {}},  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
                {"id": "del-1", "name": "gone.pdf", "file": {}, "deleted": {"state": "deleted"}},
                {"id": "ok-1", "name": "keep.pdf", "file": {}},
            ],
        }
    )

    with patch.object(connector, "_get", side_effect=[drives_resp, delta_resp]):
        batches = list(connector.retrieve_all_slim_docs_perm_sync())

    flat = [item for batch in batches for item in batch]
    assert [item.id for item in flat] == ["ok-1"]


@pytest.mark.p2
def test_retrieve_slim_docs_raises_on_http_error():
    """验证 `测试 retrieve slim docs raises on HTTP 错误` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    failed = _err(502, "bad gateway")

    with patch.object(connector, "_get", side_effect=[drives_resp, failed]):
        with pytest.raises(UnexpectedValidationError):
            list(connector.retrieve_all_slim_docs_perm_sync())


@pytest.mark.p2
def test_retrieve_slim_docs_requires_credentials():
    """验证 `测试 retrieve slim docs requires credentials` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector()
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    with pytest.raises(ConnectorMissingCredentialError):
        list(connector.retrieve_all_slim_docs_perm_sync())


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p1
def test_load_from_checkpoint_uses_persisted_delta_link():
    """验证 `测试 加载 从 checkpoint 使用 persisted delta link` 场景的行为与断言结果保持一致。"""
    connector = OneDriveConnector(batch_size=10)
    connector._access_token = "tok"

    saved_delta = "https://graph.microsoft.com/v1.0/drives/drive-1/root/delta?token=ABC"
    ckpt = OneDriveCheckpoint(has_more=True, delta_links={"drive-1": saved_delta})

    drives_resp = _ok({"value": [{"id": "drive-1"}]})
    delta_resp = _ok({"value": [], "@odata.deltaLink": "next-link"})

    visited: list[str] = []

    def _stub_get(url):
        """执行 `桩对象 get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        visited.append(url)
        return drives_resp if url.endswith("/drives") else delta_resp

    with patch.object(connector, "_get", side_effect=_stub_get):
        list(connector.load_from_checkpoint(0.0, 0.0, ckpt))

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert visited[1] == saved_delta
    assert ckpt.delta_links == {"drive-1": "next-link"}
