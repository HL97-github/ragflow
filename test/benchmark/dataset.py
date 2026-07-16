"""
模块说明：
    封装知识库创建、文档上传、解析与轮询辅助逻辑。

核心对象：
    包含知识库异常、文档上传、解析轮询与分块检测。

阅读提示：
    建议结合 `test/benchmark/cli.py` 或对应调用方一起阅读完整链路。

注意事项：
    这里只补充学习性中文注释，不改变任何基准测试行为或输出格式。
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .http_client import HttpClient

try:
    from requests_toolbelt import MultipartEncoder
except Exception:  # pragma: no cover - 未安装 toolbelt 时走回退分支
    MultipartEncoder = None


class DatasetError(RuntimeError):
    """表示知识库与文档基准流程中的错误。"""
    pass


def create_dataset(client: HttpClient, name: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """创建知识库并返回接口中的数据载荷。"""
    body = dict(payload or {})
    if "name" not in body:
        body["name"] = name
    res = client.request_json("POST", "/datasets", json_body=body)
    if res.get("code") != 0:
        raise DatasetError(f"Create dataset failed: {res.get('message')}")
    return res.get("data", {})


def list_datasets(client: HttpClient, dataset_id: Optional[str] = None, name: Optional[str] = None) -> List[Dict[str, Any]]:
    """按可选条件列出知识库信息。"""
    params = {}
    if dataset_id is not None:
        params["id"] = dataset_id
    if name is not None:
        params["name"] = name
    res = client.request_json("GET", "/datasets", params=params or None)
    if res.get("code") != 0:
        raise DatasetError(f"List datasets failed: {res.get('message')}")
    return res.get("data", [])


def delete_dataset(client: HttpClient, dataset_id: str) -> None:
    """删除指定知识库。"""
    payload = {"ids": [dataset_id]}
    res = client.request_json("DELETE", "/datasets", json_body=payload)
    if res.get("code") != 0:
        raise DatasetError(f"Delete dataset failed: {res.get('message')}")


def upload_documents(client: HttpClient, dataset_id: str, file_paths: Iterable[str]) -> List[Dict[str, Any]]:
    """向知识库上传一个或多个文档文件。"""
    paths = [Path(p) for p in file_paths]
    if MultipartEncoder is None:
        files = [("file", (p.name, p.open("rb"))) for p in paths]
        try:
            response = client.request(
                "POST",
                f"/datasets/{dataset_id}/documents",
                headers=None,
                data=None,
                json_body=None,
                files=files,
                params=None,
                stream=False,
                auth_kind="api",
            )
        finally:
            for _, (_, fh) in files:
                fh.close()
        res = response.json()
    else:
        fields = []
        file_handles = []
        try:
            for path in paths:
                fh = path.open("rb")
                fields.append(("file", (path.name, fh)))
                file_handles.append(fh)
            encoder = MultipartEncoder(fields=fields)
            headers = {"Content-Type": encoder.content_type}
            response = client.request(
                "POST",
                f"/datasets/{dataset_id}/documents",
                headers=headers,
                data=encoder,
                json_body=None,
                params=None,
                stream=False,
                auth_kind="api",
            )
            res = response.json()
        finally:
            for fh in file_handles:
                fh.close()
    if res.get("code") != 0:
        raise DatasetError(f"Upload documents failed: {res.get('message')}")
    return res.get("data", [])


def parse_documents(client: HttpClient, dataset_id: str, document_ids: List[str]) -> Dict[str, Any]:
    """触发指定文档的解析分块任务。"""
    payload = {"document_ids": document_ids}
    res = client.request_json("POST", f"/datasets/{dataset_id}/chunks", json_body=payload)
    if res.get("code") != 0:
        raise DatasetError(f"Parse documents failed: {res.get('message')}")
    return res


def list_documents(client: HttpClient, dataset_id: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """列出知识库下的文档及其解析状态。"""
    res = client.request_json("GET", f"/datasets/{dataset_id}/documents", params=params)
    if res.get("code") != 0:
        raise DatasetError(f"List documents failed: {res.get('message')}")
    return res.get("data", {})


def wait_for_parse_done(
    client: HttpClient,
    dataset_id: str,
    document_ids: Optional[List[str]],
    timeout: float,
    interval: float,
) -> None:
    """轮询文档状态直到全部解析完成或超时。"""
    import time

    start = time.monotonic()
    while True:
        data = list_documents(client, dataset_id)
        docs = data.get("docs", [])
        target_ids = set(document_ids or [])
        all_done = True
        for doc in docs:
            if target_ids and doc.get("id") not in target_ids:
                continue
            if doc.get("run") != "DONE":
                all_done = False
                break
        if all_done:
            return
        if time.monotonic() - start > timeout:
            raise DatasetError("Document parsing timeout")
        time.sleep(max(interval, 0.1))


def extract_document_ids(documents: Iterable[Dict[str, Any]]) -> List[str]:
    """从文档列表中提取全部文档 ID。"""
    return [doc["id"] for doc in documents if "id" in doc]


def dataset_has_chunks(dataset_info: Dict[str, Any]) -> bool:
    """判断知识库是否已经拥有可用分块。"""
    for key in ("chunk_count", "chunk_num"):
        value = dataset_info.get(key)
        if isinstance(value, int) and value > 0:
            return True
    return False
