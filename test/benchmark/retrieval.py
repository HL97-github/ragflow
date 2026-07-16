"""
模块说明：
    封装检索基准测试请求构造与执行逻辑。

核心对象：
    包含检索异常、请求载荷构造和检索执行函数。

阅读提示：
    建议结合 `test/benchmark/cli.py` 或对应调用方一起阅读完整链路。

注意事项：
    这里只补充学习性中文注释，不改变任何基准测试行为或输出格式。
"""

import time
from typing import Any, Dict, List, Optional

from .http_client import HttpClient
from .metrics import RetrievalSample


class RetrievalError(RuntimeError):
    """表示检索基准流程中的错误。"""
    pass


def build_payload(
    question: str,
    dataset_ids: List[str],
    document_ids: Optional[List[str]] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构造检索接口请求所需的载荷。"""
    body = dict(payload or {})
    if "question" not in body:
        body["question"] = question
    if "dataset_ids" not in body:
        body["dataset_ids"] = dataset_ids
    if document_ids is not None and "document_ids" not in body:
        body["document_ids"] = document_ids
    return body


def run_retrieval(client: HttpClient, payload: Dict[str, Any]) -> RetrievalSample:
    """执行一次检索请求并记录响应耗时。"""
    t0 = time.perf_counter()
    response = client.request("POST", "/retrieval", json_body=payload, stream=False)
    raw = response.content
    t1 = time.perf_counter()
    try:
        res = client.parse_json_bytes(raw)
    except Exception as exc:
        return RetrievalSample(t0=t0, t1=t1, error=f"Invalid JSON response: {exc}")
    if res.get("code") != 0:
        return RetrievalSample(t0=t0, t1=t1, error=res.get("message"), response=res)
    return RetrievalSample(t0=t0, t1=t1, error=None, response=res)
