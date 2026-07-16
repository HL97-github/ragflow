#
#  版权所有 2025 The InfiniFlow Authors。保留所有权利。
#
#  本文件依据 Apache License 2.0（下称“许可证”）授权。
#  除非遵守该许可证，否则不得使用本文件。
#  你可以在以下地址获取许可证副本：
#
#      许可证地址：http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，否则按本许可证分发的软件
#  均按“原样”提供，
#  不附带任何明示或默示的保证或条件。
#  许可证中规定了具体的权限与限制，
#  请参阅许可证正文。
#

"""
功能概述：
本模块整理当前测试主题下的用例、夹具或辅助逻辑，方便快速定位关键流程。

测试范围：
内容通常围绕目标接口、数据准备方式与结果断言展开，可结合测试名称理解场景意图。

阅读提示：
建议按“夹具准备 -> 调用动作 -> 断言结果”的顺序阅读，以把握测试编排结构。

维护说明：
这里只补充中文学习注释，不调整任何业务逻辑；后续改动场景时请同步更新说明。
"""

import importlib
import sys
import types


def _make_stub_getattr(module_name):
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    def __getattr__(attr_name):
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        message = f"{module_name}.{attr_name} is stubbed in tests"

        class _Stub:
            """封装测试辅助类型，便于复用测试数据与行为。"""
            def __init__(self, *_args, **_kwargs):
                """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
                raise RuntimeError(message)

            def __call__(self, *_args, **_kwargs):
                """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
                raise RuntimeError(message)

            def __getattr__(self, _name):
                """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
                raise RuntimeError(message)

        setattr(sys.modules[module_name], attr_name, _Stub)
        return _Stub

    return __getattr__


def _install_rag_llm_stubs():
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    rag_llm = sys.modules.get("rag.llm")
    if rag_llm is not None and getattr(rag_llm, "_rag_llm_stubbed", False):
        return

    try:
        rag_pkg = importlib.import_module("rag")
    except Exception:
        rag_pkg = types.ModuleType("rag")
        rag_pkg.__path__ = []
        rag_pkg.__package__ = "rag"
        rag_pkg.__file__ = __file__
        sys.modules["rag"] = rag_pkg

    llm_pkg = types.ModuleType("rag.llm")
    llm_pkg.__path__ = []
    llm_pkg.__package__ = "rag.llm"
    llm_pkg.__file__ = __file__
    sys.modules["rag.llm"] = llm_pkg
    rag_pkg.llm = llm_pkg

    llm_pkg.__getattr__ = _make_stub_getattr("rag.llm")

    for submodule in ("cv_model", "chat_model"):
        full_name = f"rag.llm.{submodule}"
        sub_mod = sys.modules.get(full_name)
        if sub_mod is None or not isinstance(sub_mod, types.ModuleType):
            sub_mod = types.ModuleType(full_name)
            sys.modules[full_name] = sub_mod
        sub_mod.__package__ = "rag.llm"
        sub_mod.__file__ = __file__
        sub_mod.__getattr__ = _make_stub_getattr(full_name)
        setattr(llm_pkg, submodule, sub_mod)

    llm_pkg._rag_llm_stubbed = True


def _install_scholarly_stub():
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    if "scholarly" in sys.modules:
        return
    stub = types.ModuleType("scholarly")

    def _stub(*_args, **_kwargs):
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        raise RuntimeError("scholarly is stubbed in tests")

    stub.scholarly = _stub
    sys.modules["scholarly"] = stub


_install_rag_llm_stubs()
_install_scholarly_stub()

import pytest
import requests
from test.testcases.configs import API_PROXY_SCHEME, EMAIL, HOST_ADDRESS, PASSWORD, SILICONFLOW_API_KEY, VERSION, ZHIPU_AI_API_KEY

MARKER_EXPRESSIONS = {
    "p1": "p1",
    "p2": "p1 or p2",
    "p3": "p1 or p2 or p3",
}


def pytest_addoption(parser: pytest.Parser) -> None:
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    parser.addoption(
        "--level",
        action="store",
        default="p2",
        choices=list(MARKER_EXPRESSIONS.keys()),
        help=f"Test level ({'/'.join(MARKER_EXPRESSIONS)}): p1=smoke, p2=core, p3=full",
    )

    parser.addoption(
        "--client-type",
        action="store",
        default="http",
        choices=["python_sdk", "http", "web"],
        help="Test client type: 'python_sdk', 'http', 'web'",
    )


def pytest_configure(config: pytest.Config) -> None:
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    level = config.getoption("--level")
    config.option.markexpr = MARKER_EXPRESSIONS[level]
    if config.option.verbose > 0:
        print(f"\n[CONFIG] Active test level: {level}")


def register():
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    url = HOST_ADDRESS + f"/api/{VERSION}/users"
    name = "qa"
    register_data = {"email": EMAIL, "nickname": name, "password": PASSWORD}
    res = requests.post(url=url, json=register_data)
    res = res.json()
    if res.get("code") != 0 and "has already registered" not in res.get("message"):
        raise Exception(res.get("message"))


def login():
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    url = HOST_ADDRESS + f"/api/{VERSION}/auth/login"
    login_data = {"email": EMAIL, "password": PASSWORD}
    response = requests.post(url=url, json=login_data)
    res = response.json()
    if res.get("code") != 0:
        raise Exception(res.get("message"))
    auth = response.headers["Authorization"]
    return auth


@pytest.fixture(scope="session")
def auth():
    """提供测试夹具，负责准备并在需要时回收相关资源。"""
    try:
        register()
    except Exception as e:
        print(e)
    auth = login()
    return auth


@pytest.fixture(scope="session")
def token(auth):
    """提供测试夹具，负责准备并在需要时回收相关资源。"""
    url = HOST_ADDRESS + f"/api/{VERSION}/system/tokens"
    auth = {"Authorization": auth}
    response = requests.post(url=url, headers=auth)
    res = response.json()
    if res.get("code") != 0:
        error_msg = f"access: {url}, POST method, error code: {res.get('code')}, message: {res.get('message')}"
        raise Exception(error_msg)
    return res["data"].get("token")


def get_added_models(auth, factory_name):
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    url = HOST_ADDRESS + "/api/v1/models"
    authorization = {"Authorization": auth}
    response = requests.get(url=url, headers=authorization)
    res = response.json()
    if res.get("code") != 0:
        raise Exception(res.get("message"))
    # 场景说明：补充当前分支的阅读提示。
    # 接口说明：覆盖当前接口契约分支。
    # 场景说明：补充当前分支的阅读提示。
    added_factory = {model.get("model_provider") or model["provider_name"] for model in res.get("data", [])}
    if API_PROXY_SCHEME == "go":
        added_factory = {provider.casefold() for provider in added_factory}
        factory_name = factory_name.casefold()
    if factory_name in added_factory:
        return True
    return False


def _response_json_or_warning(response, action: str) -> dict:
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    try:
        return response.json()
    except ValueError:
        if API_PROXY_SCHEME != "go":
            raise
        message = response.text.strip() or response.reason or "empty response body"
        return {
            "code": response.status_code or -1,
            "message": f"{action} returned non-JSON response: {message[:200]}",
        }


def add_model_instance(auth):
    """准备当前场景所需的测试资源，便于后续步骤复用。"""
    add_provider_api = HOST_ADDRESS + "/api/v1/providers"
    authorization = {"Authorization": auth}

    # 场景说明：补充当前分支的阅读提示。
    # 场景说明：补充当前分支的阅读提示。
    # 场景说明：补充当前分支的阅读提示。
    # 场景说明：补充当前分支的阅读提示。
    provider_already_existed = set()

    providers = [
        ("ZHIPU-AI", ZHIPU_AI_API_KEY),
        ("SILICONFLOW", SILICONFLOW_API_KEY),
    ]

    for provider_name, api_key in providers:
        if not get_added_models(auth, provider_name):
            add_provider_response = requests.put(url=add_provider_api, headers=authorization, json={"provider_name": provider_name})
            add_provider_res = add_provider_response.json()
            if add_provider_res.get("code") != 0:
                msg = add_provider_res.get("message", "")
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                # 接口说明：覆盖当前接口契约分支。
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                if "duplicated" in msg.lower() or "already exist" in msg.lower():
                    print("Note: provider already exists, skipping")
                    provider_already_existed.add(provider_name)
                else:
                    pytest.exit(f"Critical error in add model provider: {msg}")

        # 场景说明：补充当前分支的阅读提示。
        # 场景说明：补充当前分支的阅读提示。
        instance_name = "CI"
        add_instance_api = HOST_ADDRESS + f"/api/v1/providers/{provider_name}/instances"
        add_instance_response = requests.post(url=add_instance_api, headers=authorization, json={"instance_name": instance_name, "api_key": api_key, "region": "default", "base_url": ""})
        add_instance_res = add_instance_response.json()
        if add_instance_res.get("code") != 0:
            msg = add_instance_res.get("message", "")
            # 接口说明：覆盖当前接口契约分支。
            # 场景说明：补充当前分支的阅读提示。
            if "Already exist instance" in msg or "already exist" in msg.lower():
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                # 接口说明：覆盖当前接口契约分支。
                print("Note: model instance already exists, skipping")
                continue
            # 接口说明：覆盖当前接口契约分支。
            # 场景说明：补充当前分支的阅读提示。
            # 场景说明：补充当前分支的阅读提示。
            if "cannot be 'default'" in msg:
                print("Note: model instance name is reserved, skipping")
                continue
            pytest.exit(f"Critical error in add model instance {provider_name}/{instance_name}: {msg}")

        add_success = get_added_models(auth, provider_name)
        if not add_success:
            if provider_name in provider_already_existed:
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                # 场景说明：补充当前分支的阅读提示。
                print("WARNING: provider already exists in catalog but missing from this tenant's /api/v1/models. Tests that depend on it may fail.")
                continue
            pytest.exit(f"Critical error in check added model: {provider_name} add model failed")


@pytest.fixture(scope="session", autouse=True)
def set_tenant_info(auth):
    """提供测试夹具，负责准备并在需要时回收相关资源。"""
    if not get_added_models(auth, "ZHIPU-AI") or not get_added_models(auth, "SILICONFLOW"):
        try:
            add_model_instance(auth)
        except Exception as e:
            pytest.exit(f"Error in set_tenant_info: {str(e)}")
    url = HOST_ADDRESS + "/api/v1/models/default"
    authorization = {"Authorization": auth}
    # 场景说明：补充当前分支的阅读提示。
    set_default_llm_response = requests.patch(url=url, headers=authorization, json={"model_provider": "ZHIPU-AI", "model_instance": "CI", "model_type": "chat", "model_name": "glm-4-flash"})
    llm_res = _response_json_or_warning(set_default_llm_response, "set default chat LLM")
    if llm_res.get("code") != 0:
        # 场景说明：补充当前分支的阅读提示。
        # 接口说明：覆盖当前接口契约分支。
        # 接口说明：覆盖当前接口契约分支。
        # 场景说明：补充当前分支的阅读提示。
        # 场景说明：补充当前分支的阅读提示。
        print(f"WARNING: failed to set default chat LLM via {url}: {llm_res.get('message')!r}. Continuing.")
    # 场景说明：补充当前分支的阅读提示。
    set_default_embedding_response = requests.patch(
        url=url,
        headers=authorization,
        json={"model_provider": "Builtin", "model_instance": "Local", "model_type": "embedding", "model_name": "BAAI/bge-small-en-v1.5"},
        timeout=60,
    )
    embd_res = _response_json_or_warning(set_default_embedding_response, "set default embedding LLM")
    if embd_res.get("code") != 0:
        print(f"WARNING: failed to set default embedding LLM via {url}: {embd_res.get('message')!r}. Continuing.")
    # 场景说明：补充当前分支的阅读提示。
    set_default_rerank_response = requests.patch(
        url=url,
        headers=authorization,
        json={"model_provider": "SILICONFLOW", "model_instance": "CI", "model_type": "rerank", "model_name": "BAAI/bge-reranker-v2-m3"},
        timeout=60,
    )
    rerank_res = _response_json_or_warning(set_default_rerank_response, "set default rerank LLM")
    if rerank_res.get("code") != 0:
        print(f"WARNING: failed to set default rerank LLM via {url}: {rerank_res.get('message')!r}. Continuing.")
