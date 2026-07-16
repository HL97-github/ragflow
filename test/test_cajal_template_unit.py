#
#  版权所有 2026 The InfiniFlow Authors。保留所有权利。
#
#  本文件依据 Apache License 2.0（下称“许可证”）授权；
#  除非符合许可证要求，否则不得使用本文件。
#  你可以在以下地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非法律要求或书面同意，否则按本许可证分发的软件
#  均按“原样”提供，不附带任何形式的保证或条件，
#  无论是明示还是默示保证均不包含在内。
#  许可证中对权限与限制有更完整的具体说明，
#  请以该许可证正文为准。
#
"""
模块说明：
    校验 CAJAL 模板与 Ollama 模型元数据是否保持一致。

核心对象：
    包含模板加载辅助函数与三个聚焦模板结构的断言用例。

阅读提示：
    建议结合被测资源文件与断言语义一起阅读。

注意事项：
    这里只补充学习性中文注释，不修改任何测试逻辑。
"""

import json
import importlib.util
from pathlib import Path


def _load_template_utils():
    """动态加载模板规范化辅助模块。"""
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "api" / "db" / "template_utils.py"
    spec = importlib.util.spec_from_file_location("template_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_cajal_template():
    """读取并规范化 CAJAL 模板 JSON。"""
    repo_root = Path(__file__).resolve().parents[1]
    template_path = repo_root / "agent" / "templates" / "cajal_scientific_paper_agent.json"
    with template_path.open(encoding="utf-8") as template_file:
        return _load_template_utils().normalize_canvas_template_categories(json.load(template_file))


def test_cajal_template_exposes_local_ollama_model_and_agent_categories():
    """验证CAJAL 模板暴露本地 Ollama 模型与智能体分类。"""
    template = _load_cajal_template()

    assert template["id"] == "41"
    assert template["title"]["en"] == "CAJAL scientific paper agent"
    assert template["canvas_type"] == "Agent"
    assert template["canvas_types"] == ["Agent", "Recommended"]

    agent_params = template["dsl"]["components"]["Agent:NewPumasLick"]["obj"]["params"]
    assert agent_params["llm_id"] == "agnuxo/cajal-4b-p2pclaw@Ollama"
    assert agent_params["max_tokens"] == 32768
    assert "Agnuxo/CAJAL-4B-P2PCLAW" in agent_params["sys_prompt"]
    assert "LaTeX" in agent_params["sys_prompt"]


def test_cajal_template_keeps_retrieval_grounding_and_graph_form_in_sync():
    """验证CAJAL 模板保持检索配置与画布表单同步。"""
    template = _load_cajal_template()
    agent_params = template["dsl"]["components"]["Agent:NewPumasLick"]["obj"]["params"]
    retrieval_tools = [tool for tool in agent_params["tools"] if tool["component_name"] == "Retrieval"]

    assert len(retrieval_tools) == 1
    assert retrieval_tools[0]["params"]["top_n"] == 10
    assert "ground" in retrieval_tools[0]["params"]["description"].lower()
    assert "{sys.query}" in agent_params["prompts"][0]["content"]

    agent_node = next(node for node in template["dsl"]["graph"]["nodes"] if node["id"] == "Agent:NewPumasLick")
    begin_node = next(node for node in template["dsl"]["graph"]["nodes"] if node["id"] == "begin")

    assert agent_node["data"]["form"]["llm_id"] == agent_params["llm_id"]
    assert agent_node["data"]["form"]["sys_prompt"] == agent_params["sys_prompt"]
    assert "CAJAL" in begin_node["data"]["form"]["prologue"]


def test_cajal_is_registered_as_a_known_ollama_chat_model():
    """验证CAJAL 被注册为已知的 Ollama 对话模型。"""
    repo_root = Path(__file__).resolve().parents[1]
    factories_path = repo_root / "conf" / "llm_factories.json"
    factories = json.loads(factories_path.read_text(encoding="utf-8"))
    ollama = next(factory for factory in factories["factory_llm_infos"] if factory["name"] == "Ollama")
    cajal = next(model for model in ollama["llm"] if model["llm_name"] == "agnuxo/cajal-4b-p2pclaw")

    assert cajal["model_type"] == "chat"
    assert cajal["max_tokens"] == 32768
    assert "SCIENTIFIC_WRITING" in cajal["tags"]
