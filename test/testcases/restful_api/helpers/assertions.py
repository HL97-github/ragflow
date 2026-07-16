#
#  版权所有 2026 The InfiniFlow Authors。保留所有权利。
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

from test.testcases.configs import IS_GO_PROXY


def assert_auth_error(payload: dict, scenario_name: str) -> None:
    """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
    assert payload["code"] == 401, (scenario_name, payload)
    if IS_GO_PROXY:
        if scenario_name == "missing token":
            assert payload["message"] == "Missing Authorization header", (scenario_name, payload)
        else:
            assert payload["message"] in {"Invalid access token", "Invalid auth credentials"}, (scenario_name, payload)
        return
    else:
        expected = "<Unauthorized '401: Unauthorized'>"
    assert payload["message"] == expected, (scenario_name, payload)
