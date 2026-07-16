#
# 版权所有 2024 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明重构版任务执行器中与 `write_operation_interceptor` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`WriteOperationInterceptor`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
from typing import Any, Dict, List

# 允许被拦截的方法名集合。
ALLOWED_METHOD_NAMES = {
    "KnowledgebaseService.update_by_id",
    "TaskService.update_chunk_ids",
    "DocumentService.increment_chunk_num",
    "DocMetadataService.update_document_metadata",
    "PipelineOperationLogService.record_pipeline_operation",
    "PipelineOperationLogService.create",
    "delete_raptor_chunks",
    "handle_save_to_memory_task",
    "docStoreConn.insert",
    "docStoreConn.delete",
}

_NO_DEFAULT = object()


class WriteOperationInterceptor:
    """
    概述：
        封装类 `WriteOperationInterceptor` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    def __init__(self, recorded_values: Dict[str, List[Any]]):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        - `recorded_values`：参数 `recorded_values`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        self._recorded_values: Dict[str, List[Any]] = dict()
        for key in ALLOWED_METHOD_NAMES:
            self._recorded_values[key] = list(recorded_values.get(key, []))

    def intercept(self, method_name: str, default_value=_NO_DEFAULT) -> Any:
        """
        概述：
            执行`WriteOperationInterceptor.intercept`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `method_name`：参数 `method_name`，含义以当前调用链约定为准。
        - `default_value`：参数 `default_value`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if method_name not in ALLOWED_METHOD_NAMES:
            raise ValueError(f"Cannot intercept method '{method_name}'. Allowed method names: {ALLOWED_METHOD_NAMES}")

        if method_name not in self._recorded_values:
            raise KeyError(f"No recorded values found for method '{method_name}'")

        values_list = self._recorded_values[method_name]
        if not values_list:
            if default_value is not _NO_DEFAULT:
                logging.info(f"return default value for {method_name}")
                return default_value
            raise IndexError(f"No more recorded values for method '{method_name}'")

        return values_list.pop(0)

    def remaining_count(self, method_name: str) -> int:
        """
        概述：
            执行`WriteOperationInterceptor.remaining_count`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `method_name`：参数 `method_name`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if method_name not in self._recorded_values:
            return 0
        return len(self._recorded_values[method_name])

    def remaining_values(self):
        """
        概述：
            执行`WriteOperationInterceptor.remaining_values`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return {k: list(v) for k, v in self._recorded_values.items()}

    def remaining_values_count(self):
        """
        概述：
            执行`WriteOperationInterceptor.remaining_values_count`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return sum(len(values) for values in self._recorded_values.values())

    def __repr__(self) -> str:
        """
        概述：
            执行`WriteOperationInterceptor.__repr__`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return f"WriteOperationInterceptor(total_recorded={self._recorded_values})"
