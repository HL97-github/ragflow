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
  说明重构版任务执行器中与 `report_generator` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`ComparisonResult`、`ComparisonReport`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class ComparisonResult:
    """
    概述：
        封装类 `ComparisonResult` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    key: str
    match: bool
    production_value: Any = None
    dry_run_value: Any = None
    diff_details: Optional[str] = None

    def to_dict(self) -> dict:
        """
        概述：
            执行`ComparisonResult.to_dict`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        return {
            "key": self.key,
            "match": self.match,
            "diff_details": self.diff_details,
        }


@dataclass
class ComparisonReport:
    """
    概述：
        封装类 `ComparisonReport` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    task_id: str
    total_keys: int = 0
    matched_keys: int = 0
    mismatched_keys: int = 0
    missing_in_production: List[str] = field(default_factory=list)
    missing_in_dry_run: List[str] = field(default_factory=list)
    details: List["ComparisonResult"] = field(default_factory=list)

    def summary(self) -> str:
        """
        概述：
            执行`ComparisonReport.summary`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if self.total_keys == 0:
            return f"Task {self.task_id}: No keys to compare"
        match_rate = (self.matched_keys / self.total_keys) * 100
        return f"Task {self.task_id}: {self.matched_keys}/{self.total_keys} keys matched ({match_rate:.1f}%)"

    def to_dict(self) -> dict:
        """
        概述：
            执行`ComparisonReport.to_dict`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        return {
            "task_id": self.task_id,
            "total_keys": self.total_keys,
            "matched_keys": self.matched_keys,
            "mismatched_keys": self.mismatched_keys,
            "missing_in_production": self.missing_in_production,
            "missing_in_dry_run": self.missing_in_dry_run,
            "details": [d.to_dict() for d in self.details],
            "summary": self.summary(),
        }

    def to_markdown(self) -> str:
        """
        概述：
            执行`ComparisonReport.to_markdown`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        lines = [
            f"# Comparison Report: {self.task_id}",
            "",
            "## Summary",
            "",
            f"- **Total keys**: {self.total_keys}",
            f"- **Matched**: {self.matched_keys}",
            f"- **Mismatched**: {self.mismatched_keys}",
            f"- **Missing in production**: {', '.join(self.missing_in_production) or 'None'}",
            f"- **Missing in dry-run**: {', '.join(self.missing_in_dry_run) or 'None'}",
            "",
            "## Details",
            "",
        ]

        if self.details:
            lines.append("| Key | Match | Details |")
            lines.append("|-----|-------|---------|")
            for d in self.details:
                match_str = "✅" if d.match else "❌"
                details_str = d.diff_details or "-"
                lines.append(f"| {d.key} | {match_str} | {details_str} |")
        else:
            lines.append("No comparison details available.")

        lines.append("")
        return "\n".join(lines)
