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
#
"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明 `cache_file_svr` 在解析任务执行器或数据源同步链路中的职责。
  - 负责服务进程、任务分发、同步执行或配套工具逻辑。
  - 与数据库、对象存储、检索引擎或上层服务协同工作。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`collect`、`main`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
import time
import traceback

from api.db.db_models import close_connection
from api.db.services.task_service import TaskService
from rag.utils.redis_conn import REDIS_CONN
from common import settings


def collect():
    """
    概述：
        执行`collect`相关逻辑。
    
    参数：
    - 无显式参数。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    doc_locations = TaskService.get_ongoing_doc_name()
    logging.debug(doc_locations)
    if len(doc_locations) == 0:
        time.sleep(1)
        return None
    return doc_locations


def main():
    """
    概述：
        执行`main`相关逻辑。
    
    参数：
    - 无显式参数。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    locations = collect()
    if not locations:
        return
    logging.info(f"TASKS: {len(locations)}")
    for kb_id, loc in locations:
        try:
            if REDIS_CONN.is_alive():
                try:
                    key = "{}/{}".format(kb_id, loc)
                    if REDIS_CONN.exist(key):
                        continue
                    file_bin = settings.STORAGE_IMPL.get(kb_id, loc)
                    REDIS_CONN.transaction(key, file_bin, 12 * 60)
                    logging.info("CACHE: {}".format(loc))
                except Exception as e:
                    logging.error(f"Error to get data from REDIS: {e}")
                    traceback.print_stack()
        except Exception as e:
            logging.error(f"Error to check REDIS connection: {e}")
            traceback.print_stack()


if __name__ == "__main__":
    while True:
        main()
        close_connection()
        time.sleep(1)
