#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""
================================================================================
数据库通用辅助函数（api/db/db_utils.py）
================================================================================

【这个文件是干什么的？】
  提供不绑具体业务表的常用数据库操作：批量插入、动态表名、
  「字典条件 → Peewee 表达式」、通用分页查询等。

【在 RAGFlow 中的位置】
  api/db 工具层；依赖 db_models 里的 DB 连接与 DataBaseModel。

【主要被谁调用？】
  - document_service / task_service（bulk_insert_into_db）
  - 需要按字典条件查表或动态建模型的代码

【阅读建议】
  先看 bulk_insert_into_db（写路径常用），再看 query_dict2expression + query_db（读路径）。
================================================================================
"""
import operator
from functools import reduce

from playhouse.pool import PooledMySQLDatabase

from common.time_utils import current_timestamp, timestamp_to_date

from api.db.db_models import DB, DataBaseModel


@DB.connection_context()
def bulk_insert_into_db(model, data_source, replace_on_conflict=False):
    """
    批量插入（每批最多 1000 行），并自动补齐 create/update 时间字段。

    replace_on_conflict=True 时：冲突则更新（保留 create_time/create_date）。
    MySQL 与其它库的 on_conflict 写法略有不同，这里分支处理。
    """
    DB.create_tables([model])

    # 给每条记录补时间戳；i 做微小偏移，避免同一毫秒内顺序混乱时完全相同
    for i, data in enumerate(data_source):
        current_time = current_timestamp() + i
        current_date = timestamp_to_date(current_time)
        if 'create_time' not in data:
            data['create_time'] = current_time
        data['create_date'] = timestamp_to_date(data['create_time'])
        data['update_time'] = current_time
        data['update_date'] = current_date

    # 冲突更新时要「保留」的字段（除了创建时间）
    preserve = tuple(data_source[0].keys() - {'create_time', 'create_date'})

    batch_size = 1000

    for i in range(0, len(data_source), batch_size):
        with DB.atomic():  # 一批一个事务
            query = model.insert_many(data_source[i:i + batch_size])
            if replace_on_conflict:
                if isinstance(DB, PooledMySQLDatabase):
                    query = query.on_conflict(preserve=preserve)
                else:
                    # PostgreSQL 等：需要指定冲突目标 id
                    query = query.on_conflict(conflict_target="id", preserve=preserve)
            query.execute()


def get_dynamic_db_model(base, job_id):
    """按 job_id 生成带表后缀的动态 Model 类（用于分表跟踪类场景）。"""
    return type(base.model(
        table_index=get_dynamic_tracking_table_index(job_id=job_id)))


def get_dynamic_tracking_table_index(job_id):
    """取 job_id 前 8 位作为动态表后缀。"""
    return job_id[:8]


def fill_db_model_object(model_object, human_model_dict):
    """
    用「人类可读字段名」字典填充 Model 实例。

    旧版字段曾有 f_ 前缀（f_name），这里兼容：若类上存在 f_xxx 则写入。
    """
    for k, v in human_model_dict.items():
        attr_name = 'f_%s' % k
        if hasattr(model_object.__class__, attr_name):
            setattr(model_object, attr_name, v)
    return model_object


# ----- 查询运算符映射（字典 → Peewee 表达式）-----
# 文档：https://docs.peewee-orm.com/en/latest/peewee/query_operators.html
supported_operators = {
    '==': operator.eq,
    '<': operator.lt,
    '<=': operator.le,
    '>': operator.gt,
    '>=': operator.ge,
    '!=': operator.ne,
    '<<': operator.lshift,
    '>>': operator.rshift,
    '%': operator.mod,
    '**': operator.pow,
    '^': operator.xor,
    '~': operator.inv,
}


def query_dict2expression(
        model: type[DataBaseModel], query: dict[str, bool | int | str | list | tuple]):
    """
    把 {"name": "a"} 或 {"age": (">=", 18)} 转成 Peewee 的 AND 表达式。

    字段名会自动加 f_ 前缀去 getattr(model, ...)。
    若运算符不在 supported_operators 里，则当作 Field 上的方法名调用（如 contains）。
    """
    expression = []

    for field, value in query.items():
        if not isinstance(value, (list, tuple)):
            value = ('==', value)
        op, *val = value

        field = getattr(model, f'f_{field}')
        value = supported_operators[op](
            field, val[0]) if op in supported_operators else getattr(
            field, op)(
            *val)
        expression.append(value)

    # reduce(iand, ...) ≡ expr1 & expr2 & ...
    return reduce(operator.iand, expression)


def query_db(model: type[DataBaseModel], limit: int = 0, offset: int = 0,
             query: dict = None, order_by: str | list | tuple | None = None):
    """
    通用查询：条件过滤 + 排序 + 可选分页，返回 (记录列表, 总条数)。

    order_by 默认 create_time 升序；也可传 ('name', 'desc')。
    """
    data = model.select()
    if query:
        data = data.where(query_dict2expression(model, query))
    count = data.count()

    if not order_by:
        order_by = 'create_time'
    if not isinstance(order_by, (list, tuple)):
        order_by = (order_by, 'asc')
    order_by, order = order_by
    order_by = getattr(model, f'f_{order_by}')
    order_by = getattr(order_by, order)()
    data = data.order_by(order_by)

    if limit > 0:
        data = data.limit(limit)
    if offset > 0:
        data = data.offset(offset)

    return list(data), count
