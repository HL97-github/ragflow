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
通用 CRUD 基类（api/db/services/common_service.py）
================================================================================

【这个文件是干什么的？】
  所有 *Service 的父类：query/insert/update/delete、死锁重试、连接上下文。

【在项目中的角色】
  api/db/services/ 业务数据访问层。

【几个初学者需要知道的概念】
  先读 CommonService，再读具体子类

【谁调用它？】
  各 services/*.py 子类
================================================================================
"""


import logging
import time
from datetime import datetime
from functools import wraps

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import peewee
from peewee import InterfaceError, OperationalError

from api.db.db_models import DB
from common.misc_utils import get_uuid
from common.time_utils import current_timestamp, datetime_format


def _is_deadlock_error(exc: OperationalError) -> bool:
    """判断 MySQL 错误码 1213 是否为死锁。"""
    return isinstance(exc, OperationalError) and bool(getattr(exc, "args", ())) and exc.args[0] == 1213


def retry_deadlock_operation(max_retries=3, retry_delay=0.1):
    """
    装饰器：遇到数据库死锁时自动重试整个函数（指数退避）。

    参数 max_retries: 最大重试次数；retry_delay: 首次等待秒数。
    """

    def decorator(func):
        """构造装饰器函数。"""
        @wraps(func)
        def wrapper(*args, **kwargs):
            """执行包装后的函数调用。"""
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except OperationalError as e:
                    if not _is_deadlock_error(e) or attempt >= max_retries - 1:
                        raise
                    current_delay = retry_delay * (2**attempt)
                    logging.warning(
                        "%s failed due to DB deadlock, retrying (%s/%s): %s",
                        func.__qualname__,
                        attempt + 1,
                        max_retries,
                        e,
                    )
                    time.sleep(current_delay)

        return wrapper

    return decorator


def retry_db_operation(func):
    """装饰器：连接闪断等 OperationalError/InterfaceError 时自动重试（tenacity）。"""
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((InterfaceError, OperationalError)),
        before_sleep=lambda retry_state: print(f"RETRY {retry_state.attempt_number} TIMES"),
        reraise=True,
    )
    def wrapper(*args, **kwargs):

        """执行包装后的函数调用。"""
        return func(*args, **kwargs)

    return wrapper


class CommonService:
    """
    所有业务 Service 的基类，封装标准 CRUD 与批量操作。

    子类必须设置 model = 对应的 Peewee Model 类。
    方法均带 @DB.connection_context() 保证连接上下文。

    （以下为原英文说明保留要点）Base service class that provides common database operations.

    该类是应用中所有 Service 类的基础，
    实现了标准 CRUD 操作和常见数据库查询模式。
    它使用 Peewee ORM 与数据库交互，并提供统一的
    数据库操作接口，供所有派生 Service 类复用。

    属性：
        model: 当前服务操作的 Peewee 模型类，必须由子类设置。
    """

    model = None

    @classmethod
    @DB.connection_context()
    def query(cls, cols=None, reverse=None, order_by=None, **kwargs):
        """执行数据库查询，并支持可选的字段选择与排序。

        该方法提供了一种灵活的数据库查询方式，支持多种过滤条件
        和排序选项，支持字段选择、排序方向控制以及
        额外过滤条件。

        Args:
            cols (list, optional): 要选择的字段名列表；若为 None，则选择全部字段。
            reverse (bool, optional): True 表示降序，False 表示升序。
            order_by (str, optional): 排序字段名。
            **kwargs: 以关键字参数形式传入的额外过滤条件。

        Returns:
            peewee.ModelSelect: 包含匹配记录的查询结果。
        """
        return cls.model.query(cols=cols, reverse=reverse, order_by=order_by, **kwargs)

    @classmethod
    @DB.connection_context()
    def get_all(cls, cols=None, reverse=None, order_by=None):
        """从数据库中取回所有记录，并支持可选字段选择和排序。

        该方法从模型对应的数据表中获取所有记录，支持
        字段选择和结果排序。如果未指定 order_by 且设置了 reverse，
        则默认按 create_time 排序。

        Args:
            cols (list, optional): 要选择的字段名列表；若为 None，则选择全部字段。
            reverse (bool, optional): True 表示降序，False 表示升序。
            order_by (str, optional): 排序字段名。 Defaults to 'create_time' if reverse is specified.

        Returns:
            peewee.ModelSelect: 包含所有匹配记录的查询对象。
        """
        if cols:
            query_records = cls.model.select(*cols)
        else:
            query_records = cls.model.select()
        if reverse is not None:
            if not order_by or not hasattr(cls.model, order_by):
                order_by = "create_time"
            if reverse is True:
                query_records = query_records.order_by(cls.model.getter_by(order_by).desc())
            elif reverse is False:
                query_records = query_records.order_by(cls.model.getter_by(order_by).asc())
        return query_records

    @classmethod
    @DB.connection_context()
    def get(cls, **kwargs):
        """获取一条符合给定条件的记录。

        该方法从数据库中取回一条符合指定
        过滤条件的记录。

        Args:
            **kwargs: 以关键字参数形式给出的过滤条件。

        Returns:
            Model instance: 唯一匹配的记录。

        Raises:
            peewee.DoesNotExist: 当未找到匹配记录时抛出。
        """
        return cls.model.get(**kwargs)

    @classmethod
    @DB.connection_context()
    def get_or_none(cls, **kwargs):
        """获取一条记录；若不存在则返回 None。

        该方法尝试取回一条符合给定条件的记录，
        若未命中则返回 None，而不是抛异常。

        Args:
            **kwargs: 以关键字参数形式给出的过滤条件。

        Returns:
            Model instance or None: 若找到则返回记录，否则返回 None。
        """
        try:
            return cls.model.get(**kwargs)
        except peewee.DoesNotExist:
            return None

    @classmethod
    @DB.connection_context()
    def save(cls, **kwargs):
        """向数据库保存一条新记录。

        该方法使用传入字段值在数据库中创建新记录，
        强制执行插入而不是更新。

        Args:
            **kwargs: 记录字段值，按关键字参数传入。

        Returns:
            Model instance: 创建后的记录对象。
        """
        sample_obj = cls.model(**kwargs).save(force_insert=True)
        return sample_obj

    @classmethod
    @DB.connection_context()
    def insert(cls, **kwargs):
        """插入一条新记录，并自动填充 ID 与时间戳。

        该方法会创建一条新记录，并自动生成 ID 与时间戳字段。
        会负责填充 create_time、create_date、update_time 和 update_date。

        Args:
            **kwargs: 记录字段值，按关键字参数传入。

        Returns:
            Model instance: The newly created record object.
        """
        if "id" not in kwargs:
            kwargs["id"] = get_uuid()
        timestamp = current_timestamp()
        cur_datetime = datetime_format(datetime.now())
        kwargs["create_time"] = timestamp
        kwargs["create_date"] = cur_datetime
        kwargs["update_time"] = timestamp
        kwargs["update_date"] = cur_datetime
        sample_obj = cls.model(**kwargs).save(force_insert=True)
        return sample_obj

    @classmethod
    @DB.connection_context()
    def insert_many(cls, data_list, batch_size=100):
        """分批插入多条记录。

        该方法通过批处理高效地向数据库插入多条记录。
        它会自动为所有记录设置创建时间戳。

        Args:
            data_list (list): List of dictionaries containing record data to insert.
            batch_size (int, optional): 每批插入的记录数，默认 100。
        """
        current_ts = current_timestamp()
        current_datetime = datetime_format(datetime.now())
        with DB.atomic():
            for d in data_list:
                d["create_time"] = current_ts
                d["create_date"] = current_datetime
                d["update_time"] = current_ts
                d["update_date"] = current_datetime

            for i in range(0, len(data_list), batch_size):
                cls.model.insert_many(data_list[i : i + batch_size]).execute()

    @classmethod
    @DB.connection_context()
    def update_many_by_id(cls, data_list):
        """按 ID 批量更新多条记录。

        该方法根据记录 ID 批量更新数据库中的多条记录。
        它会自动更新每条记录的 update_time 和 update_date 字段。

        Args:
            data_list (list): 包含待更新记录数据的字典列表。
                             每个字典都必须包含 `id` 字段。
        """

        timestamp = current_timestamp()
        cur_datetime = datetime_format(datetime.now())
        for data in data_list:
            data["update_time"] = timestamp
            data["update_date"] = cur_datetime
        with DB.atomic():
            for data in data_list:
                cls.model.update(data).where(cls.model.id == data["id"]).execute()

    @classmethod
    @DB.connection_context()
    @retry_db_operation
    def update_by_id(cls, pid, data):
        # 按 ID 更新单条记录
        # 参数：
        #     pid: 记录 ID
        #     data: 更新后的字段值
        # 返回：
        #     更新的记录数
        """更新byid。"""
        data["update_time"] = current_timestamp()
        data["update_date"] = datetime_format(datetime.now())
        num = cls.model.update(data).where(cls.model.id == pid).execute()
        return num

    @classmethod
    @DB.connection_context()
    def get_by_id(cls, pid):
        # 按 ID 获取记录
        # 参数：
        #     pid: 记录 ID
        # 返回：
        #     (success, record) 元组
        """获取byid。"""
        try:
            obj = cls.model.get_or_none(cls.model.id == pid)
            if obj:
                return True, obj
        except Exception:
            pass
        return False, None

    @classmethod
    @DB.connection_context()
    def get_by_ids(cls, pids, cols=None):
        # 按多个 ID 获取记录
        # 参数：
        #     pids: 记录 ID 列表
        #     cols: 要选择的字段列表
        # 返回：
        #     匹配记录的查询对象
        """获取byids。"""
        if cols:
            objs = cls.model.select(*cols)
        else:
            objs = cls.model.select()
        return objs.where(cls.model.id.in_(pids))

    @classmethod
    @DB.connection_context()
    def delete_by_id(cls, pid):
        # 按 ID 删除记录
        # 参数：
        #     pid: 记录 ID
        # 返回：
        #     删除的记录数

        """删除byid。"""
        return cls.model.delete().where(cls.model.id == pid).execute()

    @classmethod
    @DB.connection_context()
    def delete_by_ids(cls, pids):
        # 按多个 ID 删除记录
        # 参数：
        #     pids: 记录 ID 列表
        # 返回：
        #     删除的记录数
        """删除byids。"""
        with DB.atomic():
            res = cls.model.delete().where(cls.model.id.in_(pids)).execute()
            return res

    @classmethod
    @DB.connection_context()
    def filter_delete(cls, filters):
        # 删除符合给定过滤条件的记录
        # 参数：
        #     filters: 过滤条件列表
        # 返回：
        #     删除的记录数
        """过滤delete。"""
        with DB.atomic():
            num = cls.model.delete().where(*filters).execute()
            return num

    @classmethod
    @DB.connection_context()
    def filter_update(cls, filters, update_data):
        # 更新符合给定过滤条件的记录
        # 参数：
        #     filters: 过滤条件列表
        #     update_data: 更新后的字段值
        # 返回：
        #     更新的记录数
        """过滤update。"""
        with DB.atomic():
            return cls.model.update(update_data).where(*filters).execute()

    @staticmethod
    def cut_list(tar_list, n):
        # 按大小 n 将列表切分为多个分块
        # 参数：
        #     tar_list: 待切分列表
        #     n: 分块大小
        # 返回：
        #     包含各分块的元组列表
        """处理cutlist。"""
        length = len(tar_list)
        arr = range(length)
        result = [tuple(tar_list[x : (x + n)]) for x in arr[::n]]
        return result

    @classmethod
    @DB.connection_context()
    def filter_scope_list(cls, in_key, in_filters_list, filters=None, cols=None):
        # 按 IN 条件获取记录，并支持可选字段选择
        # 参数：
        #     in_key: IN 条件对应的字段名
        #     in_filters_list: IN 条件的取值列表
        #     filters: 额外过滤条件
        #     cols: 要选择的字段列表
        # 返回：
        #     匹配记录列表
        """过滤scopelist。"""
        in_filters_tuple_list = cls.cut_list(in_filters_list, 20)
        if not filters:
            filters = []
        res_list = []
        if cols:
            for i in in_filters_tuple_list:
                query_records = cls.model.select(*cols).where(getattr(cls.model, in_key).in_(i), *filters)
                if query_records:
                    res_list.extend([query_record for query_record in query_records])
        else:
            for i in in_filters_tuple_list:
                query_records = cls.model.select().where(getattr(cls.model, in_key).in_(i), *filters)
                if query_records:
                    res_list.extend([query_record for query_record in query_records])
        return res_list
