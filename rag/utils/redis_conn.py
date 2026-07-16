#
# 版权所有 2025 The InfiniFlow Authors。保留所有权利。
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
  封装 `redis_conn` 对应的外部连接、检索或存储访问能力。
  - 统一底层客户端初始化、健康检查与读写接口。
  - 为上层 RAG 流程提供稳定的连接封装。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`RedisMsg`、`RedisDB`、`RedisDistributedLock`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import asyncio
import logging
import json
import uuid

import valkey as redis
from common.decorator import singleton
from common import settings
from valkey.lock import Lock

REDIS = {}
try:
    REDIS = settings.decrypt_database_config(name="redis")
except Exception:
    try:
        REDIS = settings.get_base_config("redis", {})
    except Exception:
        REDIS = {}


class RedisMsg:
    """
    概述：
        封装类 `RedisMsg` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    def __init__(self, consumer, queue_name, group_name, msg_id, message):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        - `consumer`：参数 `consumer`，含义以当前调用链约定为准。
        - `queue_name`：队列名称。
        - `group_name`：消费组名称。
        - `msg_id`：`msg_id` 对应的标识符。
        - `message`：消息体。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        self.__consumer = consumer
        self.__queue_name = queue_name
        self.__group_name = group_name
        self.__msg_id = msg_id
        self.__message = json.loads(message["message"])

    def ack(self):
        """
        概述：
            执行`RedisMsg.ack`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            self.__consumer.xack(self.__queue_name, self.__group_name, self.__msg_id)
            return True
        except Exception as e:
            logging.warning("[EXCEPTION]ack" + str(self.__queue_name) + "||" + str(e))
        return False

    def get_message(self):
        """
        概述：
            获取`RedisMsg.get_message`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return self.__message

    def get_msg_id(self):
        """
        概述：
            获取`RedisMsg.get_msg_id`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return self.__msg_id


@singleton
class RedisDB:
    """
    概述：
        封装类 `RedisDB` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    lua_delete_if_equal = None
    lua_token_bucket = None
    LUA_DELETE_IF_EQUAL_SCRIPT = """
        local current_value = redis.call('get', KEYS[1])
        if current_value and current_value == ARGV[1] then
            redis.call('del', KEYS[1])
            return 1
        end
        return 0
    """

    LUA_TOKEN_BUCKET_SCRIPT = """
        -- KEYS[1] = rate limit key
        -- ARGV[1] = capacity
        -- ARGV[2] = rate
        -- ARGV[3] = now
        -- ARGV[4] = cost

        local key       = KEYS[1]
        local capacity  = tonumber(ARGV[1])
        local rate      = tonumber(ARGV[2])
        local now       = tonumber(ARGV[3])
        local cost      = tonumber(ARGV[4])

        local data = redis.call("HMGET", key, "tokens", "timestamp")
        local tokens = tonumber(data[1])
        local last_ts = tonumber(data[2])

        if tokens == nil then
            tokens = capacity
            last_ts = now
        end

        local delta = math.max(0, now - last_ts)
        tokens = math.min(capacity, tokens + delta * rate)

        if tokens < cost then
            return {0, tokens}
        end

        tokens = tokens - cost

        redis.call("HMSET", key,
            "tokens", tokens,
            "timestamp", now
        )

        redis.call("EXPIRE", key, math.ceil(capacity / rate * 2))

        return {1, tokens}
    """

    def __init__(self):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        self.REDIS = None
        self.config = REDIS
        self.__open__()

    def register_scripts(self) -> None:
        """
        概述：
            执行`RedisDB.register_scripts`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        cls = self.__class__
        client = self.REDIS
        cls.lua_delete_if_equal = client.register_script(cls.LUA_DELETE_IF_EQUAL_SCRIPT)
        cls.lua_token_bucket = client.register_script(cls.LUA_TOKEN_BUCKET_SCRIPT)

    def __open__(self):
        """
        概述：
            执行`RedisDB.__open__`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            conn_params = {
                "host": self.config["host"].split(":")[0],
                "port": int(self.config.get("host", ":6379").split(":")[1]),
                "db": int(self.config.get("db", 1)),
                "decode_responses": True,
            }
            username = self.config.get("username")
            if username:
                conn_params["username"] = username
            password = self.config.get("password")
            if password:
                conn_params["password"] = password

            self.REDIS = redis.StrictRedis(**conn_params)

            self.register_scripts()
        except Exception as e:
            logging.warning(f"Redis can't be connected. Error: {str(e)}")
        return self.REDIS

    def health(self):
        """
        概述：
            执行`RedisDB.health`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        self.REDIS.ping()
        a, b = "xx", "yy"
        self.REDIS.set(a, b, 3)

        if self.REDIS.get(a) == b:
            return True
        return False

    def info(self):
        """
        概述：
            执行`RedisDB.info`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        info = self.REDIS.info()
        return {
            "redis_version": info["redis_version"],
            "server_mode": info["server_mode"] if "server_mode" in info else info.get("redis_mode", ""),
            "used_memory": info["used_memory_human"],
            "total_system_memory": info["total_system_memory_human"],
            "mem_fragmentation_ratio": info["mem_fragmentation_ratio"],
            "connected_clients": info["connected_clients"],
            "blocked_clients": info["blocked_clients"],
            "instantaneous_ops_per_sec": info["instantaneous_ops_per_sec"],
            "total_commands_processed": info["total_commands_processed"],
        }

    def is_alive(self):
        """
        概述：
            判断`RedisDB.is_alive`对应的条件是否成立。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回布尔值，用于表示条件是否成立。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return self.REDIS is not None

    def exist(self, k):
        """
        概述：
            执行`RedisDB.exist`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `k`：参数 `k`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if not self.REDIS:
            return None
        try:
            return self.REDIS.exists(k)
        except Exception as e:
            logging.warning("RedisDB.exist got exception: %s", str(e))
            self.__open__()

    def get(self, k):
        """
        概述：
            执行`RedisDB.get`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `k`：参数 `k`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if not self.REDIS:
            return None
        try:
            return self.REDIS.get(k)
        except Exception as e:
            logging.warning("RedisDB.get got exception: %s", str(e))
            self.__open__()

    def mget(self, keys):
        """
        概述：
            执行`RedisDB.mget`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `keys`：参数 `keys`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if not self.REDIS:
            return [None] * len(keys)
        try:
            return self.REDIS.mget(keys)
        except Exception as e:
            logging.warning("RedisDB.mget got exception: %s", str(e))
            self.__open__()
        return [None] * len(keys)

    def set_obj(self, k, obj, exp=3600):
        """
        概述：
            设置`RedisDB.set_obj`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `k`：参数 `k`，含义以当前调用链约定为准。
        - `obj`：参数 `obj`，含义以当前调用链约定为准。
        - `exp`：参数 `exp`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            self.REDIS.set(k, json.dumps(obj, ensure_ascii=False), exp)
            return True
        except Exception as e:
            logging.warning("RedisDB.set_obj got exception: %s", str(e))
            self.__open__()
        return False

    def set(self, k, v, exp=3600):
        """
        概述：
            执行`RedisDB.set`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `k`：参数 `k`，含义以当前调用链约定为准。
        - `v`：参数 `v`，含义以当前调用链约定为准。
        - `exp`：参数 `exp`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            self.REDIS.set(k, v, exp)
            return True
        except Exception as e:
            logging.warning("RedisDB.set got exception: %s", str(e))
            self.__open__()
        return False

    def set_if_absent(self, k, v, exp=3600):
        """
        概述：
            设置`RedisDB.set_if_absent`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `k`：参数 `k`，含义以当前调用链约定为准。
        - `v`：参数 `v`，含义以当前调用链约定为准。
        - `exp`：参数 `exp`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            return bool(self.REDIS.set(k, v, exp, nx=True))
        except Exception as e:
            logging.warning("RedisDB.set_if_absent " + str(k) + " got exception: " + str(e))
            self.__open__()
        return False

    def sadd(self, key: str, member: str):
        """
        概述：
            执行`RedisDB.sadd`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `member`：参数 `member`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            self.REDIS.sadd(key, member)
            return True
        except Exception as e:
            logging.warning("RedisDB.sadd got exception: %s", str(e))
            self.__open__()
        return False

    def srem(self, key: str, member: str):
        """
        概述：
            执行`RedisDB.srem`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `member`：参数 `member`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            self.REDIS.srem(key, member)
            return True
        except Exception as e:
            logging.warning("RedisDB.srem got exception: %s", str(e))
            self.__open__()
        return False

    def smembers(self, key: str):
        """
        概述：
            执行`RedisDB.smembers`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            res = self.REDIS.smembers(key)
            return res
        except Exception as e:
            logging.warning("RedisDB.smembers " + str(key) + " got exception: " + str(e))
            self.__open__()
        return None

    def zadd(self, key: str, member: str, score: float):
        """
        概述：
            执行`RedisDB.zadd`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `member`：参数 `member`，含义以当前调用链约定为准。
        - `score`：参数 `score`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            self.REDIS.zadd(key, {member: score})
            return True
        except Exception as e:
            logging.warning("RedisDB.zadd got exception: %s", str(e))
            self.__open__()
        return False

    def zcount(self, key: str, min: float, max: float):
        """
        概述：
            执行`RedisDB.zcount`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `min`：参数 `min`，含义以当前调用链约定为准。
        - `max`：参数 `max`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            res = self.REDIS.zcount(key, min, max)
            return res
        except Exception as e:
            logging.warning("RedisDB.zcount got exception: %s", str(e))
            self.__open__()
        return 0

    def zpopmin(self, key: str, count: int):
        """
        概述：
            执行`RedisDB.zpopmin`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `count`：参数 `count`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            res = self.REDIS.zpopmin(key, count)
            return res
        except Exception as e:
            logging.warning("RedisDB.zpopmin got exception: %s", str(e))
            self.__open__()
        return None

    def zrangebyscore(self, key: str, min: float, max: float):
        """
        概述：
            执行`RedisDB.zrangebyscore`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `min`：参数 `min`，含义以当前调用链约定为准。
        - `max`：参数 `max`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            res = self.REDIS.zrangebyscore(key, min, max)
            return res
        except Exception as e:
            logging.warning("RedisDB.zrangebyscore " + str(key) + " got exception: " + str(e))
            self.__open__()
        return None

    def zremrangebyscore(self, key: str, min: float, max: float):
        """
        概述：
            执行`RedisDB.zremrangebyscore`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `min`：参数 `min`，含义以当前调用链约定为准。
        - `max`：参数 `max`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            res = self.REDIS.zremrangebyscore(key, min, max)
            return res
        except Exception as e:
            logging.warning(f"RedisDB.zremrangebyscore {key} got exception: {e}")
            self.__open__()
        return 0

    def zcard(self, key: str):
        """
        概述：
            执行`RedisDB.zcard`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            res = self.REDIS.zcard(key)
            return res
        except Exception as e:
            logging.warning(f"RedisDB.zcard {key} got exception: {e}")
            self.__open__()
        return 0

    def incrby(self, key: str, increment: int):
        """
        概述：
            执行`RedisDB.incrby`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `increment`：参数 `increment`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return self.REDIS.incrby(key, increment)

    def decrby(self, key: str, decrement: int):
        """
        概述：
            执行`RedisDB.decrby`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `decrement`：参数 `decrement`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return self.REDIS.decrby(key, decrement)

    def generate_auto_increment_id(self, key_prefix: str = "id_generator", namespace: str = "default", increment: int = 1, ensure_minimum: int | None = None) -> int:
        """
        概述：
            执行`RedisDB.generate_auto_increment_id`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key_prefix`：参数 `key_prefix`，含义以当前调用链约定为准。
        - `namespace`：参数 `namespace`，含义以当前调用链约定为准。
        - `increment`：参数 `increment`，含义以当前调用链约定为准。
        - `ensure_minimum`：参数 `ensure_minimum`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        redis_key = f"{key_prefix}:{namespace}"

        try:
            # 说明：使用流水线 for atomicity。
            pipe = self.REDIS.pipeline()

            # 检查是否键 存在。
            pipe.exists(redis_key)

            # 说明：Get/Increment。
            if ensure_minimum is not None:
                # 说明：Ensure minimum 值。
                pipe.get(redis_key)
                results = pipe.execute()

                if results[0] == 0:  # 说明：键 doesn't exist。
                    start_id = max(1, ensure_minimum)
                    pipe.set(redis_key, start_id)
                    pipe.execute()
                    return start_id
                else:
                    current = int(results[1])
                    if current < ensure_minimum:
                        pipe.set(redis_key, ensure_minimum)
                        pipe.execute()
                        return ensure_minimum

            # 说明：Increment 操作。
            next_id = self.REDIS.incrby(redis_key, increment)

            # 说明：If it's the 首个 time, 设置 a reasonable initial 值。
            if next_id == increment:
                self.REDIS.set(redis_key, 1 + increment)
                return 1 + increment

            return next_id

        except Exception as e:
            logging.warning("RedisDB.generate_auto_increment_id got exception: " + str(e))
            self.__open__()
        return -1

    def get_or_create_secret_key(self, key_name: str, new_value: str) -> str:
        """
        概述：
            获取`RedisDB.get_or_create_secret_key`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key_name`：参数 `key_name`，含义以当前调用链约定为准。
        - `new_value`：需要写入的新值。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        # 说明：首个, try to 获取 the existing 键。
        existing_value = self.REDIS.get(key_name)
        if existing_value is not None:
            logging.debug("Retrieved existing key from Redis")
            return existing_value

        # 说明：使用SETNX to atomically 设置 the 键 only if it doesn't exist。
        # 说明：SETNX returns True if the 键 was 设置, False if it already existed。
        if self.REDIS.setnx(key_name, new_value):
            logging.info("Successfully created new secret key in Redis")
            return new_value

        # 说明：SETNX 失败, meaning another process created the 键 concurrently。
        # Retrieve and return that 键。
        final_key = self.REDIS.get(key_name)
        if final_key is None:
            # 说明：This should rarely happen, but 重试 if it does。
            logging.warning("Key disappeared during concurrent access, retrying...")
            return self.get_or_create_secret_key(key_name, new_value)

        logging.debug("Retrieved key created by another process")
        return final_key

    def transaction(self, key, value, exp=3600):
        """
        概述：
            执行`RedisDB.transaction`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `value`：参数 `value`，含义以当前调用链约定为准。
        - `exp`：参数 `exp`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            pipeline = self.REDIS.pipeline(transaction=True)
            pipeline.set(key, value, exp, nx=True)
            pipeline.execute()
            return True
        except Exception as e:
            logging.warning("RedisDB.transaction " + str(key) + " got exception: " + str(e))
            self.__open__()
        return False

    def queue_product(self, queue, message) -> bool:
        """
        概述：
            执行`RedisDB.queue_product`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `queue`：参数 `queue`，含义以当前调用链约定为准。
        - `message`：消息体。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        for _ in range(3):
            try:
                payload = {"message": json.dumps(message)}
                self.REDIS.xadd(queue, payload)
                return True
            except Exception as e:
                logging.exception("RedisDB.queue_product " + str(queue) + " got exception: " + str(e))
                self.__open__()
        return False

    def queue_consumer(self, queue_name, group_name, consumer_name, msg_id=b">") -> RedisMsg:
        """
        概述：
            执行`RedisDB.queue_consumer`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `queue_name`：队列名称。
        - `group_name`：消费组名称。
        - `consumer_name`：消费者名称。
        - `msg_id`：`msg_id` 对应的标识符。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        for _ in range(3):
            try:
                try:
                    group_info = self.REDIS.xinfo_groups(queue_name)
                    if not any(gi["name"] == group_name for gi in group_info):
                        self.REDIS.xgroup_create(queue_name, group_name, id="0", mkstream=True)
                except redis.exceptions.ResponseError as e:
                    if "no such key" in str(e).lower():
                        self.REDIS.xgroup_create(queue_name, group_name, id="0", mkstream=True)
                    elif "busygroup" in str(e).lower():
                        logging.warning("Group already exists, continue.")
                        pass
                    else:
                        raise

                args = {
                    "groupname": group_name,
                    "consumername": consumer_name,
                    "count": 1,
                    "block": 5,
                    "streams": {queue_name: msg_id},
                }
                messages = self.REDIS.xreadgroup(**args)
                if not messages:
                    return None
                stream, element_list = messages[0]
                if not element_list:
                    return None
                msg_id, payload = element_list[0]
                res = RedisMsg(self.REDIS, queue_name, group_name, msg_id, payload)
                return res
            except Exception as e:
                if str(e) == "no such key":
                    pass
                else:
                    logging.exception("RedisDB.queue_consumer " + str(queue_name) + " got exception: " + str(e))
                    self.__open__()
        return None

    def get_unacked_iterator(self, queue_names: list[str], group_name, consumer_name):
        """
        概述：
            获取`RedisDB.get_unacked_iterator`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `queue_names`：参数 `queue_names`，含义以当前调用链约定为准。
        - `group_name`：消费组名称。
        - `consumer_name`：消费者名称。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            for queue_name in queue_names:
                try:
                    group_info = self.REDIS.xinfo_groups(queue_name)
                except Exception as e:
                    if str(e) == "no such key":
                        logging.warning(f"RedisDB.get_unacked_iterator queue {queue_name} doesn't exist")
                        continue
                if not any(gi["name"] == group_name for gi in group_info):
                    logging.warning(f"RedisDB.get_unacked_iterator queue {queue_name} group {group_name} doesn't exist")
                    continue
                current_min = 0
                while True:
                    payload = self.queue_consumer(queue_name, group_name, consumer_name, current_min)
                    if not payload:
                        break
                    current_min = payload.get_msg_id()
                    logging.info(f"RedisDB.get_unacked_iterator {queue_name} {consumer_name} {current_min}")
                    yield payload
        except Exception:
            logging.exception("RedisDB.get_unacked_iterator got exception: ")
            self.__open__()

    def get_pending_msg(self, queue, group_name):
        """
        概述：
            获取`RedisDB.get_pending_msg`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `queue`：参数 `queue`，含义以当前调用链约定为准。
        - `group_name`：消费组名称。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            messages = self.REDIS.xpending_range(queue, group_name, "-", "+", 10)
            return messages
        except Exception as e:
            if "No such key" not in (str(e) or ""):
                logging.warning("RedisDB.get_pending_msg " + str(queue) + " got exception: " + str(e))
        return []

    def requeue_msg(self, queue: str, group_name: str, msg_id: str):
        """
        概述：
            执行`RedisDB.requeue_msg`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `queue`：参数 `queue`，含义以当前调用链约定为准。
        - `group_name`：消费组名称。
        - `msg_id`：`msg_id` 对应的标识符。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        for _ in range(3):
            try:
                messages = self.REDIS.xrange(queue, msg_id, msg_id)
                if messages:
                    self.REDIS.xadd(queue, messages[0][1])
                    self.REDIS.xack(queue, group_name, msg_id)
            except Exception as e:
                logging.warning("RedisDB.get_pending_msg " + str(queue) + " got exception: " + str(e))
                self.__open__()

    def queue_info(self, queue, group_name) -> dict | None:
        """
        概述：
            执行`RedisDB.queue_info`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `queue`：参数 `queue`，含义以当前调用链约定为准。
        - `group_name`：消费组名称。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        for _ in range(3):
            try:
                groups = self.REDIS.xinfo_groups(queue)
                for group in groups:
                    if group["name"] == group_name:
                        return group
            except Exception as e:
                logging.warning("RedisDB.queue_info " + str(queue) + " got exception: " + str(e))
                self.__open__()
        return None

    def delete_if_equal(self, key: str, expected_value: str) -> bool:
        """
        概述：
            删除`RedisDB.delete_if_equal`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `expected_value`：参数 `expected_value`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        return bool(self.lua_delete_if_equal(keys=[key], args=[expected_value], client=self.REDIS))

    def delete(self, key) -> bool:
        """
        概述：
            执行`RedisDB.delete`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            self.REDIS.delete(key)
            return True
        except Exception as e:
            logging.warning("RedisDB.delete got exception: %s", str(e))
            self.__open__()
        return False


REDIS_CONN = RedisDB()


class RedisDistributedLock:
    """
    概述：
        封装类 `RedisDistributedLock` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    def __init__(self, lock_key, lock_value=None, timeout=10, blocking_timeout=1):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        - `lock_key`：参数 `lock_key`，含义以当前调用链约定为准。
        - `lock_value`：参数 `lock_value`，含义以当前调用链约定为准。
        - `timeout`：参数 `timeout`，含义以当前调用链约定为准。
        - `blocking_timeout`：参数 `blocking_timeout`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        self.lock_key = lock_key
        if lock_value:
            self.lock_value = lock_value
        else:
            self.lock_value = str(uuid.uuid4())
        self.timeout = timeout
        self.lock = Lock(REDIS_CONN.REDIS, lock_key, timeout=timeout, blocking_timeout=blocking_timeout)

    def acquire(self):
        """
        概述：
            执行`RedisDistributedLock.acquire`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        REDIS_CONN.delete_if_equal(self.lock_key, self.lock_value)
        return self.lock.acquire(token=self.lock_value)

    async def spin_acquire(self):
        """
        概述：
            异步执行`RedisDistributedLock.spin_acquire`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        REDIS_CONN.delete_if_equal(self.lock_key, self.lock_value)
        while True:
            if self.lock.acquire(token=self.lock_value):
                break
            await asyncio.sleep(10)

    def release(self):
        """
        概述：
            执行`RedisDistributedLock.release`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        REDIS_CONN.delete_if_equal(self.lock_key, self.lock_value)
