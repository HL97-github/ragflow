#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
模块概述：
本模块收集 `test/unit_test/rag/graphrag/test_checkpoints.py` 的单元测试，围绕 `checkpoints` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from rag.graphrag import checkpoints


class _FakeRedisClient:
    """提供 `FakeRedisClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, conn):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.conn = conn
        self.expirations = {}
        self.scan_counts = []

    def expire(self, key, ttl):
        """执行 `expire` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.expirations[key] = ttl
        return True

    def pipeline(self, transaction=True):
        """执行 `pipeline` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        assert transaction is True
        return _FakeRedisPipeline(self.conn)

    def sscan_iter(self, key, count=None):
        """执行 `sscan iter` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.scan_counts.append((key, count))
        yield from self.conn.sets.get(key, set())


class _FakeRedisPipeline:
    """提供 `FakeRedisPipeline` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, conn):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.conn = conn
        self.commands = []

    def set(self, key, value, ex=None):
        """执行 `set` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.commands.append(("set", key, value, ex))
        return self

    def sadd(self, key, member):
        """执行 `sadd` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.commands.append(("sadd", key, member))
        return self

    def expire(self, key, ttl):
        """执行 `expire` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.commands.append(("expire", key, ttl))
        return self

    def execute(self):
        """执行 `execute` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if self.conn.fail_pipeline:
            raise RuntimeError("redis transaction failed")
        for command in self.commands:
            match command:
                case ("set", key, value, ttl):
                    self.conn.values[key] = value
                    if ttl is not None:
                        self.conn.REDIS.expire(key, ttl)
                case ("sadd", key, member):
                    self.conn.sets.setdefault(key, set()).add(member)
                case ("expire", key, ttl):
                    self.conn.REDIS.expire(key, ttl)
        return [True] * len(self.commands)


class _FakeRedisConn:
    """提供 `FakeRedisConn` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.values = {}
        self.sets = {}
        self.REDIS = _FakeRedisClient(self)
        self.fail_set = False
        self.fail_pipeline = False

    def get(self, key):
        """执行 `get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self.values.get(key)

    def set(self, key, value, exp=3600):
        """执行 `set` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if self.fail_set:
            return False
        self.values[key] = value
        self.REDIS.expire(key, exp)
        return True

    def sadd(self, key, member):
        """执行 `sadd` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.sets.setdefault(key, set()).add(member)
        return True

    def smembers(self, key):
        """执行 `smembers` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise AssertionError("checkpoint code must use sscan_iter instead of smembers")

    def delete(self, key):
        """执行 `delete` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.values.pop(key, None)
        self.sets.pop(key, None)
        return True


@pytest.fixture
def fake_redis(monkeypatch):
    """提供 `伪造 redis` 的测试替身逻辑，减少外部依赖干扰。"""
    fake = _FakeRedisConn()
    monkeypatch.setattr(checkpoints, "REDIS_CONN", fake)
    return fake


@pytest.mark.p1
def test_checkpoint_keys_are_stable():
    """验证 `测试 checkpoint keys 会 stable` 场景的行为与断言结果保持一致。"""
    first = checkpoints.community_checkpoint_key("1", "2", ["B", "A"])
    second = checkpoints.community_checkpoint_key("1", "2", ["A", "B"])
    assert first == second

    pairs = [("alpha", "alfa"), ("beta", "bata")]
    reversed_pairs = list(reversed(pairs))
    assert checkpoints.resolution_checkpoint_key("entity", pairs) == checkpoints.resolution_checkpoint_key("entity", reversed_pairs)

    internally_reversed_pairs = [("alfa", "alpha"), ("bata", "beta")]
    assert checkpoints.resolution_checkpoint_key("entity", pairs) == checkpoints.resolution_checkpoint_key("entity", internally_reversed_pairs)


@pytest.mark.p1
@pytest.mark.asyncio
async def test_load_checkpoints_reads_redis_index(fake_redis, monkeypatch):
    """验证 `测试 加载 checkpoints reads redis index` 场景的行为与断言结果保持一致。"""
    await checkpoints.save_checkpoint("tenant-1", "kb-1", checkpoints.COMMUNITY_CHECKPOINT, "k1", {"value": 1})
    await checkpoints.save_checkpoint("tenant-1", "kb-1", checkpoints.COMMUNITY_CHECKPOINT, "k2", {"value": 2})
    await checkpoints.save_checkpoint("tenant-1", "kb-2", checkpoints.COMMUNITY_CHECKPOINT, "k3", {"value": 3})

    thread_pool_calls = []

    async def _fake_thread_pool_exec(func, *args, **kwargs):
        """提供 `伪造 thread pool exec` 的测试替身逻辑，减少外部依赖干扰。"""
        thread_pool_calls.append((func, args, kwargs))
        return func(*args, **kwargs)

    monkeypatch.setattr(checkpoints, "thread_pool_exec", _fake_thread_pool_exec)

    loaded = await checkpoints.load_checkpoints("tenant-1", "kb-1", checkpoints.COMMUNITY_CHECKPOINT, page_size=1)

    assert loaded == {"k1": {"value": 1}, "k2": {"value": 2}}
    assert thread_pool_calls == [
        (
            checkpoints._load_checkpoints_sync,
            ("tenant-1", "kb-1", checkpoints.COMMUNITY_CHECKPOINT, 1),
            {},
        )
    ]
    assert fake_redis.REDIS.scan_counts[-1] == (
        "graphrag:checkpoint:tenant-1:kb-1:graphrag_checkpoint_community:keys",
        1,
    )


@pytest.mark.p2
@pytest.mark.asyncio
async def test_save_checkpoint_degrades_on_redis_failure(fake_redis):
    """验证 `测试 save checkpoint degrades on redis failure` 场景的行为与断言结果保持一致。"""
    fake_redis.fail_pipeline = True

    saved = await checkpoints.save_checkpoint("tenant-1", "kb-1", checkpoints.RESOLUTION_CHECKPOINT, "key-1", {"ok": True})

    assert saved is False
    assert fake_redis.values == {}
    assert fake_redis.sets == {}


@pytest.mark.p2
@pytest.mark.asyncio
async def test_cleanup_checkpoints_deletes_redis_stage_keys(fake_redis):
    """验证 `测试 清理 checkpoints deletes redis stage keys` 场景的行为与断言结果保持一致。"""
    await checkpoints.save_checkpoint("tenant-1", "kb-1", checkpoints.RESOLUTION_CHECKPOINT, "k1", {"value": 1})
    await checkpoints.save_checkpoint("tenant-1", "kb-1", checkpoints.RESOLUTION_CHECKPOINT, "k2", {"value": 2})
    await checkpoints.save_checkpoint("tenant-1", "kb-1", checkpoints.COMMUNITY_CHECKPOINT, "k3", {"value": 3})

    cleaned = await checkpoints.cleanup_checkpoints("tenant-1", "kb-1", checkpoints.RESOLUTION_CHECKPOINT, page_size=1)

    assert cleaned is True
    assert await checkpoints.load_checkpoints("tenant-1", "kb-1", checkpoints.RESOLUTION_CHECKPOINT) == {}
    assert await checkpoints.load_checkpoints("tenant-1", "kb-1", checkpoints.COMMUNITY_CHECKPOINT) == {"k3": {"value": 3}}
    assert (
        "graphrag:checkpoint:tenant-1:kb-1:graphrag_checkpoint_resolution:keys",
        1,
    ) in fake_redis.REDIS.scan_counts
