"""
================================================================================
把不同类型的 Connector 包装成统一的运行接口，并负责批处理、Checkpoint 输出整理和异常增强日志。
================================================================================

【这个文件是干什么的？】
  把不同类型的 Connector 包装成统一的运行接口，并负责批处理、Checkpoint 输出整理和异常增强日志。

【在项目中的角色】
  它位于“具体 Connector”与“上层索引任务编排器”之间，屏蔽不同接口形态的差异。

【几个初学者需要知道的概念】
  - 有些 Connector 按时间窗口轮询，有些按 Checkpoint 断点续跑。
  - Runner 的职责不是抓数据本身，而是把抓取结果整理成上层容易消费的统一格式。
  - ConnectorFailure 代表单个对象失败，不一定意味着整个任务要立刻停止。

【谁调用它？】
  上层索引任务执行入口，以及需要统一消费不同 Connector 输出的编排逻辑。
================================================================================
"""

import sys
import time
import logging
from collections.abc import Generator
from datetime import datetime
from typing import Generic
from typing import TypeVar
from common.data_source.interfaces import (
    BaseConnector,
    CheckpointedConnector,
    CheckpointedConnectorWithPermSync,
    CheckpointOutput,
    LoadConnector,
    PollConnector,
)
from common.data_source.models import ConnectorCheckpoint, ConnectorFailure, Document


TimeRange = tuple[datetime, datetime]

CT = TypeVar("CT", bound=ConnectorCheckpoint)


def batched_doc_ids(
    checkpoint_connector_generator: CheckpointOutput[CT],
    batch_size: int,
) -> Generator[set[str], None, None]:
    batch: set[str] = set()
    for document, failure, next_checkpoint in CheckpointOutputWrapper[CT]()(checkpoint_connector_generator):
        if document is not None:
            batch.add(document.id)
        elif failure and failure.failed_document and failure.failed_document.document_id:
            batch.add(failure.failed_document.document_id)

        if len(batch) >= batch_size:
            yield batch
            batch = set()
    if len(batch) > 0:
        yield batch


class CheckpointOutputWrapper(Generic[CT]):
    """
    对 `CheckpointOutput` 生成器做一层包装，把输出整理成更容易消费的格式。
    这种 Connector 原生格式对实现者更友好，例如它强制要求只返回一个新的 checkpoint，
    且该 checkpoint 必须出现在生成器末尾，因此这里需要转换成上层更顺手的三元组格式。
    """

    def __init__(self) -> None:
        self.next_checkpoint: CT | None = None

    def __call__(
        self,
        checkpoint_connector_generator: CheckpointOutput[CT],
    ) -> Generator[
        tuple[Document | None, ConnectorFailure | None, CT | None],
        None,
        None,
    ]:
        # 取出生成器最终的 return 值，并保存到 `next_checkpoint`。
        def _inner_wrapper(
            checkpoint_connector_generator: CheckpointOutput[CT],
        ) -> CheckpointOutput[CT]:
            self.next_checkpoint = yield from checkpoint_connector_generator
            return self.next_checkpoint  # not used

        for document_or_failure in _inner_wrapper(checkpoint_connector_generator):
            if isinstance(document_or_failure, Document):
                yield document_or_failure, None, None
            elif isinstance(document_or_failure, ConnectorFailure):
                yield None, document_or_failure, None
            else:
                raise ValueError(f"Invalid document_or_failure type: {type(document_or_failure)}")

        if self.next_checkpoint is None:
            raise RuntimeError("Checkpoint is None. This should never happen - the connector should always return a checkpoint.")

        yield None, None, self.next_checkpoint


class ConnectorRunner(Generic[CT]):
    """
    负责：
        - 批量聚合输出
        - 补充异常日志
        - 把不同类型的 Connector 统一成单一接口
    """

    def __init__(
        self,
        connector: BaseConnector,
        batch_size: int,
        # cannot be True for non-checkpointed connectors
        include_permissions: bool,
        time_range: TimeRange | None = None,
    ):
        if not isinstance(connector, CheckpointedConnector) and include_permissions:
            raise ValueError("include_permissions cannot be True for non-checkpointed connectors")

        self.connector = connector
        self.time_range = time_range
        self.batch_size = batch_size
        self.include_permissions = include_permissions

        self.doc_batch: list[Document] = []

    def run(
        self, checkpoint: CT
    ) -> Generator[
        tuple[list[Document] | None, ConnectorFailure | None, CT | None],
        None,
        None,
    ]:
        """在执行 Connector 时补充更详细的异常日志。"""
        try:
            if isinstance(self.connector, CheckpointedConnector):
                if self.time_range is None:
                    raise ValueError("time_range is required for CheckpointedConnector")

                start = time.monotonic()
                if self.include_permissions:
                    if not isinstance(self.connector, CheckpointedConnectorWithPermSync):
                        raise ValueError("Connector does not support permission syncing")
                    load_from_checkpoint = self.connector.load_from_checkpoint_with_perm_sync
                else:
                    load_from_checkpoint = self.connector.load_from_checkpoint
                checkpoint_connector_generator = load_from_checkpoint(
                    start=self.time_range[0].timestamp(),
                    end=self.time_range[1].timestamp(),
                    checkpoint=checkpoint,
                )
                next_checkpoint: CT | None = None
                # this is guaranteed to always run at least once with next_checkpoint being non-None
                for document, failure, next_checkpoint in CheckpointOutputWrapper[CT]()(checkpoint_connector_generator):
                    if document is not None and isinstance(document, Document):
                        self.doc_batch.append(document)

                    if failure is not None:
                        yield None, failure, None

                    if len(self.doc_batch) >= self.batch_size:
                        yield self.doc_batch, None, None
                        self.doc_batch = []

                # yield remaining documents
                if len(self.doc_batch) > 0:
                    yield self.doc_batch, None, None
                    self.doc_batch = []

                yield None, None, next_checkpoint

                logging.debug(f"Connector took {time.monotonic() - start} seconds to get to the next checkpoint.")

            else:
                finished_checkpoint = self.connector.build_dummy_checkpoint()
                finished_checkpoint.has_more = False

                if isinstance(self.connector, PollConnector):
                    if self.time_range is None:
                        raise ValueError("time_range is required for PollConnector")

                    for document_batch in self.connector.poll_source(
                        start=self.time_range[0].timestamp(),
                        end=self.time_range[1].timestamp(),
                    ):
                        yield document_batch, None, None

                    yield None, None, finished_checkpoint
                elif isinstance(self.connector, LoadConnector):
                    for document_batch in self.connector.load_from_state():
                        yield document_batch, None, None

                    yield None, None, finished_checkpoint
                else:
                    raise ValueError(f"Invalid connector. type: {type(self.connector)}")
        except Exception:
            exc_type, _, exc_traceback = sys.exc_info()

            # Traverse the traceback to find the last frame where the exception was raised
            tb = exc_traceback
            if tb is None:
                logging.error("No traceback found for exception")
                raise

            while tb.tb_next:
                tb = tb.tb_next  # Move to the next frame in the traceback

            # Get the local variables from the frame where the exception occurred
            local_vars = tb.tb_frame.f_locals
            local_vars_str = "\n".join(f"{key}: {value}" for key, value in local_vars.items())
            logging.error(f"Error in connector. type: {exc_type};\nlocal_vars below -> \n{local_vars_str[:1024]}")
            raise
