"""
Operation-specific queues for concurrent CDP operations.

Per ROLLOUT.md v8 spec, EnvActor should use 4 separate queues to prevent
GPU starvation from navigation blocking screenshots:

| Queue           | Purpose              | Max Size |
|-----------------|---------------------|----------|
| navigate_queue  | Page navigation/load | 2        |
| screenshot_queue| Screenshot capture   | 4        |
| execute_queue   | Action execution     | 2        |
| eval_queue      | Reward/eval calls    | 2        |

This module provides the OperationDispatcher class that manages these queues
with concurrent asyncio workers, allowing operations of different types to
proceed in parallel.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional
import asyncio
import logging
import time

logger = logging.getLogger(__name__)


class OperationType(str, Enum):
    """Types of CDP operations for queue routing."""
    NAVIGATE = "navigate"
    SCREENSHOT = "screenshot"
    EXECUTE = "execute"
    EVAL = "eval"


@dataclass
class Operation:
    """
    A queued CDP operation.

    Attributes:
        op_type: Type of operation (determines which queue)
        payload: Operation-specific data (url, action, etc.)
        callback: Optional callback on completion
        priority: Lower = higher priority (for future use)
        created_at: Timestamp for latency tracking
        result_future: Future for awaiting result
    """
    op_type: OperationType
    payload: Dict[str, Any]
    callback: Optional[Callable] = None
    priority: int = 0
    created_at: float = field(default_factory=time.time)
    result_future: Optional[asyncio.Future] = None

    def __post_init__(self):
        # Create result_future lazily when there's a running loop
        if self.result_future is None:
            try:
                loop = asyncio.get_running_loop()
                self.result_future = loop.create_future()
            except RuntimeError:
                # No running loop yet - will be set in submit_and_wait
                pass


@dataclass
class QueueConfig:
    """
    Configuration for operation queues.

    Per ROLLOUT.md v8 spec:
    - navigate_max_size: 2
    - screenshot_max_size: 4 (higher for GPU pipelining)
    - execute_max_size: 2
    - eval_max_size: 2
    """
    navigate_max_size: int = 2
    screenshot_max_size: int = 4
    execute_max_size: int = 2
    eval_max_size: int = 2

    # Degradation policy
    drop_on_full: bool = True  # If False, block instead (not recommended)

    # Timeouts
    default_timeout_s: float = 30.0
    navigate_timeout_s: float = 60.0  # Navigation can be slow
    screenshot_timeout_s: float = 10.0
    execute_timeout_s: float = 30.0
    eval_timeout_s: float = 60.0


@dataclass
class DispatcherMetrics:
    """Metrics for OperationDispatcher."""
    submitted: Dict[OperationType, int] = field(
        default_factory=lambda: {op: 0 for op in OperationType}
    )
    dropped: Dict[OperationType, int] = field(
        default_factory=lambda: {op: 0 for op in OperationType}
    )
    completed: Dict[OperationType, int] = field(
        default_factory=lambda: {op: 0 for op in OperationType}
    )
    errors: Dict[OperationType, int] = field(
        default_factory=lambda: {op: 0 for op in OperationType}
    )
    total_latency_ms: Dict[OperationType, float] = field(
        default_factory=lambda: {op: 0.0 for op in OperationType}
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging/reporting."""
        return {
            "submitted": {k.value: v for k, v in self.submitted.items()},
            "dropped": {k.value: v for k, v in self.dropped.items()},
            "completed": {k.value: v for k, v in self.completed.items()},
            "errors": {k.value: v for k, v in self.errors.items()},
            "avg_latency_ms": {
                k.value: (self.total_latency_ms[k] / max(self.completed[k], 1))
                for k in OperationType
            },
        }


class OperationDispatcher:
    """
    Manages multiple operation queues for concurrent CDP operations.

    Allows screenshot capture to proceed even when navigation is in progress,
    preventing GPU starvation in the inference pipeline.

    Usage:
        dispatcher = OperationDispatcher(QueueConfig())
        dispatcher.start(execute_func)

        # Fire-and-forget
        dispatcher.submit(Operation(OperationType.SCREENSHOT, {}))

        # Wait for result
        result = await dispatcher.submit_and_wait(
            Operation(OperationType.NAVIGATE, {"url": "http://..."}),
            timeout=30.0
        )

        dispatcher.stop()
    """

    def __init__(self, config: Optional[QueueConfig] = None):
        """
        Initialize dispatcher with configuration.

        Args:
            config: Queue configuration (uses defaults if None)
        """
        self.config = config or QueueConfig()

        # Queues are created lazily in start() to avoid asyncio issues
        self._queues: Dict[OperationType, asyncio.Queue] = {}

        # Metrics
        self.metrics = DispatcherMetrics()

        # Worker tasks (one per queue)
        self._workers: Dict[OperationType, asyncio.Task] = {}
        self._running = False
        self._execute_func: Optional[Callable] = None

        logger.debug(
            f"OperationDispatcher initialized with queue sizes: "
            f"navigate={self.config.navigate_max_size}, "
            f"screenshot={self.config.screenshot_max_size}, "
            f"execute={self.config.execute_max_size}, "
            f"eval={self.config.eval_max_size}"
        )

    def submit(self, operation: Operation) -> bool:
        """
        Submit operation to appropriate queue. Fire-and-forget.

        Args:
            operation: Operation to submit

        Returns:
            True if queued successfully, False if dropped (queue full)
        """
        queue = self._queues.get(operation.op_type)
        if queue is None:
            logger.warning(f"Unknown operation type: {operation.op_type}")
            return False

        self.metrics.submitted[operation.op_type] += 1

        if queue.full():
            if self.config.drop_on_full:
                self.metrics.dropped[operation.op_type] += 1
                logger.debug(
                    f"Dropped {operation.op_type.value} operation (queue full)"
                )
                # Set exception on future if waiting
                if operation.result_future and not operation.result_future.done():
                    operation.result_future.set_exception(
                        RuntimeError(f"Operation dropped: {operation.op_type.value} queue full")
                    )
                return False
            # Else would block - not recommended for async
            self.metrics.dropped[operation.op_type] += 1
            return False

        try:
            queue.put_nowait(operation)
            logger.debug(
                f"Queued {operation.op_type.value} operation "
                f"(queue size: {queue.qsize()}/{queue.maxsize})"
            )
            return True
        except asyncio.QueueFull:
            # Race condition - queue filled between check and put
            self.metrics.dropped[operation.op_type] += 1
            if operation.result_future and not operation.result_future.done():
                operation.result_future.set_exception(
                    RuntimeError(f"Operation dropped: {operation.op_type.value} queue full")
                )
            return False

    async def submit_and_wait(
        self,
        operation: Operation,
        timeout: Optional[float] = None,
    ) -> Any:
        """
        Submit operation and wait for result.

        Args:
            operation: Operation to submit
            timeout: Timeout in seconds (uses config default if None)

        Returns:
            Operation result from execute function

        Raises:
            asyncio.TimeoutError: If timeout exceeded
            RuntimeError: If operation dropped or dispatcher not running
        """
        if not self._running:
            raise RuntimeError("OperationDispatcher not running")

        # Ensure we have a future
        if operation.result_future is None or operation.result_future.done():
            loop = asyncio.get_running_loop()
            operation.result_future = loop.create_future()

        # Determine timeout
        if timeout is None:
            timeout = {
                OperationType.NAVIGATE: self.config.navigate_timeout_s,
                OperationType.SCREENSHOT: self.config.screenshot_timeout_s,
                OperationType.EXECUTE: self.config.execute_timeout_s,
                OperationType.EVAL: self.config.eval_timeout_s,
            }.get(operation.op_type, self.config.default_timeout_s)

        # Submit
        if not self.submit(operation):
            raise RuntimeError(
                f"Operation {operation.op_type.value} dropped (queue full)"
            )

        # Wait for result
        return await asyncio.wait_for(operation.result_future, timeout=timeout)

    def start(self, execute_func: Callable) -> None:
        """
        Start worker tasks for all queues.

        Args:
            execute_func: Async function to execute operations.
                          Signature: async def execute(op: Operation) -> Any
        """
        if self._running:
            logger.warning("OperationDispatcher already running")
            return

        self._running = True
        self._execute_func = execute_func

        # Create queues now (when event loop is running)
        self._queues = {
            OperationType.NAVIGATE: asyncio.Queue(maxsize=self.config.navigate_max_size),
            OperationType.SCREENSHOT: asyncio.Queue(maxsize=self.config.screenshot_max_size),
            OperationType.EXECUTE: asyncio.Queue(maxsize=self.config.execute_max_size),
            OperationType.EVAL: asyncio.Queue(maxsize=self.config.eval_max_size),
        }

        # Create worker for each operation type
        for op_type in OperationType:
            self._workers[op_type] = asyncio.create_task(
                self._worker_loop(op_type),
                name=f"op_worker_{op_type.value}"
            )

        logger.info(
            f"OperationDispatcher started with {len(self._workers)} workers"
        )

    def stop(self) -> None:
        """Stop all worker tasks."""
        self._running = False

        for op_type, task in self._workers.items():
            if not task.done():
                task.cancel()
                logger.debug(f"Cancelled worker for {op_type.value}")

        self._workers.clear()
        logger.info("OperationDispatcher stopped")

    async def drain(self, timeout_s: float = 10.0) -> bool:
        """
        Wait for queued operations to drain before shutdown.

        Returns:
            True if queues drained before timeout, False otherwise.
        """
        if not self._queues:
            return True

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if all(queue.empty() for queue in self._queues.values()):
                return True
            await asyncio.sleep(0.05)

        logger.warning("OperationDispatcher drain timed out")
        return False

    async def _worker_loop(self, op_type: OperationType) -> None:
        """
        Worker loop for a single operation type.

        Continuously pulls operations from the queue and executes them.
        """
        queue = self._queues[op_type]

        logger.debug(f"Worker started for {op_type.value}")

        while self._running:
            try:
                # Wait for operation with timeout (allows checking _running)
                try:
                    operation = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break

                # Execute operation
                start_time = time.time()
                try:
                    if self._execute_func is not None:
                        result = await self._execute_func(operation)
                    else:
                        result = None

                    # Set result on future
                    if operation.result_future and not operation.result_future.done():
                        operation.result_future.set_result(result)

                    # Call callback if provided
                    if operation.callback:
                        try:
                            operation.callback(result)
                        except Exception as e:
                            logger.warning(f"Callback error: {e}")

                    # Update metrics
                    self.metrics.completed[op_type] += 1
                    latency_ms = (time.time() - start_time) * 1000
                    self.metrics.total_latency_ms[op_type] += latency_ms

                    logger.debug(
                        f"Completed {op_type.value} operation in {latency_ms:.1f}ms"
                    )

                except Exception as e:
                    # Set exception on future
                    if operation.result_future and not operation.result_future.done():
                        operation.result_future.set_exception(e)

                    self.metrics.errors[op_type] += 1
                    logger.error(f"Error executing {op_type.value} operation: {e}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker loop error for {op_type.value}: {e}")
                await asyncio.sleep(0.1)  # Prevent tight loop on errors

        logger.debug(f"Worker stopped for {op_type.value}")

    def get_queue_sizes(self) -> Dict[str, int]:
        """Get current queue sizes."""
        return {
            op_type.value: queue.qsize()
            for op_type, queue in self._queues.items()
        }

    def get_stats(self) -> Dict[str, Any]:
        """Get dispatcher statistics."""
        return {
            "running": self._running,
            "queue_sizes": self.get_queue_sizes(),
            "metrics": self.metrics.to_dict(),
        }

    def __repr__(self) -> str:
        status = "running" if self._running else "stopped"
        sizes = self.get_queue_sizes()
        return (
            f"OperationDispatcher({status}, "
            f"queues={sizes}, "
            f"completed={sum(self.metrics.completed.values())})"
        )
