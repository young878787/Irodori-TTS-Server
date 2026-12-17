from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from irodori_tts.inference_runtime import (
    SamplingRequest,
    SamplingResult,
    batch_compatibility_key,
)

RunBatch = Callable[[Any, list[SamplingRequest]], Awaitable[list[SamplingResult]]]


class QueueTimeoutError(RuntimeError):
    pass


@dataclass(eq=False)
class _Item:
    runtime: Any
    request: SamplingRequest
    key: tuple | None
    arrived_at: float
    started: asyncio.Event = field(default_factory=asyncio.Event)
    future: asyncio.Future = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


class SynthesisBatcher:
    """Queue synthesis requests and run compatible ones together, one batch at a time."""

    def __init__(
        self,
        *,
        max_batch_size: int,
        wait_seconds: float,
        queue_timeout: float,
        run_batch: RunBatch,
    ) -> None:
        self._max_batch_size = max_batch_size
        self._wait_seconds = wait_seconds
        self._queue_timeout = queue_timeout
        self._run_batch = run_batch
        self._pending: list[_Item] = []
        self._arrived = asyncio.Event()
        self._worker: asyncio.Task | None = None

    async def submit(self, runtime: Any, request: SamplingRequest) -> SamplingResult:
        return await self._submit(runtime, request, self._queue_timeout)

    async def submit_all(
        self, runtime: Any, requests: list[SamplingRequest]
    ) -> list[SamplingResult]:
        # Later chunks queue behind the first, so only the first waits with the queue timeout.
        tasks = [
            asyncio.create_task(
                self._submit(runtime, request, self._queue_timeout if index == 0 else None)
            )
            for index, request in enumerate(requests)
        ]
        try:
            return await asyncio.gather(*tasks)
        finally:
            # Queued siblings leave the queue; started ones finish and their results are dropped.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def stream(
        self, runtime: Any, requests: list[SamplingRequest], *, batch_rest: bool
    ) -> AsyncIterator[SamplingResult]:
        """Yield the results of ``requests`` in order, queueing each later request early
        so that it is computed while the caller handles the result before it.

        A later request joins the queue once the request before it has started, so each
        runs alone unless other callers' requests share its batch. With ``batch_rest``
        every later request joins once the first has started, so they can share batches;
        the first still runs without them. Only the first waits with the queue timeout.
        Closing the iterator early drops the requests that have not started; started
        ones finish and their results are dropped.
        """
        started = [asyncio.Event() for _ in requests]

        async def run(index: int) -> SamplingResult:
            if index > 0:
                await started[0 if batch_rest else index - 1].wait()
            item = self._enqueue(runtime, requests[index], started=started[index])
            return await self._wait(item, self._queue_timeout if index == 0 else None)

        tasks = [asyncio.create_task(run(index)) for index in range(len(requests))]
        try:
            for task in tasks:
                yield await task
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _submit(
        self, runtime: Any, request: SamplingRequest, queue_timeout: float | None
    ) -> SamplingResult:
        return await self._wait(self._enqueue(runtime, request), queue_timeout)

    def _enqueue(
        self, runtime: Any, request: SamplingRequest, *, started: asyncio.Event | None = None
    ) -> _Item:
        loop = asyncio.get_running_loop()
        item = _Item(runtime, request, batch_compatibility_key(request), loop.time())
        if started is not None:
            item.started = started
        self._pending.append(item)
        self._arrived.set()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._work())
        return item

    async def _wait(self, item: _Item, queue_timeout: float | None) -> SamplingResult:
        try:
            await asyncio.wait_for(item.started.wait(), queue_timeout)
        except TimeoutError as exc:
            if item in self._pending:
                self._pending.remove(item)
                raise QueueTimeoutError from exc
        except asyncio.CancelledError:
            if item in self._pending:
                self._pending.remove(item)
            item.future.cancel()
            raise
        return await item.future

    async def _work(self) -> None:
        while self._pending:
            batch = await self._next_batch()
            for item in batch:
                self._pending.remove(item)
                item.started.set()
            if batch:
                await self._run(batch)

    async def _run(self, batch: list[_Item]) -> None:
        try:
            results = await self._run_batch(batch[0].runtime, [item.request for item in batch])
            for item, result in zip(batch, results, strict=True):
                if not item.future.done():
                    item.future.set_result(result)
            return
        except Exception as exc:
            if len(batch) == 1:
                if not batch[0].future.done():
                    batch[0].future.set_exception(exc)
                return
        # Rerun outside the except block. Its traceback still references the failed
        # batch's tensors, which would stay allocated through every rerun after a CUDA OOM.
        # Each item settles as soon as its own rerun ends, so callers can react early.
        for item in batch:
            if not item.future.done():
                await self._run([item])

    async def _next_batch(self) -> list[_Item]:
        loop = asyncio.get_running_loop()
        while self._pending:
            oldest = self._pending[0]
            batch = [oldest]
            if oldest.key is not None:
                batch += [item for item in self._pending[1:] if item.key == oldest.key]
            batch = batch[: self._max_batch_size]
            remaining = oldest.arrived_at + self._wait_seconds - loop.time()
            if oldest.key is None or len(batch) == self._max_batch_size or remaining <= 0:
                return batch
            self._arrived.clear()
            try:
                await asyncio.wait_for(self._arrived.wait(), remaining)
            except TimeoutError:
                pass
        return []
