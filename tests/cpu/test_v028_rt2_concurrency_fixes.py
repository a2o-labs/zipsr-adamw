# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for Red Team #2 concurrency & lifecycle fixes."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.distributed.async_dcp import (
    AsyncSaveHandle,
    AsyncZipSRCheckpointAdapter,
    _DoubleBufferedSlabPool,
    _PreStagedAsyncStager,
    _SlabSlot,
)
from zipsr_adamw.distributed.cpu_offload import CPUOffloadZipSR
from zipsr_adamw.ema import HostPolyakEMA


class _FakeEvent:
    def __init__(self, label: str, log: list[str]) -> None:
        self.label = label
        self.log = log

    def synchronize(self) -> None:
        self.log.append(self.label)


def test_async_save_handle_result_does_not_clear_reused_slot_future() -> None:
    """RT2-P0-1: awaiting stale handle must not null slot.future for a newer save."""
    slot = _SlabSlot(slot_id=0)
    fut1: Future[str] = Future()
    fut1.set_result("old")
    fut3: Future[str] = Future()
    slot.future = fut3

    h1 = AsyncSaveHandle(fut1, slot, backend="fake", telemetry={})
    assert h1.result() == "old"
    assert slot.future is fut3

    fut3.set_result("new")
    h3 = AsyncSaveHandle(fut3, slot, backend="fake", telemetry={})
    assert h3.result() == "new"
    assert slot.future is None


def test_prestaged_stager_synchronizes_all_device_events() -> None:
    """RT2-P0-2: multi-device D2H events must all synchronize before staging returns."""
    log: list[str] = []
    ev0 = _FakeEvent("cuda:0", log)
    ev1 = _FakeEvent("cuda:1", log)
    stager = _PreStagedAsyncStager({"k": 1}, events=[ev0, ev1])
    fut = stager.stage({})
    assert fut.result() == {"k": 1}
    assert log == ["cuda:0", "cuda:1"]


def test_double_buffered_slab_pool_clears_failed_future_before_raise() -> None:
    """RT2-P1-5: failed async save must not leave slot.future stuck on close/wait_all."""
    pool = _DoubleBufferedSlabPool(use_pinned_mem=False)
    fut_bad: Future[None] = Future()
    fut_bad.set_exception(OSError("simulated ENOSPC"))
    pool.slots[0].future = fut_bad
    with pytest.raises(OSError, match="simulated ENOSPC"):
        pool.wait_all()
    assert pool.slots[0].future is None
    pool.close()


def test_async_dcp_adapter_context_manager_and_close_releases_executor() -> None:
    """RT2-P1-5: adapter.close() cleans up even if a slot future raised."""
    model = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    opt = ZipSRAdamW(model.parameters(), lr=1e-3, use_triton=False)
    adapter = AsyncZipSRCheckpointAdapter(model, opt, use_pinned_mem=False)
    fut_bad: Future[None] = Future()
    fut_bad.set_exception(RuntimeError("boom"))
    assert adapter._pool is not None
    adapter._pool.slots[0].future = fut_bad
    with pytest.raises(RuntimeError, match="boom"):
        adapter.close()
    assert adapter._closed is True
    assert adapter._executor is None
    # Idempotent repeat close
    adapter.close()


def test_cpu_offload_close_with_and_pending_step_fences() -> None:
    """RT2-P0-7 + RT2-P1-7: CPUOffloadZipSR drains _pending_step_fences & supports with/close."""
    model = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    with CPUOffloadZipSR(model.parameters(), lr=1e-3, pin_memory=False, use_triton=False) as opt:
        fired: list[str] = []
        opt._pending_step_fences.append(lambda _o: fired.append("fenced"))
        model.weight.grad = torch.randn_like(model.weight) * 0.01
        opt.step_single_param(model.weight)
        assert fired == ["fenced"]
        assert opt._pending_step_fences == []
    with pytest.raises(RuntimeError, match="closed"):
        opt.step()
    with pytest.raises(RuntimeError, match="closed"):
        opt.step_single_param(model.weight)
    opt.close()


def test_host_polyak_ema_concurrent_wait_blocks_until_inflight_finishes() -> None:
    """RT2-P1-4: second wait() caller must NOT return early while a future is still running."""
    model = nn.Linear(16, 16, bias=False, dtype=torch.float32)
    ema = HostPolyakEMA(model, decay=0.9, update_every=1, async_cpu_thread=False)
    gate = threading.Event()
    started = threading.Event()
    fut: Future[None] = Future()

    def _worker() -> None:
        started.set()
        gate.wait(timeout=5.0)
        fut.set_result(None)

    ema._pending_futures.append(fut)
    t_bg = threading.Thread(target=_worker)
    t_bg.start()
    assert started.wait(timeout=2.0)

    returned: list[tuple[str, float]] = []

    def _waiter(name: str) -> None:
        ema.wait()
        returned.append((name, time.monotonic()))

    t1 = threading.Thread(target=_waiter, args=("w1",))
    t2 = threading.Thread(target=_waiter, args=("w2",))
    t1.start()
    time.sleep(0.05)
    t2.start()
    time.sleep(0.05)
    assert returned == [], f"Waiter returned early before future completed: {returned}"

    release_at = time.monotonic()
    gate.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    t_bg.join(timeout=2.0)
    assert len(returned) == 2
    assert all(ts >= release_at for _n, ts in returned)
    assert ema._pending_futures == []
    ema.close()
