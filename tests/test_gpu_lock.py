import json
import os
import signal
import subprocess
import sys
import time

import pytest
from orimiru_common import gpu

HOLD = """
import sys, time
from orimiru_common import gpu
with gpu.gpu_lock("holder-task"):
    print("locked", flush=True)
    time.sleep(60)
"""


def _spawn_holder():
    p = subprocess.Popen([sys.executable, "-c", HOLD], stdout=subprocess.PIPE, text=True, env=os.environ.copy())
    assert p.stdout.readline().strip() == "locked"
    return p


def test_lock_is_free_then_reports_holder():
    assert gpu.read_holder() is None
    with gpu.gpu_lock("my-task"):
        info = json.loads((gpu.state_dir() / "gpu.lock.json").read_text())
        assert info["pid"] == os.getpid() and info["task"] == "my-task" and info["started"]
    assert gpu.read_holder() is None
    assert not (gpu.state_dir() / "gpu.lock.json").exists()


def test_second_job_waits_and_times_out_without_killing_holder(capsys):
    holder = _spawn_holder()
    try:
        seen = gpu.read_holder()
        assert seen["pid"] == holder.pid and seen["task"] == "holder-task"
        with pytest.raises(TimeoutError), gpu.gpu_lock("waiter", poll_sec=0.05, timeout_sec=0.1):
            pass
        assert "held by pid=" in capsys.readouterr().err
        assert holder.poll() is None, "the holder must never be terminated by a waiter"
    finally:
        holder.kill()
        holder.wait()


def test_lock_released_when_holder_is_killed():
    holder = _spawn_holder()
    os.kill(holder.pid, signal.SIGKILL)
    holder.wait()
    t0 = time.monotonic()
    with gpu.gpu_lock("after-crash", poll_sec=0.05, timeout_sec=2):
        pass
    assert time.monotonic() - t0 < 2


def test_lock_released_on_exception():
    with pytest.raises(ValueError), gpu.gpu_lock("boom"):
        raise ValueError
    assert gpu.read_holder() is None


@pytest.fixture(autouse=True)
def _allowed_gpu(monkeypatch):
    monkeypatch.setenv(gpu.ALLOWED_GPU_ENV, "Example GPU")


def test_no_gpu_is_used_when_the_allowed_one_is_not_configured(monkeypatch, tmp_path):
    monkeypatch.delenv(gpu.ALLOWED_GPU_ENV)
    monkeypatch.setattr(gpu, "ALLOWED_GPU_FILE", tmp_path / "gpu.local")
    with pytest.raises(gpu.GpuUnavailable, match="not configured"):
        gpu.select_gpu([gpu.GpuInfo(0, "GPU-b", "Example GPU 16G", 16303, 0)])
    (tmp_path / "gpu.local").write_text("Example GPU\n")
    assert gpu.select_gpu([gpu.GpuInfo(0, "GPU-b", "Example GPU 16G", 16303, 0)]).uuid == "GPU-b"


def test_only_the_configured_gpu_is_selected():
    other = gpu.GpuInfo(0, "GPU-a", "Other GPU 48G", 48000, 0)
    mine = gpu.GpuInfo(1, "GPU-b", "Example GPU 16G", 16303, 900)
    assert gpu.select_gpu([other, mine]) is mine
    assert mine.free_mb == 15403
    with pytest.raises(gpu.GpuUnavailable):
        gpu.select_gpu([other])


def test_gpu_job_refuses_when_vram_is_taken(monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [gpu.GpuInfo(0, "GPU-b", "Example GPU 16G", 16303, 15000)])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(gpu.GpuUnavailable, match="MiB free"), gpu.gpu_job("t", need_free_mb=4000):
        pass
    assert gpu.read_holder() is None
    monkeypatch.setattr(gpu, "query_gpus", lambda: [gpu.GpuInfo(0, "GPU-b", "Example GPU 16G", 16303, 500)])
    with gpu.gpu_job("t", need_free_mb=4000) as g:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-b" and g.free_mb > 4000
