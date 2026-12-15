"""PDH 研究代码：阶段、过程指标和真实硬件记录；不参与策略或随机数。"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import time

from pdh_v2.table.infra_io import atomic_json
from pdh_v2.training.events import JsonlWriter
from pdh_v2.training.refinement_control import utc


class StudyProgress:
    """单写入者状态；训练完成与整个 study 完成使用不同事件。"""

    def __init__(self, output: Path):
        self.output = output
        self.events = JsonlWriter(output / "progress.jsonl")
        self.started = time.monotonic()
        self.current = {}
        self.last = 0.0
        self.stage("initializing")

    def stage(self, phase: str, **fields) -> None:
        """记录业务阶段；高频回调只写限流后的计数。"""
        self.current = dict(phase=phase, **fields)
        self.event("phase_started", **self.current)
        self.tick(0, 0, force=True)

    def event(self, event: str, **fields) -> None:
        """阶段日志与已有指标同源；不重新计算奖励或模型优劣。"""
        self.events.write(dict(timestamp=utc(), event=event, **fields))

    def tick(self, completed: int, target: int, force: bool = False) -> None:
        """最多每两秒刷新状态，阶段切换强制写出。"""
        now = time.monotonic()
        if force or now - self.last >= 2:
            self.last = now
            atomic_json(self.output / "status.json", dict(
                status="running", pid=os.getpid(), updated_at_utc=utc(),
                elapsed_seconds=now - self.started, phase_completed=completed,
                phase_target=target, **self.current))

    def finish(self, status: str, **fields) -> None:
        """只由 study 最终出口提交；不能以训练报告代替评估完成。"""
        payload = dict(status=status, phase="finished", updated_at_utc=utc(),
                       elapsed_seconds=time.monotonic() - self.started, **fields)
        atomic_json(self.output / "status.json", payload)
        self.event("study_finished", **payload)


def hardware_record(device, computation_completed: bool = False) -> dict:
    """读取实际执行设备；CPU、CUDA 可用和 CUDA 实际完成分别报告。"""
    import torch
    result = dict(python=platform.python_version(), torch=torch.__version__,
                  executed_device=str(device), cuda_available=torch.cuda.is_available(),
                  cuda_computation_completed=False, gpu_name=None, target_5090_tested=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        result["gpu_name"] = torch.cuda.get_device_name(device)
        result["cuda_computation_completed"] = computation_completed
        result["target_5090_tested"] = (
            computation_completed and "RTX 5090" in result["gpu_name"])
    return result
