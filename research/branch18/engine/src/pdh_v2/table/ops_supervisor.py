"""PDH 研究代码：有界后台 study 管理，只清理自己启动的进程组。"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from pdh_v2.table.infra_io import atomic_json, read_json
from pdh_v2.table.ops_state import is_alive, process_identity
from pdh_v2.table.ops_preflight import verify_inputs


def signal_owned(process, identity: dict, signum: int) -> bool:
    """先核对启动身份和独立进程组，再发送终止信号。"""
    if process.poll() is not None or not is_alive(identity):
        return False
    if identity["pid"] != process.pid or identity["pgid"] != process.pid:
        raise RuntimeError("rc5.child_process_group_not_owned")
    os.killpg(process.pid, signum)
    return True


def monitor_child(process, identity: dict, run: Path, seconds: float,
                  requested, grace: float = 30.0) -> tuple[int, str | None]:
    """期限或停止请求触发 TERM；宽限到期只 KILL 本任务组，不无限等待。"""
    deadline, reason, sent = time.monotonic() + seconds, None, None
    while process.poll() is None:
        now = time.monotonic()
        if reason is None:
            if requested[0] or (run / "stop.request").exists():
                reason = "stop_requested"
            elif now >= deadline:
                reason = "outer_budget_exhausted"
            if reason is not None:
                signal_owned(process, identity, signal.SIGTERM)
                sent = now
        elif sent is not None and now - sent >= grace:
            signal_owned(process, identity, signal.SIGKILL)
            sent = None
        time.sleep(0.2)
    return process.wait(), reason


def supervise(run: Path, lock_fd: int) -> int:
    """接管父进程已持有的项目锁；成功、错误和取消都写退出凭证。"""
    request = read_json(run / "job.json")
    lock_path = Path(request["project"]) / "state/.rc5-ops.lock"
    if (os.fstat(lock_fd).st_dev, os.fstat(lock_fd).st_ino) != (
            lock_path.stat().st_dev, lock_path.stat().st_ino):
        raise ValueError("rc5.lock_descriptor_mismatch")
    identity = process_identity(os.getpid())
    atomic_json(run / "supervisor.json", identity)
    stop = [False]
    previous = {}
    def requested(signum, frame):
        """信号处理器只设置退出标记。"""
        stop[0] = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous[sig] = signal.signal(sig, requested)
    started = time.monotonic()
    process, child_identity = None, None
    record = dict(state="crash", exitcode=1, job_id=request["job_id"])
    try:
        verify_inputs(request, read_json(run / "preflight.json"))
        if stop[0] or (run / "stop.request").exists():
            record.update(state="stopped", reason="stopped_before_launch")
            return 1
        source = Path(request["source"])
        command = [sys.executable, "-u", str(source / "tools/rc5.py"), "study"]
        for name in ("baseline", "dataset", "registry"):
            command.extend(("--" + name, request[name]))
        command.extend(("--config", str(run / "config.json"), "--output", str(run / "study")))
        env = dict(os.environ, PYTHONPATH=str(source / "src"), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        with (run / "study.stdout.log").open("xb") as stream:
            process = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            child_identity = process_identity(process.pid)
            if child_identity is None:
                raise RuntimeError("rc5.child_exited_before_receipt")
            atomic_json(run / "child.json", child_identity)
            code, reason = monitor_child(process, child_identity, run,
                                         request["max_seconds"], stop)
        record.update(exitcode=code, reason=reason)
        if reason is not None:
            record["state"] = "timed_out" if reason == "outer_budget_exhausted" else "stopped"
        elif code == 0:
            report = read_json(run / "study/report.json")
            if report.get("status") != "PASS":
                raise RuntimeError("rc5.missing_success_report")
            record["state"] = "completed"
        return 0 if record["state"] == "completed" else 1
    except BaseException as error:
        record.update(state="crash", error_type=type(error).__name__, error=str(error))
        if process is not None and process.poll() is None:
            signal_owned(process, child_identity, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                signal_owned(process, child_identity, signal.SIGKILL)
                process.wait(timeout=10)
        return 1
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        record["deployment_promoted"] = False
        atomic_json(run / "exit.json", record)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
