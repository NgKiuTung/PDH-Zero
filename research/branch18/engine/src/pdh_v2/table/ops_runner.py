"""PDH 研究代码：复用固定 study，提供查重、启动和停止请求。"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import sys
import time
import uuid

from pdh_v2.table.infra_io import atomic_json, digest, read_json
from pdh_v2.table.ops_preflight import preflight
from pdh_v2.table.ops_state import is_alive, status


def _existing(run: Path, request: dict) -> dict:
    previous = read_json(run / "job.json")
    if any(previous.get(k) != v for k, v in request.items()):
        raise ValueError("rc5.existing_run_has_different_request")
    return dict(reused=True, **status(run))


def start(request: dict) -> dict:
    """新 run 通过预检后启动；同一请求幂等返回，其他活动任务拒绝。"""
    run, project = Path(request["run"]), Path(request["project"])
    if run.exists():
        return _existing(run, request)
    state = project / "state"
    state.mkdir(exist_ok=True)
    lock_fd = os.open(state / ".rc5-ops.lock", os.O_RDWR | os.O_CREAT, 0o600)
    transferred = False
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = preflight(request)
        run.mkdir(parents=True, exist_ok=False)
        job = dict(request, job_id=uuid.uuid4().hex, schema="rc5-ops-job-v1")
        atomic_json(run / "job.json", job)
        atomic_json(run / "preflight.json", receipt)
        config = Path(request["config"]).read_bytes()
        with (run / "config.json").open("xb") as stream:
            stream.write(config)
            stream.flush()
            os.fsync(stream.fileno())
        if digest(run / "config.json") != receipt["hashes"]["config"]:
            raise ValueError("rc5.config_changed_during_start")
        source = Path(request["source"])
        command = [sys.executable, str(source / "tools/rc5_ops.py"), "_supervise",
                   "--run", str(run), "--lock-fd", str(lock_fd)]
        env = dict(os.environ, PYTHONPATH=str(source / "src"), PYTHONUNBUFFERED="1")
        with (run / "supervisor.stdout.log").open("xb") as stream:
            os.set_inheritable(lock_fd, True)
            actions = [(os.POSIX_SPAWN_OPEN, 0, "/dev/null", os.O_RDONLY, 0o600),
                       (os.POSIX_SPAWN_DUP2, stream.fileno(), 1),
                       (os.POSIX_SPAWN_DUP2, stream.fileno(), 2)]
            child_pid = os.posix_spawn(sys.executable, command, env,
                                       file_actions=actions, setsid=True)
        transferred = True
        atomic_json(state / "current_rc5_ops_run.json", dict(run=str(run), job_id=job["job_id"]))
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            ended, _ = os.waitpid(child_pid, os.WNOHANG)
            if (run / "supervisor.json").is_file() or ended:
                return status(run)
            time.sleep(0.1)
        return dict(state="starting_unconfirmed", run=str(run), job_id=job["job_id"])
    except BlockingIOError as error:
        raise RuntimeError("rc5.project_has_active_study") from error
    except BaseException as error:
        if run.is_dir() and (run / "job.json").is_file() and not transferred:
            atomic_json(run / "exit.json", dict(state="crash", exitcode=1,
                        error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        # Closing the parent copy keeps the inherited lock held by the supervisor.
        os.close(lock_fd)


def request_stop(run: Path) -> dict:
    """只写该任务的停止请求，由已核验 supervisor 清理自己的子进程。"""
    result = status(run)
    if not result["supervisor_alive"]:
        return dict(requested=False, **result)
    receipt = read_json(run / "supervisor.json")
    if not is_alive(receipt):
        return dict(requested=False, **status(run))
    atomic_json(run / "stop.request", dict(job_id=result["job_id"], requester_pid=os.getpid()))
    return dict(requested=True, **status(run))
