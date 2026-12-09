"""One Isaac Sim for a whole run.

The scene service (``scenesim/isaac_service/isaac_scene_service.py``) is started on a free port the first time a stage needs
a render or the physics check, and kept until this process ends. Starting Isaac Sim costs about 25 s, and the agents of a
run render many times.

``ARGO_ISAAC_SERVICE=0`` turns the service off: renders fall back to one ``scripts/isaac_render.py`` launch per call and the
physics check starts and stops its own service. A service already listening on the configured port (``scenesim/config.json``,
started by hand with ``scripts/run_isaac_service.sh``) is used as it is and left running.

Every Isaac Sim launch runs on the GPUs of ``ARGO_ISAAC_GPUS`` or ``ARGO_GPUS`` (``argo.gpus``).
"""

from __future__ import annotations

import atexit
import logging
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

from argo import config
from scenesim.config import load_config
from scenesim.isaac_bridge import IsaacBridge

log = logging.getLogger("argo.isaac")

START_TIMEOUT_S = 600
_started: dict = {}        #: the service this process started: {"proc", "host", "port", "log", "log_pos"}
FATAL_MARK = b"] [Fatal] "     #: how Isaac's log writes a fatal message


def enabled() -> bool:
    return os.environ.get("ARGO_ISAAC_SERVICE", "1").strip().lower() not in ("0", "false", "no", "off")


def configured() -> tuple[str, int]:
    """The address of ``scenesim/config.json`` (a service started by hand listens there)."""
    cfg = load_config()["isaac"]
    return cfg.get("host", "127.0.0.1"), int(cfg.get("port", 8766))


def port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2.0):
            return True
    except OSError:
        return False


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def bridge() -> IsaacBridge:
    """The bridge to a running service: the one this process started (restarted if it died), else one listening on the configured
    port, else a new one on a free port."""
    if _started.get("proc") is not None and _started["proc"].poll() is None:
        return IsaacBridge(_started["host"], _started["port"], health=health)
    if _started.get("port"):
        proc = _started.get("proc")
        log.warning("the Isaac scene service on port %d ended (exit %s, log %s); starting another", _started["port"],
                    proc.returncode if proc is not None else "stopped", _started.get("log"))
        _started.clear()
    host, port = configured()
    if port_open(host, port):
        return IsaacBridge(host, port)
    return start(host)


def start(host: str | None = None) -> IsaacBridge:
    """Start the service on a free port. It is stopped when this process exits."""
    host = host or configured()[0]
    port = _free_port(host)
    logs = config.OUTPUTS_ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"isaac_service_{port}.log"
    log.info("starting the Isaac scene service on %s:%d (log %s)", host, port, log_path)
    proc = subprocess.Popen([str(config.PROJECT_ROOT / "scripts" / "run_isaac_service.sh")], stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                            env=dict(os.environ, SCENESIM_ISAAC_PORT=str(port)),
                            start_new_session=True)     # its own process group: the shutdown reaches Isaac itself, not only the launcher shell
    t0 = time.time()
    while not port_open(host, port):
        if proc.poll() is not None or time.time() - t0 > START_TIMEOUT_S:
            raise RuntimeError(f"Isaac scene service did not come up (see {log_path})")
        time.sleep(3)
    _started.update(proc=proc, host=host, port=port, log=log_path, log_pos=0)
    if not _started.get("atexit"):
        atexit.register(stop)
        _started["atexit"] = True
    log.info("Isaac scene service up on %s:%d after %.0f s", host, port, time.time() - t0)
    return IsaacBridge(host, port, health=health)


def health() -> str | None:
    """None while the service this process started is running and has logged no fatal error, else what went wrong. A fatal
    error stops the service (the service also exits on one by itself, but a stuck app may never run that handler)."""
    proc = _started.get("proc")
    if proc is None:
        return None
    if proc.poll() is not None:
        return f"it exited with {proc.returncode} (log {_started['log']})"
    try:
        with open(_started["log"], "rb") as f:
            f.seek(_started.get("log_pos", 0))
            new = f.read()
    except OSError:
        return None
    i = new.rfind(b"\n")
    if i < 0:
        return None
    _started["log_pos"] = _started.get("log_pos", 0) + i + 1
    fatal = [ln for ln in new[: i + 1].splitlines() if FATAL_MARK in ln]
    if not fatal:
        return None
    line = fatal[0].decode("utf-8", "replace").strip()
    log.error("the Isaac scene service logged a fatal error, stopping it: %s", line)
    stop()
    return f"{line} (log {_started['log']})"


def stop() -> None:
    """Stop the service this process started. The launcher shell execs Isaac's python, which runs the kit python as a child.
    The whole process group therefore gets SIGTERM and then SIGKILL, until no member is left and the port is closed."""
    if not _started or _started.get("proc") is None:
        return
    proc, host, port = _started["proc"], _started["host"], _started["port"]
    _started.update(proc=None)
    pgid = proc.pid
    for sig, deadline in ((signal.SIGTERM, 60.0), (signal.SIGKILL, 15.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < deadline:
            try:
                proc.wait(timeout=1)                 # reap the leader, so a zombie does not count as a member
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:                  # nobody left in the group
                if port_open(host, port):
                    log.warning("the Isaac scene service's port %s:%d is still open after its processes ended", host, port)
                return
            time.sleep(1)
    log.warning("the Isaac scene service (process group %d) survived SIGTERM and SIGKILL; stop it by hand", pgid)


def service_log() -> Path | None:
    return _started.get("log") if _started else None
