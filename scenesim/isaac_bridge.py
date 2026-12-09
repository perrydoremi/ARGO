"""JSON-over-TCP client of the Isaac Sim scene service (``isaac_service/isaac_scene_service.py``)."""

from __future__ import annotations

import json
import socket
import time


class IsaacBridge:
    def __init__(self, host: str, port: int, connect_timeout: float = 10.0, request_timeout: float = 900.0, enabled: bool = True,
                 health=None, poll_s: float = 10.0):
        """``health`` is a callable checked every ``poll_s`` while a request waits. A string it returns (the service died, or
        logged a fatal error) ends the request at once with a RuntimeError instead of waiting out the timeout."""
        self.health = health
        self.poll_s = poll_s
        self.host = host
        self.port = int(port)
        self.connect_timeout = connect_timeout
        self.request_timeout = request_timeout
        self.enabled = enabled

    def is_available(self) -> bool:
        if not self.enabled:
            return False
        try:
            return self.request({"command": "ping"}, timeout=self.connect_timeout).get("status") == "ok"
        except Exception:
            return False

    def request(self, payload: dict, timeout: float | None = None) -> dict:
        timeout = timeout or self.request_timeout
        t0 = time.monotonic()
        with socket.create_connection((self.host, self.port), timeout=self.connect_timeout) as sock:
            sock.settimeout(min(timeout, self.poll_s) if self.health else timeout)
            sock.sendall((json.dumps(payload) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                try:
                    chunk = sock.recv(1 << 20)
                except TimeoutError:
                    if self.health is None or time.monotonic() - t0 >= timeout:
                        raise
                    problem = self.health()
                    if problem:
                        raise RuntimeError(f"the Isaac scene service failed during {payload.get('command')}: {problem}") from None
                    continue
                if not chunk:
                    break
                buf += chunk
        if not buf:
            raise ConnectionError("empty response from the Isaac scene service")
        return json.loads(buf.decode())

    def build_scene(self, scene_json_path: str) -> dict:
        return self.request({"command": "build_scene", "scene_json_path": scene_json_path})

    def render_views(self, out_dir: str) -> dict:
        """Scene-level views: top-down, two corners, a corridor."""
        return self.request({"command": "render_views", "out_dir": out_dir})

    def simulate(self, steps: int, translation_threshold: float) -> dict:
        return self.request({"command": "simulate", "steps": int(steps), "translation_threshold": float(translation_threshold)})

    def render_cameras(self, scene_usd: str, cameras_file: str, out_dir: str, timeout: float = 4 * 3600.0, **selection) -> dict:
        """The recovered cameras of a composed scene (``render_cameras.render_request``: kinds, names, captures, every, max, size,
        subframes, renderer, aperture_mm, settings)."""
        return self.request({"command": "render_cameras", "scene_usd": str(scene_usd), "cameras_file": str(cameras_file), "out_dir": str(out_dir), **selection},
                            timeout=timeout)


def bridge_from_config(cfg: dict) -> IsaacBridge:
    icfg = cfg["isaac"]
    return IsaacBridge(icfg.get("host", "127.0.0.1"), icfg.get("port", 8766), connect_timeout=float(icfg.get("connect_timeout_s", 10)),
                       request_timeout=float(icfg.get("request_timeout_s", 900)), enabled=bool(icfg.get("enabled", True)))
