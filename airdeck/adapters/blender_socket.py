"""3D Modelling adapter: Blender UDP/TCP Direct Link + Universal 3D Viewport Mouse fallback."""

from __future__ import annotations

import json
import logging
import socket
import time
from typing import TYPE_CHECKING, Optional

from airdeck.adapters.base import OutputAdapter
from airdeck.config import AdaptersConfig
from airdeck.core.types import AxisLock, EngineOutput, Mode
from airdeck.platform_layer import IS_WINDOWS, PlatformOS

if TYPE_CHECKING:
    from airdeck.config import AirDeckConfig

if IS_WINDOWS:
    from airdeck.platform_layer import VK_SHIFT

logger = logging.getLogger(__name__)


class BlenderSocketAdapter(OutputAdapter):
    """Streams non-blocking 3D delta packets to Blender AND drives universal 3D mouse viewport when unlinked."""

    mode = Mode.MODELLING_3D

    def __init__(self, cfg: AdaptersConfig, platform_os: Optional[PlatformOS] = None) -> None:
        self._host = cfg.blender_host
        self._port = cfg.blender_port
        self._protocol = cfg.blender_protocol.lower()
        self._transport = getattr(cfg, "modelling_transport", "auto").lower()
        self._os = platform_os
        self._udp_sock: Optional[socket.socket] = None
        self._tcp_sock: Optional[socket.socket] = None
        self._last_ack_ts: float = 0.0

        # Universal 3D mouse state (used when Blender add-on isn't running or transport=="mouse_viewport")
        self._left_dragging = False
        self._pending_pinch = False
        self._pinch_pos = (0.5, 0.5)
        self._mmb_down = False
        self._shift_down = False
        self._zoom_accum = 0.0
        self._init_socket()

    @property
    def blender_connected(self) -> bool:
        return (time.monotonic() - self._last_ack_ts) < 2.5

    def _init_socket(self) -> None:
        if self._protocol == "udp":
            self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp_sock.setblocking(False)

    def update_config(self, cfg: "AirDeckConfig") -> None:
        ac = cfg.adapters
        self._host = ac.blender_host
        self._port = ac.blender_port
        self._protocol = ac.blender_protocol.lower()
        self._transport = getattr(ac, "modelling_transport", "auto").lower()

    def _poll_ack(self) -> None:
        if self._protocol != "udp" or self._udp_sock is None:
            return
        for _ in range(4):
            try:
                data, _ = self._udp_sock.recvfrom(128)
                if data:
                    self._last_ack_ts = time.monotonic()
            except BlockingIOError:
                break
            except Exception:
                break

    def _send_packet(self, payload: dict) -> None:
        if self._transport == "mouse_viewport":
            return
        data = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            if self._protocol == "udp":
                if self._udp_sock is None:
                    self._init_socket()
                if self._udp_sock is not None:
                    self._udp_sock.sendto(data, (self._host, self._port))
                    self._poll_ack()
            else:
                if self._tcp_sock is None:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.settimeout(0.02)
                    s.connect((self._host, self._port))
                    s.setblocking(False)
                    self._tcp_sock = s
                self._tcp_sock.sendall(data)
                self._last_ack_ts = time.monotonic()
        except Exception:
            if self._tcp_sock is not None:
                try:
                    self._tcp_sock.close()
                except Exception:
                    pass
                self._tcp_sock = None

    def _use_universal_mouse(self) -> bool:
        if self._os is None:
            return False
        if self._transport == "mouse_viewport":
            return True
        if self._transport == "blender_udp":
            return False
        return not self.blender_connected

    def _release_orbit_pan(self) -> None:
        if self._os is None:
            return
        if self._mmb_down:
            self._os.mouse_up("middle")
            self._mmb_down = False
        if self._shift_down and IS_WINDOWS:
            self._os.send_key(VK_SHIFT, hold=False, release=True)
            self._shift_down = False

    def handle(self, output: EngineOutput) -> None:
        self._poll_ack()
        if output.radial_menu_open:
            self._release_orbit_pan()
            # Still allow pointer movement inside radial menu
            if self._os is not None:
                for ev in output.events:
                    if ev.action == "cursor_move":
                        self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
            return

        use_mouse = self._use_universal_mouse()
        saw_grab_or_th = False

        for ev in output.events:
            act = ev.action
            if act == "cursor_move" and self._os is not None:
                self._release_orbit_pan()
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
            elif act == "pinch_start" and self._os is not None and use_mouse:
                self._release_orbit_pan()
                self._pinch_pos = (ev.cursor_x, ev.cursor_y)
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                self._pending_pinch = True
            elif act == "pinch_click" and self._os is not None:
                self._release_orbit_pan()
                if self._pending_pinch:
                    self._os.set_cursor_normalized(*self._pinch_pos)
                    self._os.mouse_click("left")
                    self._pending_pinch = False
                elif self._left_dragging:
                    self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                    self._os.mouse_up("left")
                    self._left_dragging = False
                else:
                    self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                    self._os.mouse_click("left")
            elif act == "pinch_end":
                if self._os is not None:
                    if self._left_dragging:
                        self._os.mouse_up("left")
                        self._left_dragging = False
                    self._pending_pinch = False
            elif act == "right_click" and self._os is not None:
                self._release_orbit_pan()
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                self._os.mouse_click("right")
            elif act == "dwell_select" and self._os is not None:
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                self._os.mouse_click("left")
            elif act == "pinch_move":
                self._send_packet(
                    {
                        "dx": ev.dx,
                        "dy": ev.dy,
                        "dz": ev.dz,
                        "rx": 0.0,
                        "ry": 0.0,
                        "rz": 0.0,
                        "scale": 1.0,
                        "mode": "translate",
                        "axis": ev.axis_lock.value,
                        "precision": ev.precision,
                    }
                )
                if use_mouse and self._os is not None:
                    if self._pending_pinch:
                        self._os.set_cursor_normalized(*self._pinch_pos)
                        self._os.mouse_down("left")
                        self._left_dragging = True
                        self._pending_pinch = False
                    self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
            elif act == "grab_move":
                saw_grab_or_th = True
                self._send_packet(
                    {
                        "dx": ev.dx,
                        "dy": ev.dy,
                        "dz": ev.dz,
                        "rx": 0.0,
                        "ry": 0.0,
                        "rz": 0.0,
                        "scale": 1.0,
                        "mode": "orbit",
                        "axis": ev.axis_lock.value,
                        "precision": ev.precision,
                    }
                )
                if use_mouse and self._os is not None:
                    if not self._mmb_down:
                        self._os.mouse_down("middle")
                        self._mmb_down = True
                    sw, sh = self._os.screen_size
                    self._os.move_cursor_relative(int(ev.dx * sw * 0.9), int(ev.dy * sh * 0.9))
            elif act == "two_hand_transform":
                saw_grab_or_th = True
                b_mode = "orbit" if ev.label == "ORBIT" else "transform"
                self._send_packet(
                    {
                        "dx": ev.dx,
                        "dy": ev.dy,
                        "dz": ev.dz,
                        "rx": ev.rx,
                        "ry": ev.ry,
                        "rz": ev.rz,
                        "scale": ev.scale,
                        "mode": b_mode,
                        "axis": ev.axis_lock.value,
                        "precision": ev.precision,
                    }
                )
                if use_mouse and self._os is not None:
                    sw, sh = self._os.screen_size
                    if ev.label == "ORBIT":
                        if self._shift_down and IS_WINDOWS:
                            self._os.send_key(VK_SHIFT, hold=False, release=True)
                            self._shift_down = False
                        if not self._mmb_down:
                            self._os.mouse_down("middle")
                            self._mmb_down = True
                        self._os.move_cursor_relative(int(ev.ry * sw * 0.35), int(ev.rx * sh * 0.35))
                    else:
                        # Pan via Shift + Middle-Mouse-Button, Zoom via Wheel
                        if IS_WINDOWS and not self._shift_down:
                            self._os.send_key(VK_SHIFT, hold=True, release=False)
                            self._shift_down = True
                        if not self._mmb_down:
                            self._os.mouse_down("middle")
                            self._mmb_down = True
                        self._os.move_cursor_relative(int(ev.dx * sw * 0.8), int(ev.dy * sh * 0.8))
                        if abs(ev.scale - 1.0) > 0.004:
                            self._zoom_accum += (ev.scale - 1.0) * 600.0
                            steps = int(self._zoom_accum)
                            if steps != 0:
                                self._os.mouse_scroll(steps)
                                self._zoom_accum -= steps
            elif act == "transform_end":
                self._release_orbit_pan()
            elif act == "scroll":
                self._send_packet(
                    {
                        "dx": 0.0,
                        "dy": 0.0,
                        "dz": ev.scroll_delta * 0.1,
                        "rx": 0.0,
                        "ry": 0.0,
                        "rz": 0.0,
                        "scale": 1.0,
                        "mode": "zoom",
                        "axis": AxisLock.FREE.value,
                        "precision": output.precision_active,
                    }
                )
                if use_mouse and self._os is not None:
                    self._zoom_accum += ev.scroll_delta * 34.0
                    steps = int(self._zoom_accum)
                    if steps != 0:
                        self._os.mouse_scroll(steps)
                        self._zoom_accum -= steps
            elif act == "both_palms_push":
                self._send_packet(
                    {
                        "dx": 0.0,
                        "dy": 0.0,
                        "dz": 0.0,
                        "rx": 0.0,
                        "ry": 0.0,
                        "rz": 0.0,
                        "scale": 1.0,
                        "mode": "reset_view",
                        "axis": "FREE",
                        "precision": False,
                    }
                )

        if not saw_grab_or_th and output.state.value not in ("LOCKED", "TWO_HAND_TRANSFORM"):
            self._release_orbit_pan()

    def release_all(self) -> None:
        if self._os is not None:
            if self._left_dragging:
                self._os.mouse_up("left")
                self._left_dragging = False
            self._release_orbit_pan()
        self._pending_pinch = False
        self._zoom_accum = 0.0

    def close(self) -> None:
        self.release_all()
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except Exception:
                pass
            self._udp_sock = None
        if self._tcp_sock is not None:
            try:
                self._tcp_sock.close()
            except Exception:
                pass
            self._tcp_sock = None
