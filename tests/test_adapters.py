"""Unit tests for OutputAdapters and BlenderSocketAdapter."""

import json
import socket

from airdeck.adapters.base import AdapterManager, OutputAdapter
from airdeck.adapters.blender_socket import BlenderSocketAdapter
from airdeck.adapters.desktop import DesktopAdapter
from airdeck.config import AdaptersConfig
from airdeck.core.types import AxisLock, EngineOutput, GestureEvent, GestureState, Mode


class _FakeOS:
    def __init__(self) -> None:
        self.screen_size = (1920, 1080)
        self.calls = []

    def set_cursor_normalized(self, nx: float, ny: float) -> None:
        self.calls.append(("move", round(nx, 3), round(ny, 3)))

    def move_cursor_relative(self, dx_px: int, dy_px: int) -> None:
        self.calls.append(("rel_move", dx_px, dy_px))

    def mouse_down(self, btn: str = "left") -> None:
        self.calls.append(("down", btn))

    def mouse_up(self, btn: str = "left") -> None:
        self.calls.append(("up", btn))

    def mouse_click(self, btn: str = "left") -> None:
        self.calls.append(("click", btn))

    def mouse_scroll(self, delta: int) -> None:
        self.calls.append(("scroll", delta))

    def send_key(self, vk: int, hold: bool = False, release: bool = False) -> None:
        self.calls.append(("key", vk, hold, release))

    def send_hotkey(self, *vks: int) -> None:
        self.calls.append(("hotkey", vks))


class _DummyAdapter(OutputAdapter):
    def __init__(self, mode: Mode) -> None:
        self.mode = mode
        self.released = False
        self.handled = 0

    def handle(self, output: EngineOutput) -> None:
        self.handled += 1

    def release_all(self) -> None:
        self.released = True


def test_adapter_manager_releases_on_mode_switch():
    a_desk = _DummyAdapter(Mode.DESKTOP)
    a_med = _DummyAdapter(Mode.MEDIA)
    mgr = AdapterManager({Mode.DESKTOP: a_desk, Mode.MEDIA: a_med}, active_mode=Mode.DESKTOP)
    mgr.set_mode(Mode.MEDIA)
    assert a_desk.released is True
    assert mgr.active_mode == Mode.MEDIA


def test_blender_socket_adapter_sends_udp_packet():
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(0.5)
    port = srv.getsockname()[1]

    cfg = AdaptersConfig(active_mode="3d_modelling", blender_host="127.0.0.1", blender_port=port, blender_protocol="udp")
    adapter = BlenderSocketAdapter(cfg)
    out = EngineOutput(
        timestamp=1.0,
        state=GestureState.PINCHING,
        mode=Mode.MODELLING_3D,
        axis_lock=AxisLock.X,
        precision_active=True,
        paused=False,
        dwell_progress=0.0,
        dwell_triggered=False,
        radial_menu_open=False,
        events=[GestureEvent(action="pinch_move", dx=0.05, dy=0.0, dz=0.0, axis_lock=AxisLock.X, precision=True)],
    )
    adapter.handle(out)
    data, _ = srv.recvfrom(1024)
    pkt = json.loads(data.decode("utf-8").strip())
    assert pkt["mode"] == "translate"
    assert pkt["axis"] == "X"
    assert pkt["precision"] is True
    assert abs(pkt["dx"] - 0.05) < 1e-6
    adapter.close()
    srv.close()


def test_desktop_adapter_click_without_accidental_drag():
    fake_os = _FakeOS()
    desk = DesktopAdapter(fake_os)  # type: ignore[arg-type]

    # pinch_start followed by pinch_click emits clean click (never mouse_down before drag)
    desk.handle(
        EngineOutput(
            timestamp=1.0,
            state=GestureState.PINCHING,
            mode=Mode.DESKTOP,
            axis_lock=AxisLock.FREE,
            precision_active=False,
            paused=False,
            dwell_progress=0.0,
            dwell_triggered=False,
            radial_menu_open=False,
            events=[GestureEvent(action="pinch_start", cursor_x=0.5, cursor_y=0.5)],
        )
    )
    assert ("down", "left") not in fake_os.calls

    desk.handle(
        EngineOutput(
            timestamp=1.1,
            state=GestureState.POINTING,
            mode=Mode.DESKTOP,
            axis_lock=AxisLock.FREE,
            precision_active=False,
            paused=False,
            dwell_progress=0.0,
            dwell_triggered=False,
            radial_menu_open=False,
            events=[GestureEvent(action="pinch_click", cursor_x=0.5, cursor_y=0.5)],
        )
    )
    assert ("click", "left") in fake_os.calls
    assert ("down", "left") not in fake_os.calls


def test_universal_3d_mouse_orbit_when_blender_unlinked():
    fake_os = _FakeOS()
    cfg = AdaptersConfig(active_mode="3d_modelling", blender_port=59999, modelling_transport="auto")
    adapter = BlenderSocketAdapter(cfg, platform_os=fake_os)  # type: ignore[arg-type]
    adapter.handle(
        EngineOutput(
            timestamp=1.0,
            state=GestureState.LOCKED,
            mode=Mode.MODELLING_3D,
            axis_lock=AxisLock.FREE,
            precision_active=False,
            paused=False,
            dwell_progress=0.0,
            dwell_triggered=False,
            radial_menu_open=False,
            events=[GestureEvent(action="grab_move", dx=0.05, dy=-0.02)],
        )
    )
    assert ("down", "middle") in fake_os.calls
    assert any(c[0] == "rel_move" for c in fake_os.calls)
    adapter.release_all()
    assert ("up", "middle") in fake_os.calls
    adapter.close()
