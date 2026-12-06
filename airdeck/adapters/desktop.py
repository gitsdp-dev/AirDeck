"""Desktop OS adapter using Win32 SetCursorPos and SendInput (zero pyautogui overhead)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

from airdeck.adapters.base import OutputAdapter
from airdeck.core.types import EngineOutput, Mode
from airdeck.platform_layer import IS_WINDOWS, PlatformOS

if TYPE_CHECKING:
    from airdeck.config import AirDeckConfig

if IS_WINDOWS:
    from airdeck.platform_layer import (
        VK_CONTROL,
        VK_LEFT,
        VK_LWIN,
        VK_MENU,
        VK_RETURN,
        VK_RIGHT,
        VK_SHIFT,
        VK_TAB,
        VK_Z,
    )


class DesktopAdapter(OutputAdapter):
    """Maps gestures to desktop cursor movement, click/drag, scroll, and window/desktop switching."""

    mode = Mode.DESKTOP

    def __init__(self, platform_os: PlatformOS, bindings: Optional[Dict[str, str]] = None) -> None:
        self._os = platform_os
        self._dragging = False
        self._pending_pinch = False
        self._pinch_pos: Tuple[float, float] = (0.5, 0.5)
        self._scroll_accum = 0.0
        self._bindings: Dict[str, str] = dict(bindings or {})

    def update_config(self, cfg: "AirDeckConfig") -> None:
        self._bindings = dict(cfg.gesture.bindings.get("desktop", {}))

    def _trigger_bound_action(self, gesture_name: str, default_action: str) -> None:
        if not IS_WINDOWS:
            return
        cmd = self._bindings.get(gesture_name, default_action)
        if cmd == "window_prev":
            self._os.send_hotkey(VK_MENU, VK_SHIFT, VK_TAB)
        elif cmd == "window_next":
            self._os.send_hotkey(VK_MENU, VK_TAB)
        elif cmd == "desktop_prev":
            self._os.send_hotkey(VK_CONTROL, VK_LWIN, VK_LEFT)
        elif cmd == "desktop_next":
            self._os.send_hotkey(VK_CONTROL, VK_LWIN, VK_RIGHT)
        elif cmd == "browser_back":
            self._os.send_hotkey(VK_MENU, VK_LEFT)
        elif cmd == "browser_forward":
            self._os.send_hotkey(VK_MENU, VK_RIGHT)
        elif cmd == "overview":
            self._os.send_hotkey(VK_LWIN, VK_TAB)

    def handle(self, output: EngineOutput) -> None:
        if output.radial_menu_open:
            if self._dragging:
                self._os.mouse_up("left")
                self._dragging = False
            self._pending_pinch = False

        for ev in output.events:
            act = ev.action
            if act == "cursor_move":
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
            elif output.radial_menu_open:
                # Allow cursor movement while picking a radial wedge, suppress OS clicks
                continue
            elif act == "pinch_start":
                # Defer mouse_down until actual drag motion so clicks stay crisp and never drag accidentally
                self._pinch_pos = (ev.cursor_x, ev.cursor_y)
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                self._pending_pinch = True
            elif act == "pinch_move":
                if self._pending_pinch:
                    self._os.set_cursor_normalized(*self._pinch_pos)
                    self._os.mouse_down("left")
                    self._dragging = True
                    self._pending_pinch = False
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
            elif act == "pinch_click":
                if self._pending_pinch:
                    self._os.set_cursor_normalized(*self._pinch_pos)
                    self._os.mouse_click("left")
                    self._pending_pinch = False
                elif self._dragging:
                    self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                    self._os.mouse_up("left")
                    self._dragging = False
                else:
                    self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                    self._os.mouse_click("left")
            elif act == "pinch_end":
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                if self._dragging:
                    self._os.mouse_up("left")
                    self._dragging = False
                self._pending_pinch = False
            elif act == "right_click":
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                self._os.mouse_click("right")
            elif act == "dwell_select":
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                self._os.mouse_click("left")
            elif act == "scroll":
                # Smooth fractional accumulator for Windows wheel (120 units per notch)
                self._scroll_accum += ev.scroll_delta * 36.0
                steps = int(self._scroll_accum)
                if steps != 0:
                    self._os.mouse_scroll(steps)
                    self._scroll_accum -= steps
            elif act == "swipe_left":
                self._trigger_bound_action("swipe_left", "window_prev")
            elif act == "swipe_right":
                self._trigger_bound_action("swipe_right", "window_next")
            elif act == "swipe_up":
                self._trigger_bound_action("swipe_up", "overview")
            elif act == "thumbs_up" and IS_WINDOWS:
                self._os.send_key(VK_RETURN)
            elif act == "both_palms_push" and IS_WINDOWS:
                self._os.send_hotkey(VK_CONTROL, VK_Z)

    def release_all(self) -> None:
        if self._dragging:
            self._os.mouse_up("left")
            self._dragging = False
        self._pending_pinch = False
        self._scroll_accum = 0.0
