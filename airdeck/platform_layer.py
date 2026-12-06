"""OS abstraction layer for Windows (primary) with clean stubs for Linux/macOS."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

IS_WINDOWS = os.name == "nt"


# ---------------------------------------------------------------------------
# Win32 SendInput structures (zero external overhead, sub-millisecond latency)
# ---------------------------------------------------------------------------
if IS_WINDOWS:
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1

    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_ABSOLUTE = 0x8000

    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_EXTENDEDKEY = 0x0001

    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000

    VK_MENU = 0x12      # Alt
    VK_TAB = 0x09
    VK_CONTROL = 0x11
    VK_SHIFT = 0x10
    VK_LWIN = 0x5B
    VK_LEFT = 0x25
    VK_RIGHT = 0x27
    VK_UP = 0x26
    VK_DOWN = 0x28
    VK_RETURN = 0x0D
    VK_SPACE = 0x20
    VK_Z = 0x5A
    VK_B = 0x42
    VK_L = 0x4C
    VK_F5 = 0x74
    VK_VOLUME_MUTE = 0xAD
    VK_VOLUME_DOWN = 0xAE
    VK_VOLUME_UP = 0xAF
    VK_MEDIA_NEXT_TRACK = 0xB0
    VK_MEDIA_PREV_TRACK = 0xB1
    VK_MEDIA_PLAY_PAUSE = 0xB3

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]


class PlatformOS:
    """Platform abstraction for cursor, mouse, keyboard, and window flags."""

    def __init__(self) -> None:
        self._screen_w, self._screen_h = self._query_screen_size()
        self._mutex_handle: Optional[int] = None
        self._pynput_mouse = None
        self._warned_sendinput = False

    def _query_screen_size(self) -> Tuple[int, int]:
        if IS_WINDOWS:
            try:
                w = int(user32.GetSystemMetrics(0))
                h = int(user32.GetSystemMetrics(1))
                return max(1, w), max(1, h)
            except Exception as exc:
                logger.warning("Screen size query failed: %s", exc)
        return 1920, 1080

    def refresh_screen_size(self) -> None:
        self._screen_w, self._screen_h = self._query_screen_size()

    @property
    def screen_size(self) -> Tuple[int, int]:
        return self._screen_w, self._screen_h

    def set_cursor_normalized(self, nx: float, ny: float) -> None:
        x = int(max(0.0, min(1.0, nx)) * (self._screen_w - 1))
        y = int(max(0.0, min(1.0, ny)) * (self._screen_h - 1))
        if IS_WINDOWS:
            user32.SetCursorPos(x, y)

    def move_cursor_relative(self, dx_px: int, dy_px: int) -> None:
        """Move cursor by relative pixels via Win32 SendInput (ideal for 3D viewport orbit/pan)."""
        if not IS_WINDOWS or (dx_px == 0 and dy_px == 0):
            return
        inp = INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=MOUSEINPUT(
                    dx=int(dx_px),
                    dy=int(dy_px),
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def mouse_down(self, button: str = "left") -> None:
        if not IS_WINDOWS:
            return
        flag = {
            "left": MOUSEEVENTF_LEFTDOWN,
            "right": MOUSEEVENTF_RIGHTDOWN,
            "middle": MOUSEEVENTF_MIDDLEDOWN,
        }.get(button, MOUSEEVENTF_LEFTDOWN)
        self._send_mouse(flag)

    def mouse_up(self, button: str = "left") -> None:
        if not IS_WINDOWS:
            return
        flag = {
            "left": MOUSEEVENTF_LEFTUP,
            "right": MOUSEEVENTF_RIGHTUP,
            "middle": MOUSEEVENTF_MIDDLEUP,
        }.get(button, MOUSEEVENTF_LEFTUP)
        self._send_mouse(flag)

    def mouse_click(self, button: str = "left") -> None:
        self.mouse_down(button)
        self.mouse_up(button)

    def mouse_scroll(self, delta: int) -> None:
        if not IS_WINDOWS or delta == 0:
            return
        # Standard Windows wheel delta is 120 per notch
        self._send_mouse(MOUSEEVENTF_WHEEL, mouse_data=int(delta))

    def _get_pynput_mouse(self):
        if self._pynput_mouse is None:
            try:
                from pynput.mouse import Controller
                self._pynput_mouse = Controller()
            except Exception:
                self._pynput_mouse = False
        return self._pynput_mouse if self._pynput_mouse else None

    def _send_mouse(self, flags: int, mouse_data: int = 0) -> None:
        inp = INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=MOUSEINPUT(
                    dx=0,
                    dy=0,
                    mouseData=wintypes.DWORD(mouse_data & 0xFFFFFFFF),
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent == 0:
            if not self._warned_sendinput:
                self._warned_sendinput = True
                logger.warning("Win32 SendInput returned 0 (err=%s); using pynput mouse fallback.", kernel32.GetLastError())
            pm = self._get_pynput_mouse()
            if pm is not None:
                from pynput.mouse import Button
                if flags == MOUSEEVENTF_LEFTDOWN:
                    pm.press(Button.left)
                elif flags == MOUSEEVENTF_LEFTUP:
                    pm.release(Button.left)
                elif flags == MOUSEEVENTF_RIGHTDOWN:
                    pm.press(Button.right)
                elif flags == MOUSEEVENTF_RIGHTUP:
                    pm.release(Button.right)
                elif flags == MOUSEEVENTF_WHEEL:
                    signed = ctypes.c_int32(mouse_data).value
                    pm.scroll(0, signed / 120.0)

    def send_key(self, vk: int, hold: bool = False, release: bool = False) -> None:
        if not IS_WINDOWS:
            return
        if not release:
            down = INPUT(
                type=INPUT_KEYBOARD,
                union=_INPUT_UNION(
                    ki=KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=0)
                ),
            )
            user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
        if not hold:
            up = INPUT(
                type=INPUT_KEYBOARD,
                union=_INPUT_UNION(
                    ki=KEYBDINPUT(
                        wVk=vk,
                        wScan=0,
                        dwFlags=KEYEVENTF_KEYUP,
                        time=0,
                        dwExtraInfo=0,
                    )
                ),
            )
            user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))

    def send_hotkey(self, *vks: int) -> None:
        if not IS_WINDOWS or not vks:
            return
        for vk in vks:
            self.send_key(vk, hold=True, release=False)
        for vk in reversed(vks):
            self.send_key(vk, hold=False, release=True)

    def make_window_click_through(self, hwnd: int) -> None:
        """Apply Win32 extended styles so the HUD overlay never intercepts clicks or focus."""
        if not IS_WINDOWS or not hwnd:
            return
        try:
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception as exc:
            logger.warning("Failed to set click-through style on HWND %s: %s", hwnd, exc)

    def acquire_single_instance_lock(self, name: str = "Global\\AirDeckSingleInstanceMutex") -> bool:
        """Ensure only one AirDeck instance runs at a time."""
        if not IS_WINDOWS:
            return True
        try:
            handle = kernel32.CreateMutexW(None, False, name)
            last_err = kernel32.GetLastError()
            if last_err == 183:  # ERROR_ALREADY_EXISTS
                return False
            self._mutex_handle = handle
            return True
        except Exception as exc:
            logger.warning("Single instance mutex check failed: %s", exc)
            return True

    def release_single_instance_lock(self) -> None:
        if IS_WINDOWS and self._mutex_handle:
            try:
                kernel32.CloseHandle(self._mutex_handle)
            except Exception:
                pass
            self._mutex_handle = None

    def set_start_with_windows(self, enabled: bool) -> bool:
        """Register or unregister AirDeck in HKCU Run key."""
        if not IS_WINDOWS:
            return False
        try:
            import winreg
            key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
                if enabled:
                    exe = sys.executable
                    script = os.path.abspath(sys.argv[0])
                    cmd = f'"{exe}" "{script}" --minimized'
                    winreg.SetValueEx(key, "AirDeck", 0, winreg.REG_SZ, cmd)
                else:
                    try:
                        winreg.DeleteValue(key, "AirDeck")
                    except FileNotFoundError:
                        pass
            return True
        except Exception as exc:
            logger.warning("Failed to update startup registry: %s", exc)
            return False
