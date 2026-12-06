"""Presentation and Media output adapters using Win32 SendInput."""

from __future__ import annotations

from airdeck.adapters.base import OutputAdapter
from airdeck.core.types import EngineOutput, Mode
from airdeck.platform_layer import IS_WINDOWS, PlatformOS

if IS_WINDOWS:
    from airdeck.platform_layer import (
        VK_B,
        VK_CONTROL,
        VK_F5,
        VK_L,
        VK_LEFT,
        VK_MEDIA_NEXT_TRACK,
        VK_MEDIA_PLAY_PAUSE,
        VK_MEDIA_PREV_TRACK,
        VK_RIGHT,
        VK_VOLUME_DOWN,
        VK_VOLUME_MUTE,
        VK_VOLUME_UP,
    )


class PresentationAdapter(OutputAdapter):
    """Slide navigation, laser pointer cursor, and annotation toggle."""

    mode = Mode.PRESENTATION

    def __init__(self, platform_os: PlatformOS) -> None:
        self._os = platform_os
        self._annotating = False

    def handle(self, output: EngineOutput) -> None:
        if output.radial_menu_open:
            return
        for ev in output.events:
            act = ev.action
            if act == "cursor_move":
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
            elif act == "pinch_start":
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
                self._os.mouse_down("left")
                self._annotating = True
            elif act == "pinch_move":
                self._os.set_cursor_normalized(ev.cursor_x, ev.cursor_y)
            elif act in ("pinch_click", "pinch_end"):
                if self._annotating:
                    self._os.mouse_up("left")
                    self._annotating = False
            elif act == "swipe_right" and IS_WINDOWS:
                self._os.send_key(VK_RIGHT)
            elif act == "swipe_left" and IS_WINDOWS:
                self._os.send_key(VK_LEFT)
            elif act == "thumbs_up" and IS_WINDOWS:
                self._os.send_key(VK_F5)
            elif act == "both_palms_pull" and IS_WINDOWS:
                self._os.send_hotkey(VK_CONTROL, VK_L)
            elif act == "both_palms_push" and IS_WINDOWS:
                self._os.send_key(VK_B)

    def release_all(self) -> None:
        if self._annotating:
            self._os.mouse_up("left")
            self._annotating = False


class MediaAdapter(OutputAdapter):
    """Media playback control: volume, play/pause, seek, mute."""

    mode = Mode.MEDIA

    def __init__(self, platform_os: PlatformOS) -> None:
        self._os = platform_os
        self._vol_accum = 0.0

    def handle(self, output: EngineOutput) -> None:
        if output.radial_menu_open or not IS_WINDOWS:
            return
        for ev in output.events:
            act = ev.action
            if act == "scroll":
                self._vol_accum += ev.scroll_delta
                while self._vol_accum >= 0.45:
                    self._os.send_key(VK_VOLUME_UP)
                    self._vol_accum -= 0.45
                while self._vol_accum <= -0.45:
                    self._os.send_key(VK_VOLUME_DOWN)
                    self._vol_accum += 0.45
            elif act in ("pinch_click", "dwell_select"):
                self._os.send_key(VK_MEDIA_PLAY_PAUSE)
            elif act == "swipe_right":
                self._os.send_key(VK_MEDIA_NEXT_TRACK)
            elif act == "swipe_left":
                self._os.send_key(VK_MEDIA_PREV_TRACK)
            elif act == "thumbs_up":
                self._os.send_key(VK_VOLUME_MUTE)

    def release_all(self) -> None:
        self._vol_accum = 0.0
