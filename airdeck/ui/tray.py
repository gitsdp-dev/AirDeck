"""System tray icon, angular context menu, and global hotkey listener."""

from __future__ import annotations

import logging
from typing import Callable, Optional

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

from airdeck.config import AirDeckConfig
from airdeck.core.pipeline import AirDeckPipeline
from airdeck.core.types import Mode
from airdeck.ui.theme import ThemeManager, create_airdeck_icon

logger = logging.getLogger(__name__)


class AirDeckTray:
    """System tray controller + pynput global hotkey for background operation."""

    def __init__(
        self,
        cfg: AirDeckConfig,
        theme: ThemeManager,
        pipeline: AirDeckPipeline,
        on_open_panel: Callable[[], None],
        on_toggle_overlay: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        self._cfg = cfg
        self._theme = theme
        self._pipeline = pipeline
        self._on_open_panel = on_open_panel
        self._on_toggle_overlay = on_toggle_overlay
        self._on_quit = on_quit

        self._tray = QSystemTrayIcon(create_airdeck_icon(theme))
        self._tray.setToolTip("AirDeck // Holographic Gesture Control")
        self._menu = QMenu()
        self._menu.setFont(theme.mono_font(9))
        self._build_menu()
        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(self._on_activated)
        self._tray.show()

        self._hotkey_listener = None
        self._start_global_hotkey()

    def _build_menu(self) -> None:
        self._menu.clear()
        act_open = QAction("OPEN CONTROL PANEL", self._menu)
        act_open.triggered.connect(self._on_open_panel)
        self._menu.addAction(act_open)

        act_pause = QAction("PAUSE / RESUME", self._menu)
        act_pause.triggered.connect(self._pipeline.toggle_pause)
        self._menu.addAction(act_pause)

        act_overlay = QAction("TOGGLE HUD OVERLAY", self._menu)
        act_overlay.triggered.connect(self._on_toggle_overlay)
        self._menu.addAction(act_overlay)

        self._menu.addSeparator()
        mode_menu = self._menu.addMenu("SWITCH MODE")
        mode_menu.setFont(self._theme.mono_font(9))
        for m in (Mode.DESKTOP, Mode.MODELLING_3D, Mode.PRESENTATION, Mode.MEDIA):
            am = QAction(m.value.upper(), mode_menu)
            am.triggered.connect(lambda _=False, mode=m: self._pipeline.set_mode(mode))
            mode_menu.addAction(am)

        self._menu.addSeparator()
        act_quit = QAction("QUIT AIRDECK", self._menu)
        act_quit.triggered.connect(self._on_quit)
        self._menu.addAction(act_quit)

    def _on_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._on_open_panel()

    def _start_global_hotkey(self) -> None:
        try:
            from pynput import keyboard

            hotkey_str = "<ctrl>+<alt>+a"
            self._hotkey_listener = keyboard.GlobalHotKeys({hotkey_str: self._pipeline.toggle_pause})
            self._hotkey_listener.daemon = True
            self._hotkey_listener.start()
            logger.info("Registered global hotkey %s for Pause/Resume.", hotkey_str)
        except Exception as exc:
            logger.warning("Global hotkey registration failed: %s", exc)

    def refresh_icon(self) -> None:
        self._tray.setIcon(create_airdeck_icon(self._theme))

    def close(self) -> None:
        if self._hotkey_listener is not None:
            try:
                self._hotkey_listener.stop()
            except Exception:
                pass
        self._tray.hide()
