"""Frameless JARVIS-style AirDeck Control Panel window."""

from __future__ import annotations

import logging
from typing import Callable, Optional

from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from airdeck import __version__
from airdeck.config import AirDeckConfig, save_config
from airdeck.core.calibration import CalibrationStep, apply_calibration
from airdeck.core.pipeline import AirDeckPipeline, PipelineSnapshot
from airdeck.core.types import HandSide, Mode
from airdeck.platform_layer import PlatformOS
from airdeck.ui.theme import ThemeManager, chamfer_polygon, create_airdeck_icon, draw_corner_brackets
from airdeck.ui.widgets.hud_widgets import (
    AngularToggle,
    CameraPreviewWidget,
    ChamferButton,
    ChamferPanel,
    ChamferTabBar,
    PerfGraphWidget,
    SegmentedSlider,
)

logger = logging.getLogger(__name__)


class AirDeckMainWindow(QWidget):
    """Frameless, chamfered, translucent glass Control Panel."""

    def __init__(
        self,
        cfg: AirDeckConfig,
        theme: ThemeManager,
        platform_os: PlatformOS,
        pipeline: AirDeckPipeline,
        on_config_changed: Callable[[AirDeckConfig], None],
        on_quit: Callable[[], None],
    ) -> None:
        super().__init__()
        self._cfg = cfg
        self._theme = theme
        self._os = platform_os
        self._pipeline = pipeline
        self._on_config_changed = on_config_changed
        self._on_quit = on_quit
        self._drag_pos: Optional[QPoint] = None

        self.setWindowTitle("AirDeck // HUD Control")
        self.setWindowIcon(create_airdeck_icon(self._theme))
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(1060, 700)
        self.setMinimumSize(920, 620)

        self._build_ui()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)  # ~30 Hz UI refresh
        self._ui_timer.timeout.connect(self._refresh_from_pipeline)
        self._ui_timer.start()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 14)
        root.setSpacing(10)

        # Custom angular title bar
        title_bar = QHBoxLayout()
        title_bar.setContentsMargins(4, 2, 4, 2)
        self._lbl_title = QLabel(f"SYS//AIRDECK v{__version__}  —  HOLOGRAPHIC GESTURE INTERFACE")
        self._lbl_title.setFont(self._theme.display_font(11, bold=True, spacing=2.2))
        self._lbl_title.setStyleSheet(f"color: {self._theme.palette.accent_bright};")
        title_bar.addWidget(self._lbl_title)
        title_bar.addStretch()

        self._btn_min = ChamferButton("_", self._theme)
        self._btn_min.setFixedSize(36, 26)
        self._btn_min.clicked.connect(self.hide)
        title_bar.addWidget(self._btn_min)

        self._btn_close = ChamferButton("X", self._theme, accent_override=self._theme.palette.danger)
        self._btn_close.setFixedSize(36, 26)
        self._btn_close.clicked.connect(self.hide)
        title_bar.addWidget(self._btn_close)
        root.addLayout(title_bar)

        # Tab bar
        self._tabs = ChamferTabBar(
            ["Dashboard", "Gestures", "Calibration", "Modes", "Performance", "Settings", "About"],
            self._theme,
        )
        self._stack = QStackedWidget()
        self._tabs.tabChanged.connect(self._stack.setCurrentIndex)
        root.addWidget(self._tabs)
        root.addWidget(self._stack, 1)

        self._build_dashboard_tab()
        self._build_gestures_tab()
        self._build_calibration_tab()
        self._build_modes_tab()
        self._build_performance_tab()
        self._build_settings_tab()
        self._build_about_tab()

    # ------------------------------------------------------------------
    # Tabs
    # ------------------------------------------------------------------
    def _build_dashboard_tab(self) -> None:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setSpacing(10)

        # Left: Camera preview panel
        cam_panel = ChamferPanel(self._theme, "OPTICAL SENSOR FEED", "CAM // 01")
        self._preview = CameraPreviewWidget(self._theme)
        cam_panel.body_layout.addWidget(self._preview, 1)

        cam_ctrl = QHBoxLayout()
        cam_ctrl.setSpacing(10)
        self._toggle_preview = AngularToggle("LIVE PREVIEW", self._theme, self._cfg.ui.preview_enabled)
        self._toggle_preview.toggled.connect(self._on_toggle_preview)
        cam_ctrl.addWidget(self._toggle_preview)
        cam_ctrl.addStretch(1)

        self._btn_pause = ChamferButton("PAUSE TRACKING", self._theme, accent_override=self._theme.palette.engaged)
        self._btn_pause.clicked.connect(self._on_pause_clicked)
        cam_ctrl.addWidget(self._btn_pause)

        self._btn_reset = ChamferButton("RESET SENSOR", self._theme)
        self._btn_reset.clicked.connect(self._pipeline.reset_tracker)
        cam_ctrl.addWidget(self._btn_reset)

        self._btn_estop = ChamferButton("FAILSAFE STOP", self._theme, accent_override=self._theme.palette.danger)
        self._btn_estop.clicked.connect(self._pipeline.emergency_stop)
        cam_ctrl.addWidget(self._btn_estop)
        cam_panel.body_layout.addLayout(cam_ctrl)
        grid.addWidget(cam_panel, 0, 0, 2, 1)

        # Top-right: Telemetry readout
        tele_panel = ChamferPanel(self._theme, "SYSTEM TELEMETRY", "LIVE // METRICS")
        self._lbl_mode_state = QLabel("MODE: DESKTOP  |  STATE: IDLE")
        self._lbl_mode_state.setFont(self._theme.display_font(10, bold=True, spacing=1.5))
        tele_panel.body_layout.addWidget(self._lbl_mode_state)

        self._lbl_perf_line = QLabel("FPS: 0.0  |  LATENCY: 0.0 ms  |  CPU: 0.0%  |  RAM: 0 MB")
        self._lbl_perf_line.setFont(self._theme.mono_font(9, bold=True))
        tele_panel.body_layout.addWidget(self._lbl_perf_line)

        self._lbl_axis_prec = QLabel("AXIS LOCK: FREE  |  PRECISION: OFF")
        self._lbl_axis_prec.setFont(self._theme.mono_font(9))
        tele_panel.body_layout.addWidget(self._lbl_axis_prec)
        grid.addWidget(tele_panel, 0, 1)

        # Bottom-right: Per-hand status
        hand_panel = ChamferPanel(self._theme, "BIOMETRIC HAND STATE", "DUAL // TRACK")
        self._lbl_left_hand = QLabel("L-HAND: OFFLINE")
        self._lbl_left_hand.setFont(self._theme.mono_font(9))
        self._lbl_right_hand = QLabel("R-HAND: OFFLINE")
        self._lbl_right_hand.setFont(self._theme.mono_font(9))
        self._lbl_cam_warn = QLabel("SENSOR STATUS: OK")
        self._lbl_cam_warn.setFont(self._theme.mono_font(8))
        hand_panel.body_layout.addWidget(self._lbl_left_hand)
        hand_panel.body_layout.addWidget(self._lbl_right_hand)
        hand_panel.body_layout.addWidget(self._lbl_cam_warn)
        hand_panel.body_layout.addStretch()
        grid.addWidget(hand_panel, 1, 1)

        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        self._stack.addWidget(page)

    def _build_gestures_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        panel = ChamferPanel(self._theme, "GESTURE MAPPING MATRIX", "ACTIVE // BINDINGS")
        rows = [
            ("INDEX POINT", "Cursor move (Desktop / 3D) / Laser pointer (Presentation)"),
            ("FIRM PINCH (THUMB+INDEX)", "Click & Drag (Desktop / 3D) / Clutch Translate (Blender UDP)"),
            ("THUMB + MIDDLE PINCH", "Right-Click (Desktop / 3D Context Menu)"),
            ("TWO FINGERS (V-SIGN) + MOVE", "Smooth Scroll (Desktop) / Volume (Media) / Zoom (3D)"),
            ("FULL OPEN PALM SWIPE", "Window Switch (Alt+Tab) / Task View (Swipe Up) / Slide"),
            ("BOTH PALMS HOLD (0.75s)", "Summon Holographic Radial Mode Menu"),
            ("RIGHT FIST (3D / DESKTOP)", "Orbit Viewport (3D) / Neutral Hand Rest Clutch (Desktop)"),
            ("LEFT FIST HELD", "Precision Mode (0.15x relative micro-control)"),
            ("LEFT PINKY UP", "Cycle Axis Lock: FREE -> X -> Y -> Z"),
            ("BOTH PINCH (<=150ms SYNC)", "Scale / Roll / Pan / Anchor-Orbit (3D)"),
            ("BOTH FISTS (1.2s)", "Global Pause / Resume Failsafe"),
        ]
        for gest, desc in rows:
            r = QHBoxLayout()
            lg = QLabel(gest)
            lg.setFixedWidth(230)
            lg.setFont(self._theme.mono_font(9, bold=True))
            lg.setStyleSheet(f"color: {self._theme.palette.accent_bright};")
            ld = QLabel(desc)
            ld.setFont(self._theme.mono_font(9))
            r.addWidget(lg)
            r.addWidget(ld, 1)
            panel.body_layout.addLayout(r)
        panel.body_layout.addStretch()
        layout.addWidget(panel)
        self._stack.addWidget(page)

    def _build_calibration_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        panel = ChamferPanel(self._theme, "OPTICAL CALIBRATION WIZARD", "PROFILE // TUNING")
        self._lbl_cal_step = QLabel("STEP: IDLE — PRESS START TO CALIBRATE HAND SIZE, PINCH & ACTIVE REGION")
        self._lbl_cal_step.setFont(self._theme.display_font(9, bold=True))
        panel.body_layout.addWidget(self._lbl_cal_step)

        self._lbl_cal_prog = QLabel("PROGRESS: 0%")
        self._lbl_cal_prog.setFont(self._theme.mono_font(9))
        panel.body_layout.addWidget(self._lbl_cal_prog)

        row = QHBoxLayout()
        self._cal_profile_input = QLineEdit(self._cfg.calibration.profile_name)
        self._cal_profile_input.setFixedWidth(200)
        row.addWidget(QLabel("PROFILE:"))
        row.addWidget(self._cal_profile_input)
        btn_start = ChamferButton("START WIZARD", self._theme)
        btn_start.clicked.connect(self._on_start_calibration)
        row.addWidget(btn_start)
        row.addStretch()
        panel.body_layout.addLayout(row)
        panel.body_layout.addStretch()
        layout.addWidget(panel)
        self._stack.addWidget(page)

    def _build_modes_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        panel = ChamferPanel(self._theme, "OPERATION MODES & BLENDER LINK", "ADAPTER // ROUTING")
        btn_row = QHBoxLayout()
        for m in (Mode.DESKTOP, Mode.MODELLING_3D, Mode.PRESENTATION, Mode.MEDIA):
            b = ChamferButton(m.value.replace("_", " "), self._theme)
            b.clicked.connect(lambda _=False, mode=m: self._pipeline.set_mode(mode))
            btn_row.addWidget(b)
        panel.body_layout.addLayout(btn_row)

        info = QLabel(
            f"BLENDER UDP TARGET: {self._cfg.adapters.blender_host}:{self._cfg.adapters.blender_port}\n"
            "AUTO MODE: Uses Blender Add-on UDP when connected, or Universal 3D Mouse (MMB Orbit / Shift+MMB Pan / Wheel Zoom) in any 3D app.\n"
            "Load 'airdeck/blender_addon/airdeck_receiver.py' in Blender Preferences -> Add-ons for direct object transforms."
        )
        info.setFont(self._theme.mono_font(9))
        panel.body_layout.addWidget(info)

        tr_row = QHBoxLayout()
        tr_row.addWidget(QLabel("3D TRANSPORT:"))
        for t_id, t_lbl in (
            ("auto", "AUTO (BLENDER + 3D MOUSE)"),
            ("blender_udp", "BLENDER UDP ONLY"),
            ("mouse_viewport", "UNIVERSAL 3D MOUSE"),
        ):
            tb = ChamferButton(t_lbl, self._theme)
            tb.clicked.connect(lambda _=False, tid=t_id: self._on_3d_transport(tid))
            tr_row.addWidget(tb)
        tr_row.addStretch()
        panel.body_layout.addLayout(tr_row)
        panel.body_layout.addStretch()
        layout.addWidget(panel)
        self._stack.addWidget(page)

    def _build_performance_tab(self) -> None:
        page = QWidget()
        layout = QGridLayout(page)
        self._g_fps = PerfGraphWidget("PIPELINE FPS", "FPS", 60.0, self._theme)
        self._g_lat = PerfGraphWidget("END-TO-END LATENCY", "ms", 100.0, self._theme, self._theme.palette.engaged)
        self._g_cpu = PerfGraphWidget("CPU UTILIZATION", "%", 100.0, self._theme, self._theme.palette.success)
        self._g_ram = PerfGraphWidget("MEMORY FOOTPRINT", "MB", 600.0, self._theme)
        layout.addWidget(self._g_fps, 0, 0)
        layout.addWidget(self._g_lat, 0, 1)
        layout.addWidget(self._g_cpu, 1, 0)
        layout.addWidget(self._g_ram, 1, 1)
        self._stack.addWidget(page)

    def _build_settings_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        panel = ChamferPanel(self._theme, "FILTER, PRECISION & HUD PARAMETERS", "CONFIG // LIVE")
        grid = QGridLayout()

        self._s_cutoff = SegmentedSlider("MIN CUTOFF (SMOOTHING)", 0.2, 4.0, self._cfg.filters.min_cutoff, self._theme)
        self._s_beta = SegmentedSlider("BETA (SPEED ADAPT)", 0.001, 0.15, self._cfg.filters.beta, self._theme, decimals=3)
        self._s_gain = SegmentedSlider("CURSOR / 3D GAIN", 0.3, 3.0, self._cfg.gesture.gain, self._theme)
        self._s_pgain = SegmentedSlider("PRECISION GAIN", 0.05, 0.5, self._cfg.gesture.precision_gain, self._theme)
        self._s_dead = SegmentedSlider("DEAD ZONE", 0.0, 0.02, self._cfg.gesture.dead_zone, self._theme, decimals=4)
        self._s_pinch = SegmentedSlider("PINCH THRESHOLD", 0.14, 0.36, self._cfg.hand_state.pinch_close_threshold, self._theme, decimals=2)
        self._s_dwell = SegmentedSlider("DWELL TIME", 250.0, 1500.0, self._cfg.gesture.dwell_time_ms, self._theme, decimals=0, suffix=" ms")
        self._s_opac = SegmentedSlider("HUD OPACITY", 0.2, 1.0, self._cfg.ui.overlay_opacity, self._theme)

        sliders = [self._s_cutoff, self._s_beta, self._s_gain, self._s_pgain, self._s_dead, self._s_pinch, self._s_dwell, self._s_opac]
        for idx, sl in enumerate(sliders):
            sl.valueChanged.connect(self._on_settings_modified)
            grid.addWidget(sl, idx // 2, idx % 2)

        panel.body_layout.addLayout(grid)

        toggles = QHBoxLayout()
        self._tog_overlay = AngularToggle("HUD OVERLAY", self._theme, self._cfg.ui.overlay_enabled)
        self._tog_overlay.toggled.connect(self._on_settings_modified)
        toggles.addWidget(self._tog_overlay)

        self._tog_dwell = AngularToggle("DWELL CLICK", self._theme, self._cfg.gesture.dwell_enabled)
        self._tog_dwell.toggled.connect(self._on_settings_modified)
        toggles.addWidget(self._tog_dwell)

        self._tog_win_start = AngularToggle("START WITH WINDOWS", self._theme, self._cfg.ui.start_with_windows)
        self._tog_win_start.toggled.connect(self._on_startup_toggled)
        toggles.addWidget(self._tog_win_start)
        panel.body_layout.addLayout(toggles)

        # Accent color preset buttons
        acc_row = QHBoxLayout()
        acc_row.addWidget(QLabel("ACCENT PRESET:"))
        for preset in ("cyan", "amber", "magenta", "green"):
            b = ChamferButton(preset, self._theme)
            b.clicked.connect(lambda _=False, p=preset: self._on_accent_preset(p))
            acc_row.addWidget(b)
        btn_save = ChamferButton("SAVE CONFIG", self._theme, accent_override=self._theme.palette.success)
        btn_save.clicked.connect(lambda: save_config(self._cfg))
        acc_row.addWidget(btn_save)
        panel.body_layout.addLayout(acc_row)

        layout.addWidget(panel)
        self._stack.addWidget(page)

    def _build_about_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        panel = ChamferPanel(self._theme, "SYSTEM ARCHITECTURE & SPECIFICATION", "ABOUT // SYS")
        txt = QLabel(
            f"AIRDECK v{__version__}\n"
            f"DISPLAY FONT: {self._theme.display_family}  |  MONO FONT: {self._theme.mono_family}\n"
            f"ACTIVE APP FONT: {QApplication.instance().font().family() if QApplication.instance() else 'N/A'}\n"
            "INFERENCE: MediaPipe Hands Lite (CPU-only, max_num_hands=2, model_complexity=0)\n"
            "FILTERING: Vectorized One Euro Filter + 1D Depth Kalman Filter\n"
            "OS CONTROL: Win32 SetCursorPos + SendInput (Zero pyautogui overhead)\n"
        )
        txt.setFont(self._theme.mono_font(9))
        panel.body_layout.addWidget(txt)
        panel.body_layout.addStretch()
        layout.addWidget(panel)
        self._stack.addWidget(page)

    # ------------------------------------------------------------------
    # Slots & Refresh
    # ------------------------------------------------------------------
    def _on_toggle_preview(self, enabled: bool) -> None:
        self._cfg.ui.preview_enabled = enabled
        self._on_config_changed(self._cfg)

    def _on_pause_clicked(self) -> None:
        paused = self._pipeline.toggle_pause()
        self._btn_pause.setText("RESUME TRACKING" if paused else "PAUSE TRACKING")

    def _on_start_calibration(self) -> None:
        self._pipeline.calibration.start()

    def _on_startup_toggled(self, enabled: bool) -> None:
        self._cfg.ui.start_with_windows = enabled
        self._os.set_start_with_windows(enabled)
        save_config(self._cfg)

    def _on_3d_transport(self, transport: str) -> None:
        self._cfg.adapters.modelling_transport = transport
        self._on_config_changed(self._cfg)

    def _on_accent_preset(self, preset: str) -> None:
        self._cfg.ui.accent_preset = preset
        self._theme.set_preset(preset)
        self.setWindowIcon(create_airdeck_icon(self._theme))
        self._on_config_changed(self._cfg)
        self.update()

    def _on_settings_modified(self, *args) -> None:
        self._cfg.filters.min_cutoff = self._s_cutoff.value()
        self._cfg.filters.beta = self._s_beta.value()
        self._cfg.gesture.gain = self._s_gain.value()
        self._cfg.gesture.precision_gain = self._s_pgain.value()
        self._cfg.gesture.dead_zone = self._s_dead.value()
        pinch_close = round(self._s_pinch.value(), 3)
        self._cfg.hand_state.pinch_close_threshold = pinch_close
        self._cfg.hand_state.pinch_release_threshold = round(max(pinch_close + 0.10, pinch_close * 1.5), 3)
        self._cfg.gesture.dwell_time_ms = self._s_dwell.value()
        self._cfg.gesture.dwell_enabled = self._tog_dwell.isChecked()
        self._cfg.ui.overlay_opacity = self._s_opac.value()
        self._cfg.ui.overlay_enabled = self._tog_overlay.isChecked()
        self._on_config_changed(self._cfg)

    def _refresh_from_pipeline(self) -> None:
        if not self.isVisible():
            return
        snap: Optional[PipelineSnapshot] = self._pipeline.get_latest_snapshot()
        if snap is None:
            return
        m = snap.metrics
        e = snap.engine
        want_pause_lbl = "RESUME TRACKING" if e.paused else "PAUSE TRACKING"
        if self._btn_pause.text() != want_pause_lbl:
            self._btn_pause.setText(want_pause_lbl)
        self._lbl_mode_state.setText(f"MODE: {e.mode.value.upper()}  |  STATE: {'PAUSED' if e.paused else e.state.value}")
        self._lbl_perf_line.setText(
            f"FPS: {m.pipeline_fps:.1f}  |  LATENCY: {m.latency_ms:.1f} ms  |  CPU: {m.cpu_percent:.1f}%  |  RAM: {m.ram_mb:.0f} MB"
        )
        self._lbl_axis_prec.setText(
            f"AXIS LOCK: {e.axis_lock.value}  |  PRECISION: {'ACTIVE' if e.precision_active else 'OFF'}  |  AUTO-PAUSE: {'YES' if m.auto_paused else 'NO'}"
        )

        lh = snap.hands[HandSide.LEFT]
        rh = snap.hands[HandSide.RIGHT]
        self._lbl_left_hand.setText(
            f"L-HAND: {'VISIBLE' if lh.visible else 'OFFLINE'} | CONF {lh.confidence:.2f} | PINCH {'YES' if lh.pinching else 'NO'}"
        )
        self._lbl_right_hand.setText(
            f"R-HAND: {'VISIBLE' if rh.visible else 'OFFLINE'} | CONF {rh.confidence:.2f} | PINCH {'YES' if rh.pinching else 'NO'}"
        )
        self._lbl_cam_warn.setText(
            "SENSOR: LOW LIGHT WARNING" if m.low_light else ("SENSOR: CONNECTED" if m.camera_connected else "SENSOR: RECONNECTING...")
        )

        if self._stack.currentIndex() == 0:
            self._preview.update_frame(
                snap.preview_bgr if self._cfg.ui.preview_enabled else None,
                snap.hands,
                self._cfg.gesture.active_region,
                "PREVIEW DISABLED (CPU SAVER)" if not self._cfg.ui.preview_enabled else "WAITING FOR CAMERA...",
            )
        elif self._stack.currentIndex() == 2:
            step = self._pipeline.calibration.step
            prog = int(self._pipeline.calibration.progress * 100)
            self._lbl_cal_step.setText(f"CALIBRATION STEP: {step.value}")
            self._lbl_cal_prog.setText(f"PROGRESS: {prog}%")
            if step == CalibrationStep.COMPLETE:
                res = self._pipeline.calibration.compute_result()
                prof = self._cal_profile_input.text().strip() or "default"
                apply_calibration(self._cfg, res, prof)
                self._on_config_changed(self._cfg)
                self._pipeline.calibration.step = CalibrationStep.IDLE
                self._lbl_cal_step.setText(f"CALIBRATION COMPLETE — PROFILE '{prof}' SAVED")

        self._g_fps.push(m.pipeline_fps)
        self._g_lat.push(m.latency_ms)
        self._g_cpu.push(m.cpu_percent)
        self._g_ram.push(m.ram_mb)

    # ------------------------------------------------------------------
    # Window Paint & Drag
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette
        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        poly = chamfer_polygon(rect, 18.0)
        p.setBrush(QBrush(self._theme.qcolor(pal.bg_deep, 240)))
        p.setPen(QPen(self._theme.qcolor(pal.accent, 175), 1.4))
        p.drawPolygon(poly)

        # Subtle HUD grid
        p.setPen(QPen(self._theme.qcolor(pal.accent, 14), 1.0))
        for gx in range(0, self.width(), 40):
            p.drawLine(QPointF(gx, 0), QPointF(gx, self.height()))
        for gy in range(0, self.height(), 40):
            p.drawLine(QPointF(0, gy), QPointF(self.width(), gy))

        draw_corner_brackets(p, rect, self._theme.qcolor(pal.accent_bright, 220), length=16.0, thickness=2.0)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 44:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_pos = None
