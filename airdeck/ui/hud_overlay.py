"""Fullscreen transparent click-through Tony Stark holographic HUD overlay (60 FPS)."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QFontMetrics, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QWidget

from airdeck.config import AirDeckConfig
from airdeck.core.pipeline import AirDeckPipeline, PipelineSnapshot
from airdeck.core.types import (
    HAND_CONNECTIONS,
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    WRIST,
    AxisLock,
    FilteredHand,
    HandSide,
    Mode,
)
from airdeck.platform_layer import PlatformOS
from airdeck.ui.theme import ThemeManager, chamfer_polygon, draw_corner_brackets


class HUDOverlay(QWidget):
    """Always-on-top, click-through, 60 FPS holographic overlay."""

    RADIAL_ITEMS = [
        ("DESKTOP", Mode.DESKTOP),
        ("3D MODEL", Mode.MODELLING_3D),
        ("PRESENT", Mode.PRESENTATION),
        ("MEDIA", Mode.MEDIA),
        ("PAUSE", None),
        ("CLOSE", None),
    ]

    def __init__(
        self,
        cfg: AirDeckConfig,
        theme: ThemeManager,
        platform_os: PlatformOS,
        pipeline: AirDeckPipeline,
        on_mode_select: Optional[Callable[[Mode], None]] = None,
        on_pause_toggle: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self._cfg = cfg
        self._theme = theme
        self._os = platform_os
        self._pipeline = pipeline
        self._on_mode_select = on_mode_select
        self._on_pause_toggle = on_pause_toggle

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        sw, sh = self._os.screen_size
        self.setGeometry(0, 0, sw, sh)

        # Animation & trail state
        self._boot_start = time.perf_counter()
        self._boot_duration = 1.6
        self._angle = 0.0
        self._trails: Dict[HandSide, Deque[Tuple[float, float]]] = {
            HandSide.LEFT: deque(maxlen=12),
            HandSide.RIGHT: deque(maxlen=12),
        }
        self._shockwaves: List[Tuple[float, float, float, str]] = []  # x, y, t0, color_hex
        self._prev_pinch: Dict[HandSide, bool] = {HandSide.LEFT: False, HandSide.RIGHT: False}
        self._fade_alpha: Dict[HandSide, float] = {HandSide.LEFT: 0.0, HandSide.RIGHT: 0.0}

        # Adaptive effects tier
        self._eff_tier = "high"
        self._slow_frames = 0
        self._fast_frames = 0

        # Pre-rendered sprite cache (zero per-frame allocations)
        self._glow_cyan: Optional[QPixmap] = None
        self._glow_amber: Optional[QPixmap] = None
        self._rebuild_sprite_cache()

        # 60 FPS UI timer
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._os.make_window_click_through(int(self.winId()))

    def start(self) -> None:
        self._boot_start = time.perf_counter()
        if self._cfg.ui.overlay_enabled and self._cfg.ui.overlay_mode != "off":
            self.show()
            self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self.hide()

    def apply_config(self, cfg: AirDeckConfig) -> None:
        self._cfg = cfg
        self._rebuild_sprite_cache()
        if not cfg.ui.overlay_enabled or cfg.ui.overlay_mode == "off":
            self.stop()
        elif not self.isVisible():
            self.show()
            self._timer.start()

    def _rebuild_sprite_cache(self) -> None:
        pal = self._theme.palette
        self._glow_cyan = self._make_glow_sprite(pal.accent, 64)
        self._glow_amber = self._make_glow_sprite(pal.engaged, 64)

    def _make_glow_sprite(self, color_hex: str, size: int) -> QPixmap:
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx, cy = size / 2.0, size / 2.0
        for r, a in ((size * 0.45, 22), (size * 0.30, 45), (size * 0.16, 90)):
            c = self._theme.qcolor(color_hex, a)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            # Angular octagon glow sprite
            pts = [
                QPointF(cx + r * math.cos(k * math.pi / 4.0), cy + r * math.sin(k * math.pi / 4.0))
                for k in range(8)
            ]
            p.drawPolygon(QPolygonF(pts))
        p.end()
        return pm

    def _on_tick(self) -> None:
        self._angle = (self._angle + 1.8) % 360.0
        # Adaptive refresh: 60 FPS while hands/animations active, 15 FPS when idle
        snap = self._pipeline.get_latest_snapshot()
        now = time.perf_counter()
        active = (
            (now - self._boot_start) < self._boot_duration
            or bool(self._shockwaves)
            or self._fade_alpha[HandSide.LEFT] > 0.02
            or self._fade_alpha[HandSide.RIGHT] > 0.02
            or (
                snap is not None
                and (
                    snap.hands[HandSide.LEFT].visible
                    or snap.hands[HandSide.RIGHT].visible
                    or snap.engine.radial_menu_open
                )
            )
        )
        target_ms = 16 if active else 66
        if self._timer.interval() != target_ms:
            self._timer.setInterval(target_ms)
        self.update()

    def paintEvent(self, event) -> None:
        t0 = time.perf_counter()
        if not self._cfg.ui.overlay_enabled or self._cfg.ui.overlay_mode == "off":
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setOpacity(max(0.15, min(1.0, self._cfg.ui.overlay_opacity)))

        now = time.perf_counter()
        boot_elapsed = now - self._boot_start
        if boot_elapsed < self._boot_duration:
            self._draw_boot_sequence(p, boot_elapsed / self._boot_duration)

        snap: Optional[PipelineSnapshot] = self._pipeline.get_latest_snapshot()
        if snap is None:
            return

        tier = self._cfg.ui.effects_tier
        if tier == "auto":
            tier = self._eff_tier

        # Minimal mode: only top status bar + primary reticle
        minimal = self._cfg.ui.overlay_mode == "minimal"

        # 1. Top-center compact telemetry pill
        if self._cfg.ui.show_fps_hud:
            self._draw_status_strip(p, snap)

        # 2. Axis-lock full-screen guide line
        if snap.engine.axis_lock != AxisLock.FREE:
            self._draw_axis_lock_line(p, snap)

        # 3. Two-hand link beam & bounding frame
        if not minimal and snap.engine.two_hand_visual.active:
            self._draw_two_hand_bridge(p, snap)

        # 4. Per-hand skeleton + layered holographic reticle
        preds = self._pipeline.predict_hands_for_hud(now)
        for side in (HandSide.LEFT, HandSide.RIGHT):
            hand = snap.hands[side]
            if hand.visible:
                self._fade_alpha[side] = min(1.0, self._fade_alpha[side] + 0.25)
            else:
                self._fade_alpha[side] = max(0.0, self._fade_alpha[side] - 0.12)

            if self._fade_alpha[side] <= 0.02:
                self._trails[side].clear()
                continue

            if not minimal and self._cfg.ui.skeleton_mode != "off" and hand.visible:
                self._draw_hand_skeleton(p, hand, tier)

            # Determine screen cursor coordinates on the index fingertip for both hands
            if side in preds and hand.visible and not hand.is_held:
                nx, ny = preds[side]
            else:
                nx, ny = float(hand.index_tip[0]), float(hand.index_tip[1])

            # Map through active region; use 60 FPS prediction during smooth pointing,
            # or locked engine cursor during pinch/precision
            ar = self._cfg.gesture.active_region
            other_side = HandSide.LEFT if side == HandSide.RIGHT else HandSide.RIGHT
            is_active_hand = (side.value == self._cfg.hand_state.dominant_hand) or (not snap.hands[other_side].visible)
            if hand.visible:
                use_pred_cursor = (
                    is_active_hand
                    and snap.engine.state.value == "POINTING"
                    and not snap.engine.precision_active
                    and not hand.pre_pinching
                    and not hand.is_held
                    and side in preds
                )
                if use_pred_cursor:
                    sx = max(0.0, min(1.0, (nx - ar.x_min) / max(0.05, ar.x_max - ar.x_min))) * self.width()
                    sy = max(0.0, min(1.0, (ny - ar.y_min) / max(0.05, ar.y_max - ar.y_min))) * self.height()
                elif is_active_hand and snap.engine.state.value in ("POINTING", "PINCHING", "PRECISION"):
                    sx = snap.engine.cursor_x * self.width()
                    sy = snap.engine.cursor_y * self.height()
                else:
                    sx = max(0.0, min(1.0, (nx - ar.x_min) / max(0.05, ar.x_max - ar.x_min))) * self.width()
                    sy = max(0.0, min(1.0, (ny - ar.y_min) / max(0.05, ar.y_max - ar.y_min))) * self.height()
            else:
                if not self._trails[side]:
                    continue
                sx, sy = self._trails[side][-1]

            if hand.visible:
                self._trails[side].append((sx, sy))

            # Trigger pinch shockwave on rising edge
            if hand.pinching and not self._prev_pinch[side]:
                self._shockwaves.append((sx, sy, now, self._theme.palette.engaged))
            self._prev_pinch[side] = hand.pinching

            self._draw_reticle(p, side, hand, sx, sy, snap, tier, self._fade_alpha[side])

        # 5. Shockwave pulses (sharp expanding diamonds)
        alive_waves = []
        for wx, wy, wt0, wcol in self._shockwaves:
            age = now - wt0
            if age < 0.32:
                alive_waves.append((wx, wy, wt0, wcol))
                prog = age / 0.32
                r = 16.0 + prog * 46.0
                alpha = int(220 * (1.0 - prog))
                p.setPen(QPen(self._theme.qcolor(wcol, alpha), 1.8))
                p.setBrush(Qt.BrushStyle.NoBrush)
                poly = QPolygonF([
                    QPointF(wx, wy - r),
                    QPointF(wx + r, wy),
                    QPointF(wx, wy + r),
                    QPointF(wx - r, wy),
                ])
                p.drawPolygon(poly)
        self._shockwaves = alive_waves

        # 6. Summonable Radial Menu (octagonal segmented wedges)
        if snap.engine.radial_menu_open:
            self._draw_radial_menu(p, snap)

        # Adaptive effects tier controller
        paint_ms = (time.perf_counter() - t0) * 1000.0
        if self._cfg.ui.effects_tier == "auto":
            if paint_ms > 12.0 or snap.metrics.pipeline_fps < 22.0 and snap.metrics.pipeline_fps > 1.0:
                self._slow_frames += 1
                self._fast_frames = 0
                if self._slow_frames > 20:
                    self._eff_tier = "low" if self._eff_tier == "medium" else "medium"
                    self._slow_frames = 0
            else:
                self._fast_frames += 1
                self._slow_frames = 0
                if self._fast_frames > 120 and self._eff_tier != "high":
                    self._eff_tier = "high"
                    self._fast_frames = 0

    def _draw_boot_sequence(self, p: QPainter, prog: float) -> None:
        pal = self._theme.palette
        # Scanline sweep across screen
        scan_y = prog * self.height()
        p.setPen(QPen(self._theme.qcolor(pal.accent, 140), 2.0))
        p.drawLine(QPointF(0, scan_y), QPointF(self.width(), scan_y))

        # Boot banner (auto-sized with generous padding)
        msg = "SYS//AIRDECK HUD INITIALIZING..."
        p.setFont(self._theme.display_font(10, bold=True, spacing=2.5))
        bw = max(440.0, float(QFontMetrics(p.font()).horizontalAdvance(msg)) + 56.0)
        box = QRectF((self.width() - bw) * 0.5, self.height() * 0.14, bw, 44.0)
        p.setBrush(self._theme.qcolor(pal.bg_panel, 200))
        p.setPen(QPen(self._theme.qcolor(pal.accent, 180), 1.2))
        p.drawPolygon(chamfer_polygon(box, 10.0))
        p.setPen(self._theme.qcolor(pal.accent_bright))
        p.drawText(box.adjusted(16.0, 2.0, -16.0, -2.0), Qt.AlignmentFlag.AlignCenter, msg)

    def _draw_status_strip(self, p: QPainter, snap: PipelineSnapshot) -> None:
        pal = self._theme.palette
        m = snap.metrics
        if snap.engine.paused:
            state_str = "PAUSED (CTRL+ALT+A OR BOTH FISTS)"
        elif m.auto_paused:
            state_str = "STANDBY (SHOW HAND)"
        else:
            state_str = snap.engine.state.value
        axis_str = snap.engine.axis_lock.value
        prec_str = " | PREC" if snap.engine.precision_active else ""
        txt = (
            f"MODE:{snap.engine.mode.value.upper()}  |  "
            f"STATE:{state_str}{prec_str}  |  "
            f"AXIS:{axis_str}  |  "
            f"{m.pipeline_fps:.0f} FPS  {m.latency_ms:.0f}ms"
        )
        p.setFont(self._theme.mono_font(8, bold=True, spacing=1.0))
        w = max(560.0, float(QFontMetrics(p.font()).horizontalAdvance(txt)) + 48.0)
        h = 30.0
        rect = QRectF((self.width() - w) * 0.5, 10.0, w, h)
        p.setBrush(self._theme.qcolor(pal.bg_panel, 195))
        border_col = pal.engaged if snap.engine.paused else pal.accent
        p.setPen(QPen(self._theme.qcolor(border_col, 160), 1.0))
        p.drawPolygon(chamfer_polygon(rect, 8.0))

        p.setPen(self._theme.qcolor(pal.engaged if snap.engine.paused else pal.accent_bright))
        p.drawText(rect.adjusted(14.0, 2.0, -14.0, -2.0), Qt.AlignmentFlag.AlignCenter, txt)

        if m.low_light:
            warn_txt = "WARN // LOW LIGHT DETECTED"
            ww = max(260.0, float(QFontMetrics(p.font()).horizontalAdvance(warn_txt)) + 36.0)
            warn_r = QRectF((self.width() - ww) * 0.5, 44.0, ww, 24.0)
            p.setBrush(self._theme.qcolor(pal.bg_panel, 210))
            p.setPen(QPen(self._theme.qcolor(pal.engaged, 200), 1.0))
            p.drawPolygon(chamfer_polygon(warn_r, 5.0))
            p.setPen(self._theme.qcolor(pal.engaged))
            p.drawText(warn_r.adjusted(10.0, 1.0, -10.0, -1.0), Qt.AlignmentFlag.AlignCenter, warn_txt)

    def _draw_axis_lock_line(self, p: QPainter, snap: PipelineSnapshot) -> None:
        pal = self._theme.palette
        axis = snap.engine.axis_lock
        col_hex = pal.axis_x if axis == AxisLock.X else (pal.axis_y if axis == AxisLock.Y else pal.axis_z)
        p.setPen(QPen(self._theme.qcolor(col_hex, 120), 1.0, Qt.PenStyle.DashLine))
        if axis == AxisLock.X:
            cy = self.height() * 0.5
            p.drawLine(QPointF(0, cy), QPointF(self.width(), cy))
        elif axis == AxisLock.Y:
            cx = self.width() * 0.5
            p.drawLine(QPointF(cx, 0), QPointF(cx, self.height()))
        else:
            cx, cy = self.width() * 0.5, self.height() * 0.5
            p.drawLine(QPointF(cx - 180, cy + 180), QPointF(cx + 180, cy - 180))

    def _draw_hand_skeleton(self, p: QPainter, hand: FilteredHand, tier: str) -> None:
        pal = self._theme.palette
        skel_mode = self._cfg.ui.skeleton_mode
        lm = hand.landmarks
        w, h = self.width(), self.height()
        col_hex = pal.engaged if hand.pinching else pal.accent
        alpha = 110 if hand.is_held else 185

        if skel_mode in ("full", "light"):
            # Faint translucent palm fill in high tier
            if tier == "high" and skel_mode == "full":
                palm_poly = QPolygonF([
                    QPointF(float(lm[WRIST, 0]) * w, float(lm[WRIST, 1]) * h),
                    QPointF(float(lm[INDEX_MCP, 0]) * w, float(lm[INDEX_MCP, 1]) * h),
                    QPointF(float(lm[MIDDLE_MCP, 0]) * w, float(lm[MIDDLE_MCP, 1]) * h),
                    QPointF(float(lm[PINKY_MCP, 0]) * w, float(lm[PINKY_MCP, 1]) * h),
                ])
                p.setBrush(self._theme.qcolor(col_hex, 18))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawPolygon(palm_poly)

            p.setPen(QPen(self._theme.qcolor(col_hex, alpha), 1.2))
            for a, b in HAND_CONNECTIONS:
                p.drawLine(
                    QPointF(float(lm[a, 0]) * w, float(lm[a, 1]) * h),
                    QPointF(float(lm[b, 0]) * w, float(lm[b, 1]) * h),
                )

            # Diamond joint markers
            p.setBrush(self._theme.qcolor(pal.accent_bright, alpha))
            p.setPen(Qt.PenStyle.NoPen)
            indices = range(21) if skel_mode == "full" else (0, 4, 8, 12, 16, 20)
            for idx in indices:
                jx = float(lm[idx, 0]) * w
                jy = float(lm[idx, 1]) * h
                r = 3.2 if idx in (4, 8, 12, 16, 20) else 2.0
                p.drawPolygon(QPolygonF([QPointF(jx, jy - r), QPointF(jx + r, jy), QPointF(jx, jy + r), QPointF(jx - r, jy)]))

        # Wrist mono tag
        wx, wy = float(lm[WRIST, 0]) * w, float(lm[WRIST, 1]) * h
        tag = f"{hand.side.value[0].upper()}-HAND // {hand.confidence:.2f}"
        p.setFont(self._theme.mono_font(7, spacing=0.8))
        p.setPen(self._theme.qcolor(pal.text_secondary, alpha))
        p.drawText(QPointF(wx + 12, wy + 4), tag)

    def _draw_reticle(
        self,
        p: QPainter,
        side: HandSide,
        hand: FilteredHand,
        sx: float,
        sy: float,
        snap: PipelineSnapshot,
        tier: str,
        fade: float,
    ) -> None:
        pal = self._theme.palette
        engaged = hand.pinching
        precision = snap.engine.precision_active
        col_hex = pal.engaged if engaged else pal.accent
        base_alpha = int((140 if hand.is_held else 240) * fade)
        col = self._theme.qcolor(col_hex, base_alpha)

        # 1. Motion trail (8-12 angular streaks)
        if tier in ("high", "medium") and len(self._trails[side]) >= 2:
            pts = list(self._trails[side])
            n = len(pts)
            for i in range(1, n):
                frac = i / n
                p.setPen(QPen(self._theme.qcolor(col_hex, int(130 * frac * fade)), max(1.0, 2.5 * frac)))
                p.drawLine(QPointF(*pts[i - 1]), QPointF(*pts[i]))

        # 2. Cached additive-style glow sprite
        if tier == "high":
            sprite = self._glow_amber if engaged else self._glow_cyan
            if sprite is not None:
                p.drawPixmap(int(sx - 32), int(sy - 32), sprite)

        # 3. Solid diamond core + crosshair gap
        core_r = 3.5 if precision else 4.5
        p.setBrush(self._theme.qcolor(pal.accent_bright, base_alpha))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QPolygonF([
            QPointF(sx, sy - core_r),
            QPointF(sx + core_r, sy),
            QPointF(sx, sy + core_r),
            QPointF(sx - core_r, sy),
        ]))

        # 4. Segmented counter-rotating polygon arc ring (6 segments)
        ring_r = 16.0 if precision else 22.0
        rot = 0.0 if engaged else self._angle
        pen = QPen(col, 1.5, Qt.PenStyle.DashLine if hand.is_held else Qt.PenStyle.SolidLine)
        p.setPen(pen)
        for seg in range(6):
            a0 = math.radians(rot + seg * 60.0 + 8.0)
            a1 = math.radians(rot + seg * 60.0 + 44.0)
            am = 0.5 * (a0 + a1)
            p1 = QPointF(sx + ring_r * math.cos(a0), sy + ring_r * math.sin(a0))
            pm = QPointF(sx + ring_r * math.cos(am), sy + ring_r * math.sin(am))
            p2 = QPointF(sx + ring_r * math.cos(a1), sy + ring_r * math.sin(a1))
            p.drawPolyline(QPolygonF([p1, pm, p2]))

        # 5. Four pinch-reactive corner brackets
        spread = 10.0 + max(0.0, min(1.0, (hand.pinch_distance - 0.15) / 0.55)) * 18.0
        if precision:
            spread *= 0.78
        b_rect = QRectF(sx - spread, sy - spread, spread * 2.0, spread * 2.0)
        draw_corner_brackets(p, b_rect, self._theme.qcolor(pal.accent_bright, base_alpha), length=6.0, thickness=1.5)

        # 6. Dwell-select segmented fill ring
        if snap.engine.dwell_progress > 0.01 and side.value == self._cfg.hand_state.dominant_hand:
            segs = 12
            filled = int(round(snap.engine.dwell_progress * segs))
            p.setPen(QPen(self._theme.qcolor(pal.success, 230), 2.5))
            dr = ring_r + 6.0
            for k in range(filled):
                a0 = math.radians(-90.0 + k * (360.0 / segs) + 3.0)
                a1 = math.radians(-90.0 + (k + 1) * (360.0 / segs) - 3.0)
                p.drawLine(QPointF(sx + dr * math.cos(a0), sy + dr * math.sin(a0)), QPointF(sx + dr * math.cos(a1), sy + dr * math.sin(a1)))

        # 7. Floating gesture chip with leader line
        chip = snap.engine.active_gesture_chips.get(side)
        if precision and side.value == self._cfg.hand_state.dominant_hand:
            chip = f"PRECISION {self._cfg.gesture.precision_gain:.2f}x"
        if chip:
            cx0, cy0 = sx + spread + 14.0, sy - spread - 12.0
            p.setFont(self._theme.mono_font(7, bold=True, spacing=0.8))
            cw = max(110.0, float(QFontMetrics(p.font()).horizontalAdvance(chip)) + 24.0)
            p.setPen(QPen(self._theme.qcolor(col_hex, 170), 1.0))
            p.drawLine(QPointF(sx + spread * 0.7, sy - spread * 0.7), QPointF(cx0, cy0 + 10.0))
            chip_r = QRectF(cx0, cy0, cw, 20.0)
            p.setBrush(self._theme.qcolor(pal.bg_panel, 210))
            p.drawPolygon(chamfer_polygon(chip_r, 4.0))
            p.setPen(self._theme.qcolor(pal.accent_bright))
            p.drawText(chip_r.adjusted(8.0, 1.0, -8.0, -1.0), Qt.AlignmentFlag.AlignCenter, chip)

    def _draw_two_hand_bridge(self, p: QPainter, snap: PipelineSnapshot) -> None:
        pal = self._theme.palette
        info = snap.engine.two_hand_visual
        w, h = self.width(), self.height()
        p1 = QPointF(info.left_pos[0] * w, info.left_pos[1] * h)
        p2 = QPointF(info.right_pos[0] * w, info.right_pos[1] * h)

        # Glowing link beam
        p.setPen(QPen(self._theme.qcolor(pal.engaged, 180), 1.8))
        p.drawLine(p1, p2)

        # Midpoint readout chip
        mid = QPointF(0.5 * (p1.x() + p2.x()), 0.5 * (p1.y() + p2.y()))
        txt = f"SCALE {info.scale_factor:.2f}x | ROLL {info.roll_deg:+.0f}° | DIST {info.distance:.2f}"
        p.setFont(self._theme.mono_font(8, bold=True))
        bw = max(270.0, float(QFontMetrics(p.font()).horizontalAdvance(txt)) + 32.0)
        box = QRectF(mid.x() - bw * 0.5, mid.y() - 14.0, bw, 28.0)
        p.setBrush(self._theme.qcolor(pal.bg_panel, 225))
        p.setPen(QPen(self._theme.qcolor(pal.engaged, 210), 1.2))
        p.drawPolygon(chamfer_polygon(box, 6.0))
        p.setPen(self._theme.qcolor(pal.accent_bright))
        p.drawText(box.adjusted(10.0, 2.0, -10.0, -2.0), Qt.AlignmentFlag.AlignCenter, txt)

        # Holographic bounding frame around both hands
        pad = 40.0
        min_x, max_x = min(p1.x(), p2.x()) - pad, max(p1.x(), p2.x()) + pad
        min_y, max_y = min(p1.y(), p2.y()) - pad, max(p1.y(), p2.y()) + pad
        draw_corner_brackets(p, QRectF(min_x, min_y, max_x - min_x, max_y - min_y), self._theme.qcolor(pal.engaged, 160), length=16.0, thickness=1.5)

    def _draw_radial_menu(self, p: QPainter, snap: PipelineSnapshot) -> None:
        pal = self._theme.palette
        cx = snap.engine.radial_menu_pos[0] * self.width()
        cy = snap.engine.radial_menu_pos[1] * self.height()
        r_in, r_out = 46.0, 126.0
        n = len(self.RADIAL_ITEMS)

        # Highlight wedge currently hovered by cursor
        cur_x = snap.engine.cursor_x * self.width()
        cur_y = snap.engine.cursor_y * self.height()
        hover_deg = (math.degrees(math.atan2(cur_y - cy, cur_x - cx)) + 90.0) % 360.0
        hover_idx = int(hover_deg // (360.0 / n)) % n

        for i, (label, mode) in enumerate(self.RADIAL_ITEMS):
            a0 = math.radians(-90.0 + i * (360.0 / n) + 3.0)
            a1 = math.radians(-90.0 + (i + 1) * (360.0 / n) - 3.0)
            wedge = QPolygonF([
                QPointF(cx + r_in * math.cos(a0), cy + r_in * math.sin(a0)),
                QPointF(cx + r_out * math.cos(a0), cy + r_out * math.sin(a0)),
                QPointF(cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)),
                QPointF(cx + r_in * math.cos(a1), cy + r_in * math.sin(a1)),
            ])
            active = mode == snap.engine.mode
            hovered = i == hover_idx
            p.setBrush(self._theme.qcolor(pal.engaged if (active or hovered) else pal.bg_panel, 225 if hovered else (190 if active else 220)))
            p.setPen(QPen(self._theme.qcolor(pal.accent_bright if hovered else pal.accent, 230), 1.6 if hovered else 1.2))
            p.drawPolygon(wedge)

            am = 0.5 * (a0 + a1)
            rm = 0.5 * (r_in + r_out)
            tx, ty = cx + rm * math.cos(am), cy + rm * math.sin(am)
            p.setFont(self._theme.display_font(8, bold=True, spacing=1.0))
            p.setPen(self._theme.qcolor(pal.bg_deep if active else pal.accent_bright))
            p.drawText(QRectF(tx - 42, ty - 10, 84, 20), Qt.AlignmentFlag.AlignCenter, label)
