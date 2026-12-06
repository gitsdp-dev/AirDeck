"""Custom-painted futuristic HUD widgets (zero rounded corners, zero system fonts)."""

from __future__ import annotations

from collections import deque
from typing import Callable, Deque, Dict, List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    pyqtProperty,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from airdeck.config import ActiveRegionConfig
from airdeck.core.types import HAND_CONNECTIONS, FilteredHand, HandSide
from airdeck.ui.theme import ThemeManager, chamfer_polygon, draw_corner_brackets


class ChamferPanel(QWidget):
    """Dark translucent HUD container with 45-degree cut corners, 1px glow border, and corner brackets."""

    def __init__(
        self,
        theme: ThemeManager,
        title: str = "",
        tag: str = "",
        cut: float = 12.0,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._title = title.upper()
        self._tag = tag.upper()
        self._cut = cut
        self.body_layout = QVBoxLayout(self)
        top_m = 30 if self._title else 12
        self.body_layout.setContentsMargins(14, top_m, 14, 12)
        self.body_layout.setSpacing(8)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        poly = chamfer_polygon(rect, self._cut)

        fill = self._theme.qcolor(pal.bg_panel, 215)
        p.setBrush(QBrush(fill))
        border = self._theme.qcolor(pal.accent, 95)
        p.setPen(QPen(border, 1.0))
        p.drawPolygon(poly)

        # Subtle inner accent glow line along top
        accent = self._theme.qcolor(pal.accent, 190)
        draw_corner_brackets(p, rect, accent, length=10.0, thickness=1.5)

        if self._title:
            p.setFont(self._theme.display_font(9, bold=True, spacing=2.0))
            p.setPen(self._theme.qcolor(pal.accent_bright))
            p.drawText(QRectF(16, 6, self.width() - 120, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._title)

        if self._tag:
            p.setFont(self._theme.mono_font(7, spacing=1.2))
            p.setPen(self._theme.qcolor(pal.text_muted))
            p.drawText(QRectF(16, 6, self.width() - 32, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._tag)


class ChamferButton(QPushButton):
    """Clipped-corner rectangular button with animated border-light sweep on hover."""

    def __init__(
        self,
        text: str,
        theme: ThemeManager,
        accent_override: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(text.upper(), parent)
        self._theme = theme
        self._accent_override = accent_override
        self._hover_progress = 0.0
        self._anim = QPropertyAnimation(self, b"hoverProgress", self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(34)
        self.setFont(theme.mono_font(9, bold=True, spacing=1.4))

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        txt_w = fm.horizontalAdvance(self.text())
        pad_x = 18 if len(self.text()) <= 2 else 36
        return QSize(max(36, txt_w + pad_x), max(34, fm.height() + 14))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @pyqtProperty(float)
    def hoverProgress(self) -> float:
        return self._hover_progress

    @hoverProgress.setter
    def hoverProgress(self, val: float) -> None:
        self._hover_progress = val
        self.update()

    def enterEvent(self, event) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._hover_progress)
        self._anim.setEndValue(1.0)
        self._anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._hover_progress)
        self._anim.setEndValue(0.0)
        self._anim.start()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette
        acc_hex = self._accent_override or pal.accent
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        poly = chamfer_polygon(rect, 7.0)

        base_alpha = 24 + int(38 * self._hover_progress)
        if self.isDown():
            base_alpha = 90
        p.setBrush(self._theme.qcolor(acc_hex, base_alpha))

        border_alpha = 110 + int(145 * self._hover_progress)
        p.setPen(QPen(self._theme.qcolor(acc_hex, border_alpha), 1.2))
        p.drawPolygon(poly)

        # Animated border-light sweep on top & bottom edge
        if self._hover_progress > 0.02:
            sweep_w = rect.width() * self._hover_progress
            p.setPen(QPen(self._theme.qcolor(pal.accent_bright, int(220 * self._hover_progress)), 2.0))
            p.drawLine(QPointF(rect.left() + 7, rect.top()), QPointF(rect.left() + 7 + sweep_w * 0.85, rect.top()))

        p.setFont(self.font())
        p.setPen(self._theme.qcolor(pal.accent_bright if self._hover_progress > 0.4 else pal.text_primary))
        pad = 4.0 if len(self.text()) <= 2 else 12.0
        p.drawText(rect.adjusted(pad, 2.0, -pad, -2.0), Qt.AlignmentFlag.AlignCenter, self.text())


class AngularToggle(QWidget):
    """Sharp angular binary switch (zero rounded corners)."""

    toggled = pyqtSignal(bool)

    def __init__(self, label: str, theme: ThemeManager, checked: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._label = label.upper()
        self._theme = theme
        self._checked = checked
        self.setMinimumHeight(30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self._theme.mono_font(9, spacing=1.0))
        return QSize(fm.horizontalAdvance(self._label) + 74, 30)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, val: bool) -> None:
        if self._checked != val:
            self._checked = val
            self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._checked = not self._checked
            self.update()
            self.toggled.emit(self._checked)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette

        p.setFont(self._theme.mono_font(9, spacing=1.0))
        p.setPen(self._theme.qcolor(pal.text_primary))
        p.drawText(QRectF(0, 0, self.width() - 62, self.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._label)

        sw_rect = QRectF(self.width() - 52, (self.height() - 18) / 2.0, 50, 18)
        poly = chamfer_polygon(sw_rect, 4.0)
        acc = pal.accent if self._checked else pal.text_muted
        p.setBrush(self._theme.qcolor(acc, 45 if self._checked else 20))
        p.setPen(QPen(self._theme.qcolor(acc, 200), 1.2))
        p.drawPolygon(poly)

        # Sharp sliding block
        knob_x = sw_rect.right() - 22 if self._checked else sw_rect.left() + 3
        knob = QRectF(knob_x, sw_rect.top() + 3, 19, 12)
        p.setBrush(self._theme.qcolor(pal.accent_bright if self._checked else pal.text_muted))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(chamfer_polygon(knob, 2.5))


class SegmentedSlider(QWidget):
    """Custom-painted segmented bar slider with sharp notch handle and mono readout."""

    valueChanged = pyqtSignal(float)

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        value: float,
        theme: ThemeManager,
        decimals: int = 2,
        suffix: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._label = label.upper()
        self._min = min_val
        self._max = max_val
        self._val = max(min_val, min(max_val, value))
        self._theme = theme
        self._decimals = decimals
        self._suffix = suffix
        self._dragging = False
        self.setMinimumHeight(42)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def value(self) -> float:
        return self._val

    def setValue(self, val: float) -> None:
        self._val = max(self._min, min(self._max, val))
        self.update()

    def _update_from_x(self, x: float) -> None:
        ratio = max(0.0, min(1.0, (x - 4.0) / max(1.0, self.width() - 8.0)))
        new_val = self._min + ratio * (self._max - self._min)
        if abs(new_val - self._val) > 1e-6:
            self._val = new_val
            self.update()
            self.valueChanged.emit(self._val)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._update_from_x(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._update_from_x(event.position().x())

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette

        # Label + value readout
        p.setFont(self._theme.mono_font(8, spacing=1.0))
        p.setPen(self._theme.qcolor(pal.text_secondary))
        p.drawText(QRectF(2, 0, self.width() - 75, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._label)

        val_str = f"{self._val:.{self._decimals}f}{self._suffix}"
        p.setFont(self._theme.mono_font(9, bold=True))
        p.setPen(self._theme.qcolor(pal.accent_bright))
        p.drawText(QRectF(2, 0, self.width() - 4, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, val_str)

        # Segmented bar
        y_bar = 25.0
        bar_w = self.width() - 8.0
        segments = 24
        seg_gap = 2.0
        seg_w = max(2.0, (bar_w - (segments - 1) * seg_gap) / segments)
        ratio = (self._val - self._min) / max(1e-6, self._max - self._min)
        active_segs = int(round(ratio * segments))

        for i in range(segments):
            sx = 4.0 + i * (seg_w + seg_gap)
            col = self._theme.qcolor(pal.accent, 210) if i < active_segs else self._theme.qcolor(pal.accent_dim, 90)
            p.fillRect(QRectF(sx, y_bar, seg_w, 8.0), col)

        # Sharp diamond/notch handle
        hx = 4.0 + ratio * bar_w
        notch = QPolygonF([
            QPointF(hx, y_bar - 4),
            QPointF(hx + 5, y_bar + 4),
            QPointF(hx, y_bar + 12),
            QPointF(hx - 5, y_bar + 4),
        ])
        p.setBrush(self._theme.qcolor(pal.accent_bright))
        p.setPen(QPen(self._theme.qcolor(pal.bg_deep), 1.0))
        p.drawPolygon(notch)


class ChamferTabBar(QWidget):
    """Angled parallelogram tab bar for Control Panel navigation."""

    tabChanged = pyqtSignal(int)

    def __init__(self, tabs: List[str], theme: ThemeManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tabs = [t.upper() for t in tabs]
        self._theme = theme
        self._index = 0
        self._hover_idx = -1
        self.setMouseTracking(True)
        self.setMinimumHeight(34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._tabs):
            self._index = idx
            self.update()

    def _tab_rect(self, i: int) -> QRectF:
        w = self.width() / max(1, len(self._tabs))
        return QRectF(i * w + 2.0, 2.0, w - 4.0, self.height() - 4.0)

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        w = self.width() / max(1, len(self._tabs))
        idx = int(x // max(1.0, w))
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.update()

    def leaveEvent(self, event) -> None:
        self._hover_idx = -1
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            w = self.width() / max(1, len(self._tabs))
            idx = max(0, min(len(self._tabs) - 1, int(event.position().x() // max(1.0, w))))
            if idx != self._index:
                self._index = idx
                self.update()
                self.tabChanged.emit(idx)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette

        for i, label in enumerate(self._tabs):
            r = self._tab_rect(i)
            skew = 8.0
            poly = QPolygonF([
                QPointF(r.left() + skew, r.top()),
                QPointF(r.right(), r.top()),
                QPointF(r.right() - skew, r.bottom()),
                QPointF(r.left(), r.bottom()),
            ])
            active = i == self._index
            hovered = i == self._hover_idx
            alpha = 65 if active else (32 if hovered else 12)
            p.setBrush(self._theme.qcolor(pal.accent, alpha))
            p.setPen(QPen(self._theme.qcolor(pal.accent, 230 if active else 80), 1.3 if active else 1.0))
            p.drawPolygon(poly)

            p.setFont(self._theme.display_font(8, bold=active, spacing=1.3))
            p.setPen(self._theme.qcolor(pal.accent_bright if active else pal.text_secondary))
            p.drawText(r.adjusted(10.0, 1.0, -10.0, -1.0), Qt.AlignmentFlag.AlignCenter, label)


class PerfGraphWidget(QWidget):
    """Lightweight custom-painted live oscilloscope graph for FPS & Latency."""

    def __init__(self, title: str, unit: str, max_val: float, theme: ThemeManager, color_hex: Optional[str] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._title = title.upper()
        self._unit = unit
        self._max_val = max_val
        self._theme = theme
        self._color_hex = color_hex
        self._samples: Deque[float] = deque([0.0] * 90, maxlen=90)
        self.setMinimumHeight(96)

    def push(self, val: float) -> None:
        self._samples.append(val)
        if self.isVisible():
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette
        col_hex = self._color_hex or pal.accent
        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        p.fillRect(rect, self._theme.qcolor(pal.bg_deep, 220))
        p.setPen(QPen(self._theme.qcolor(col_hex, 70), 1.0))
        p.drawRect(rect)

        # Grid lines
        grid_pen = QPen(self._theme.qcolor(col_hex, 28), 1.0, Qt.PenStyle.DashLine)
        p.setPen(grid_pen)
        for frac in (0.25, 0.5, 0.75):
            y = rect.top() + rect.height() * frac
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

        # Polyline trace
        pts = []
        n = len(self._samples)
        for i, v in enumerate(self._samples):
            x = rect.left() + (i / max(1, n - 1)) * rect.width()
            norm = max(0.0, min(1.0, v / max(1e-5, self._max_val)))
            y = rect.bottom() - 4.0 - norm * (rect.height() - 24.0)
            pts.append(QPointF(x, y))

        if len(pts) >= 2:
            p.setPen(QPen(self._theme.qcolor(col_hex, 230), 1.6))
            p.drawPolyline(QPolygonF(pts))

        latest = self._samples[-1] if self._samples else 0.0
        p.setFont(self._theme.mono_font(8, bold=True))
        p.setPen(self._theme.qcolor(pal.text_secondary))
        p.drawText(QRectF(8, 4, rect.width() - 16, 16), Qt.AlignmentFlag.AlignLeft, self._title)
        p.setPen(self._theme.qcolor(col_hex))
        p.drawText(QRectF(8, 4, rect.width() - 16, 16), Qt.AlignmentFlag.AlignRight, f"{latest:.1f} {self._unit}")


class CameraPreviewWidget(QWidget):
    """Live camera preview with holographic skeleton overlay & active region box."""

    def __init__(self, theme: ThemeManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._qimg: Optional[QImage] = None
        self._hands: Dict[HandSide, FilteredHand] = {}
        self._active_region = ActiveRegionConfig()
        self._status_msg = "INITIALIZING SENSOR..."
        self.setMinimumSize(320, 240)

    def update_frame(
        self,
        bgr: Optional[np.ndarray],
        hands: Dict[HandSide, FilteredHand],
        active_region: ActiveRegionConfig,
        status_msg: str = "",
    ) -> None:
        self._hands = hands
        self._active_region = active_region
        if status_msg:
            self._status_msg = status_msg
        if bgr is not None:
            if not bgr.flags["C_CONTIGUOUS"]:
                bgr = np.ascontiguousarray(bgr)
            h, w, ch = bgr.shape
            self._qimg = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format.Format_BGR888).copy()
        else:
            self._qimg = None
        self.update()

    def _video_rect(self, outer: QRectF) -> QRectF:
        aspect = (self._qimg.width() / max(1, self._qimg.height())) if self._qimg is not None else (4.0 / 3.0)
        ow, oh = outer.width(), outer.height()
        if ow / max(1.0, oh) > aspect:
            vh = oh
            vw = vh * aspect
        else:
            vw = ow
            vh = vw / aspect
        vx = outer.left() + (ow - vw) * 0.5
        vy = outer.top() + (oh - vh) * 0.5
        return QRectF(vx, vy, vw, vh)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._theme.palette
        outer = QRectF(1, 1, self.width() - 2, self.height() - 2)
        p.fillRect(outer, self._theme.qcolor(pal.bg_deep))
        rect = self._video_rect(outer)

        if self._qimg is not None:
            p.drawImage(rect, self._qimg)
            # Subtle dark tint for holographic contrast
            p.fillRect(rect, QColor(5, 7, 10, 45))
        else:
            p.setFont(self._theme.mono_font(9))
            p.setPen(self._theme.qcolor(pal.text_secondary))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._status_msg)

        # Active region box
        ar = self._active_region
        ar_rect = QRectF(
            rect.left() + ar.x_min * rect.width(),
            rect.top() + ar.y_min * rect.height(),
            (ar.x_max - ar.x_min) * rect.width(),
            (ar.y_max - ar.y_min) * rect.height(),
        )
        p.setPen(QPen(self._theme.qcolor(pal.accent, 110), 1.0, Qt.PenStyle.DashLine))
        p.drawRect(ar_rect)
        draw_corner_brackets(p, ar_rect, self._theme.qcolor(pal.accent, 210), length=8.0, thickness=1.5)

        # Draw glowing skeleton for visible hands
        for side, hand in self._hands.items():
            if not hand.visible:
                continue
            col = self._theme.qcolor(pal.engaged if hand.pinching else pal.accent, 220)
            p.setPen(QPen(col, 1.4))
            lm = hand.landmarks
            for a, b in HAND_CONNECTIONS:
                pa = QPointF(rect.left() + float(lm[a, 0]) * rect.width(), rect.top() + float(lm[a, 1]) * rect.height())
                pb = QPointF(rect.left() + float(lm[b, 0]) * rect.width(), rect.top() + float(lm[b, 1]) * rect.height())
                p.drawLine(pa, pb)
            # Fingertip diamonds
            p.setBrush(self._theme.qcolor(pal.accent_bright))
            for tip in (4, 8, 12, 16, 20):
                px = rect.left() + float(lm[tip, 0]) * rect.width()
                py = rect.top() + float(lm[tip, 1]) * rect.height()
                d = QPolygonF([QPointF(px, py - 3.5), QPointF(px + 3.5, py), QPointF(px, py + 3.5), QPointF(px - 3.5, py)])
                p.drawPolygon(d)

        draw_corner_brackets(p, outer, self._theme.qcolor(pal.accent, 180), length=12.0, thickness=1.5)
