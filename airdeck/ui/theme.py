"""Centralized holographic HUD theme, bundled font loader, and angular geometry helpers.

STRICT DESIGN RULES ENFORCED:
- Zero rounded corners anywhere (no border-radius, no drawRoundedRect).
- Zero Segoe UI or system default fonts; uses bundled Orbitron & JetBrains Mono.
- No slate/gray-blue palettes; near-black #05070A / #080B10 with translucent accent glow.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PyQt6.QtWidgets import QApplication

logger = logging.getLogger(__name__)

ASSETS_DIR = Path(__file__).resolve().parent.parent.parent / "assets" / "fonts"


@dataclass(frozen=True)
class ThemePalette:
    name: str
    bg_deep: str
    bg_panel: str
    bg_elevated: str
    accent: str
    accent_bright: str
    accent_dim: str
    engaged: str
    success: str
    danger: str
    text_primary: str
    text_secondary: str
    text_muted: str
    axis_x: str
    axis_y: str
    axis_z: str


PRESETS: Dict[str, ThemePalette] = {
    "cyan": ThemePalette(
        name="cyan",
        bg_deep="#05070A",
        bg_panel="#080B10",
        bg_elevated="#0B1118",
        accent="#00E5FF",
        accent_bright="#B8F6FF",
        accent_dim="#005B6E",
        engaged="#FFB300",
        success="#00FFA3",
        danger="#FF2E4D",
        text_primary="#E6FAFF",
        text_secondary="#88C6D6",
        text_muted="#3E6875",
        axis_x="#FF3355",
        axis_y="#00FFA3",
        axis_z="#00B8FF",
    ),
    "amber": ThemePalette(
        name="amber",
        bg_deep="#070604",
        bg_panel="#0C0906",
        bg_elevated="#140F0A",
        accent="#FFB300",
        accent_bright="#FFE6A3",
        accent_dim="#6E4900",
        engaged="#00E5FF",
        success="#00FFA3",
        danger="#FF2E4D",
        text_primary="#FFF6E0",
        text_secondary="#D6B26B",
        text_muted="#6E5830",
        axis_x="#FF3355",
        axis_y="#00FFA3",
        axis_z="#00B8FF",
    ),
    "magenta": ThemePalette(
        name="magenta",
        bg_deep="#07050A",
        bg_panel="#0C0810",
        bg_elevated="#140C1B",
        accent="#FF2EC4",
        accent_bright="#FFB8EC",
        accent_dim="#6E1255",
        engaged="#FFB300",
        success="#00FFA3",
        danger="#FF2E4D",
        text_primary="#FFE8F9",
        text_secondary="#C980B6",
        text_muted="#6B3C60",
        axis_x="#FF3355",
        axis_y="#00FFA3",
        axis_z="#00B8FF",
    ),
    "green": ThemePalette(
        name="green",
        bg_deep="#040806",
        bg_panel="#070E0A",
        bg_elevated="#0A1710",
        accent="#00FFA3",
        accent_bright="#B8FFE4",
        accent_dim="#006E46",
        engaged="#FFB300",
        success="#00FFA3",
        danger="#FF2E4D",
        text_primary="#E6FFF5",
        text_secondary="#74C9A8",
        text_muted="#326B55",
        axis_x="#FF3355",
        axis_y="#00FFA3",
        axis_z="#00B8FF",
    ),
}


class ThemeManager:
    """Manages bundled fonts and active ThemePalette."""

    def __init__(self, preset: str = "cyan") -> None:
        self.palette: ThemePalette = PRESETS.get(preset, PRESETS["cyan"])
        self.display_family: str = "Orbitron"
        self.mono_family: str = "JetBrains Mono"
        self._fonts_loaded = False

    def load_fonts(self, app: QApplication) -> None:
        if self._fonts_loaded:
            return
        orbitron_path = ASSETS_DIR / "Orbitron.ttf"
        jb_path = ASSETS_DIR / "JetBrainsMono.ttf"

        if orbitron_path.exists():
            fid = QFontDatabase.addApplicationFont(str(orbitron_path))
            fams = QFontDatabase.applicationFontFamilies(fid)
            if fams:
                self.display_family = fams[0]
        if jb_path.exists():
            fid = QFontDatabase.addApplicationFont(str(jb_path))
            fams = QFontDatabase.applicationFontFamilies(fid)
            if fams:
                self.mono_family = fams[0]

        app_font = self.mono_font(9)
        app.setFont(app_font)
        self._fonts_loaded = True
        logger.info(
            "Loaded bundled fonts: display='%s', mono='%s', app_font='%s'",
            self.display_family,
            self.mono_family,
            app.font().family(),
        )

    def set_preset(self, preset: str) -> None:
        self.palette = PRESETS.get(preset, PRESETS["cyan"])

    def display_font(self, point_size: int = 11, bold: bool = True, spacing: float = 2.0) -> QFont:
        f = QFont(self.display_family, point_size)
        f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Medium)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
        f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        return f

    def mono_font(self, point_size: int = 9, bold: bool = False, spacing: float = 0.8) -> QFont:
        f = QFont(self.mono_family, point_size)
        f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Normal)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
        f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        return f

    def qcolor(self, hex_str: str, alpha: int = 255) -> QColor:
        c = QColor(hex_str)
        c.setAlpha(alpha)
        return c

    def build_qss(self) -> str:
        p = self.palette
        return f"""
        * {{
            font-family: "{self.mono_family}";
            color: {p.text_primary};
            border-radius: 0px;
        }}
        QWidget {{
            background-color: transparent;
        }}
        QToolTip {{
            background-color: {p.bg_panel};
            color: {p.accent_bright};
            border: 1px solid {p.accent};
            padding: 4px 8px;
            font-family: "{self.mono_family}";
            font-size: 9pt;
        }}
        QMenu {{
            background-color: {p.bg_panel};
            color: {p.text_primary};
            border: 1px solid {p.accent};
            padding: 4px;
            font-family: "{self.mono_family}";
        }}
        QMenu::item {{
            padding: 6px 20px 6px 12px;
            background-color: transparent;
        }}
        QMenu::item:selected {{
            background-color: rgba(0, 229, 255, 0.16);
            color: {p.accent_bright};
            border-left: 2px solid {p.accent};
        }}
        QMenu::separator {{
            height: 1px;
            background: {p.accent_dim};
            margin: 4px 6px;
        }}
        QScrollArea {{
            border: none;
            background: transparent;
        }}
        QScrollBar:vertical {{
            background: {p.bg_deep};
            width: 8px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical {{
            background: {p.accent_dim};
            min-height: 24px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {p.accent};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
        }}
        QLineEdit {{
            background-color: {p.bg_elevated};
            border: 1px solid {p.accent_dim};
            padding: 6px 10px;
            color: {p.text_primary};
            font-family: "{self.mono_family}";
        }}
        QLineEdit:focus {{
            border: 1px solid {p.accent};
        }}
        """


def chamfer_polygon(rect: QRectF, cut: float = 10.0) -> QPolygonF:
    """Return an 8-point polygon with 45-degree chamfered corners (never rounded)."""
    x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
    c = min(cut, rect.width() * 0.35, rect.height() * 0.35)
    return QPolygonF(
        [
            QPointF(x0 + c, y0),
            QPointF(x1 - c, y0),
            QPointF(x1, y0 + c),
            QPointF(x1, y1 - c),
            QPointF(x1 - c, y1),
            QPointF(x0 + c, y1),
            QPointF(x0, y1 - c),
            QPointF(x0, y0 + c),
        ]
    )


def draw_corner_brackets(
    painter: QPainter,
    rect: QRectF,
    color: QColor,
    length: float = 10.0,
    thickness: float = 1.5,
) -> None:
    """Draw sharp L-shaped corner brackets around a rectangle."""
    pen = QPen(color, thickness)
    painter.setPen(pen)
    x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
    l = min(length, rect.width() * 0.25, rect.height() * 0.25)
    # Top-left
    painter.drawLine(QPointF(x0, y0 + l), QPointF(x0, y0))
    painter.drawLine(QPointF(x0, y0), QPointF(x0 + l, y0))
    # Top-right
    painter.drawLine(QPointF(x1 - l, y0), QPointF(x1, y0))
    painter.drawLine(QPointF(x1, y0), QPointF(x1, y0 + l))
    # Bottom-right
    painter.drawLine(QPointF(x1, y1 - l), QPointF(x1, y1))
    painter.drawLine(QPointF(x1, y1), QPointF(x1 - l, y1))
    # Bottom-left
    painter.drawLine(QPointF(x0 + l, y1), QPointF(x0, y1))
    painter.drawLine(QPointF(x0, y1), QPointF(x0, y1 - l))


def render_airdeck_pixmap(theme: ThemeManager, size: int = 256) -> QPixmap:
    """Render the angular holographic AirDeck emblem at the requested square size."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    pal = theme.palette
    s = float(size)
    cx = cy = s * 0.5

    outer_rect = QRectF(s * 0.06, s * 0.06, s * 0.88, s * 0.88)
    outer_poly = chamfer_polygon(outer_rect, s * 0.22)

    # 1. Obsidian chamfered chassis with diagonal depth gradient
    bg_grad = QLinearGradient(QPointF(0.0, 0.0), QPointF(s, s))
    bg_grad.setColorAt(0.0, theme.qcolor(pal.bg_elevated, 250))
    bg_grad.setColorAt(0.55, theme.qcolor(pal.bg_panel, 250))
    bg_grad.setColorAt(1.0, theme.qcolor(pal.bg_deep, 252))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bg_grad)
    p.drawPolygon(outer_poly)

    # 2. Clipped radial holographic glow & subtle HUD grid
    clip_path = QPainterPath()
    clip_path.addPolygon(outer_poly)
    p.save()
    p.setClipPath(clip_path)

    glow = QRadialGradient(QPointF(cx, cy), s * 0.44)
    glow.setColorAt(0.0, theme.qcolor(pal.accent, 110))
    glow.setColorAt(0.52, theme.qcolor(pal.accent, 34))
    glow.setColorAt(1.0, theme.qcolor(pal.accent, 0))
    p.setBrush(glow)
    p.drawPolygon(outer_poly)

    if size >= 48:
        p.setPen(QPen(theme.qcolor(pal.accent, 22), max(1.0, s * 0.005)))
        step = s * 0.125
        pos = step
        while pos < s:
            p.drawLine(QPointF(pos, 0.0), QPointF(pos, s))
            p.drawLine(QPointF(0.0, pos), QPointF(s, pos))
            pos += step
    p.restore()

    # 3. Outer glowing border + chamfer corner highlights
    border_pen = QPen(theme.qcolor(pal.accent, 245), max(1.5, s * 0.028))
    border_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(border_pen)
    p.drawPolygon(outer_poly)

    if size >= 32:
        inner_rect = QRectF(s * 0.135, s * 0.135, s * 0.73, s * 0.73)
        inner_poly = chamfer_polygon(inner_rect, s * 0.165)
        p.setPen(QPen(theme.qcolor(pal.accent, 115), max(1.0, s * 0.011)))
        p.drawPolygon(inner_poly)

        # Bright accent facets on the four diagonal chamfer edges (FlatCap avoids vertex overhang)
        chamfer_pen = QPen(theme.qcolor(pal.accent_bright, 245), max(1.4, s * 0.024))
        chamfer_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        p.setPen(chamfer_pen)
        pts = [outer_poly.at(i) for i in range(outer_poly.count())]
        for idx_a, idx_b in ((1, 2), (3, 4), (5, 6), (7, 0)):
            p.drawLine(pts[idx_a], pts[idx_b])

    # 4. Segmented angular targeting ring & cardinal ticks
    if size >= 24:
        r_ring = s * 0.275
        ring_pen = QPen(theme.qcolor(pal.accent, 200), max(1.2, s * 0.017))
        ring_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        ring_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        p.setPen(ring_pen)
        for seg in range(4):
            base_deg = 45.0 + seg * 90.0
            arc_pts = []
            for step_deg in (-26.0, -13.0, 0.0, 13.0, 26.0):
                rad = math.radians(base_deg + step_deg)
                arc_pts.append(QPointF(cx + r_ring * math.cos(rad), cy + r_ring * math.sin(rad)))
            p.drawPolyline(QPolygonF(arc_pts))

        tick_pen = QPen(theme.qcolor(pal.accent_bright, 215), max(1.2, s * 0.018))
        tick_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        p.setPen(tick_pen)
        tick_in = r_ring + s * 0.015
        tick_out = r_ring + s * 0.072
        for deg in (0.0, 90.0, 180.0, 270.0):
            rad = math.radians(deg)
            p.drawLine(
                QPointF(cx + tick_in * math.cos(rad), cy + tick_in * math.sin(rad)),
                QPointF(cx + tick_out * math.cos(rad), cy + tick_out * math.sin(rad)),
            )

    # 5. Central AirDeck spatial delta ("A") + deck bar + amber telemetry core
    delta_poly = QPolygonF([
        QPointF(cx, cy - s * 0.195),
        QPointF(cx + s * 0.17, cy + s * 0.085),
        QPointF(cx + s * 0.068, cy + s * 0.085),
        QPointF(cx, cy - s * 0.025),
        QPointF(cx - s * 0.068, cy + s * 0.085),
        QPointF(cx - s * 0.17, cy + s * 0.085),
    ])
    delta_grad = QLinearGradient(QPointF(cx, cy - s * 0.195), QPointF(cx, cy + s * 0.09))
    delta_grad.setColorAt(0.0, theme.qcolor(pal.accent_bright, 255))
    delta_grad.setColorAt(1.0, theme.qcolor(pal.accent, 235))
    p.setBrush(delta_grad)
    delta_pen = QPen(theme.qcolor(pal.accent_bright, 255), max(1.0, s * 0.012))
    delta_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    p.setPen(delta_pen)
    p.drawPolygon(delta_poly)

    # Floating holographic deck bar below the delta
    deck_poly = QPolygonF([
        QPointF(cx - s * 0.165, cy + s * 0.125),
        QPointF(cx + s * 0.165, cy + s * 0.125),
        QPointF(cx + s * 0.132, cy + s * 0.175),
        QPointF(cx - s * 0.132, cy + s * 0.175),
    ])
    p.setBrush(theme.qcolor(pal.accent, 215))
    deck_pen = QPen(theme.qcolor(pal.accent_bright, 235), max(1.0, s * 0.01))
    deck_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    p.setPen(deck_pen)
    p.drawPolygon(deck_poly)

    # Amber engaged core diamond nestled inside the delta apex
    core_y = cy + s * 0.048
    core_r = s * 0.045
    core_glow = QRadialGradient(QPointF(cx, core_y), core_r * 2.2)
    core_glow.setColorAt(0.0, theme.qcolor(pal.engaged, 120))
    core_glow.setColorAt(1.0, theme.qcolor(pal.engaged, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(core_glow)
    p.drawEllipse(QPointF(cx, core_y), core_r * 2.2, core_r * 2.2)

    core_poly = QPolygonF([
        QPointF(cx, core_y - core_r),
        QPointF(cx + core_r, core_y),
        QPointF(cx, core_y + core_r),
        QPointF(cx - core_r, core_y),
    ])
    p.setBrush(theme.qcolor(pal.engaged, 255))
    p.setPen(QPen(theme.qcolor("#FFF2CC", 245), max(0.8, s * 0.008)))
    p.drawPolygon(core_poly)

    p.end()
    return pm


def create_airdeck_icon(theme: ThemeManager) -> QIcon:
    """Create a multi-resolution QIcon for window, taskbar, and system tray."""
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(render_airdeck_pixmap(theme, sz))
    return icon
