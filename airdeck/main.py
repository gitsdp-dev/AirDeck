"""AirDeck application entry point (--benchmark, --synthetic, --minimized, --no-overlay)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Allow running directly as `python airdeck/main.py` from repo root
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import psutil

from airdeck.adapters.base import AdapterManager
from airdeck.adapters.blender_socket import BlenderSocketAdapter
from airdeck.adapters.desktop import DesktopAdapter
from airdeck.adapters.keyboard import MediaAdapter, PresentationAdapter
from airdeck.config import AirDeckConfig, load_config
from airdeck.core.gesture_engine import GestureEngine
from airdeck.core.hand_state import TwoHandTracker
from airdeck.core.pipeline import AirDeckPipeline
from airdeck.core.tracker import create_tracker_backend
from airdeck.core.types import Mode
from airdeck.platform_layer import PlatformOS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("airdeck")


def run_benchmark(cfg: AirDeckConfig, frames: int = 120) -> int:
    """Measure tracker + filter + gesture engine throughput, latency, and CPU."""
    logger.info("Running AirDeck benchmark (%d frames, backend=%s)...", frames, cfg.tracker.backend)
    backend = create_tracker_backend(cfg.tracker, synthetic=False)
    two_hand = TwoHandTracker(cfg.filters, cfg.hand_state, mirror=cfg.camera.mirror)
    engine = GestureEngine(cfg.gesture, cfg.hand_state, mode=Mode.DESKTOP)

    rng = np.random.default_rng(42)
    dummy_rgb = rng.integers(0, 255, (cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8)

    # Warm-up
    for _ in range(5):
        backend.detect(dummy_rgb, time.perf_counter())

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    latencies = []
    t_start = time.perf_counter()

    for _ in range(frames):
        t0 = time.perf_counter()
        dets = backend.detect(dummy_rgb, t0)
        hands = two_hand.update(dets, t0)
        engine.tick(hands, t0)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    total_s = time.perf_counter() - t_start
    cpu_pct = proc.cpu_percent(interval=None) / max(1, psutil.cpu_count() or 1)
    ram_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    backend.close()

    avg_ms = sum(latencies) / len(latencies)
    p95_ms = sorted(latencies)[int(0.95 * len(latencies))]
    fps = frames / max(1e-6, total_s)

    print("=== AIRDECK BENCHMARK REPORT ===")
    print(f"Frames:       {frames}")
    print(f"Throughput:   {fps:.1f} FPS")
    print(f"Mean Latency: {avg_ms:.2f} ms (p95: {p95_ms:.2f} ms)")
    print(f"CPU Usage:    {cpu_pct:.1f}%")
    print(f"RAM Usage:    {ram_mb:.1f} MB")
    return 0


def build_adapters(cfg: AirDeckConfig, platform_os: PlatformOS) -> AdapterManager:
    adapters = {
        Mode.DESKTOP: DesktopAdapter(platform_os, bindings=cfg.gesture.bindings.get("desktop")),
        Mode.MODELLING_3D: BlenderSocketAdapter(cfg.adapters, platform_os=platform_os),
        Mode.PRESENTATION: PresentationAdapter(platform_os),
        Mode.MEDIA: MediaAdapter(platform_os),
    }
    return AdapterManager(adapters, active_mode=Mode(cfg.adapters.active_mode))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AirDeck — Holographic Gesture Control System")
    parser.add_argument("--benchmark", action="store_true", help="Run CPU/FPS/latency benchmark and exit")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic two-hand tracker (no webcam)")
    parser.add_argument("--minimized", action="store_true", help="Start minimized to system tray")
    parser.add_argument("--no-overlay", action="store_true", help="Disable floating HUD overlay")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.no_overlay:
        cfg.ui.overlay_enabled = False

    if args.benchmark:
        return run_benchmark(cfg)

    platform_os = PlatformOS()
    if not platform_os.acquire_single_instance_lock():
        logger.error("Another AirDeck instance is already running.")
        return 1

    from PyQt6.QtWidgets import QApplication
    from airdeck.ui.hud_overlay import HUDOverlay
    from airdeck.ui.main_window import AirDeckMainWindow
    from airdeck.ui.theme import ThemeManager, create_airdeck_icon
    from airdeck.ui.tray import AirDeckTray

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    platform_os.refresh_screen_size()

    theme = ThemeManager(cfg.ui.accent_preset)
    theme.load_fonts(app)
    app.setWindowIcon(create_airdeck_icon(theme))
    app.setStyleSheet(theme.build_qss())

    adapter_mgr = build_adapters(cfg, platform_os)
    pipeline = AirDeckPipeline(cfg, adapter_mgr, synthetic=args.synthetic)

    hud = HUDOverlay(cfg, theme, platform_os, pipeline)

    def on_config_changed(new_cfg: AirDeckConfig) -> None:
        pipeline.apply_config(new_cfg)
        app.setStyleSheet(theme.build_qss())
        app.setWindowIcon(create_airdeck_icon(theme))
        tray.refresh_icon()
        hud.apply_config(new_cfg)

    def shutdown() -> None:
        logger.info("Shutting down AirDeck...")
        tray.close()
        hud.stop()
        pipeline.stop()
        adapter_mgr.close()
        platform_os.release_single_instance_lock()
        app.quit()

    window = AirDeckMainWindow(
        cfg=cfg,
        theme=theme,
        platform_os=platform_os,
        pipeline=pipeline,
        on_config_changed=on_config_changed,
        on_quit=shutdown,
    )

    def toggle_overlay() -> None:
        cfg.ui.overlay_enabled = not cfg.ui.overlay_enabled
        hud.apply_config(cfg)

    def open_panel() -> None:
        window.show()
        window.raise_()
        window.activateWindow()

    tray = AirDeckTray(
        cfg=cfg,
        theme=theme,
        pipeline=pipeline,
        on_open_panel=open_panel,
        on_toggle_overlay=toggle_overlay,
        on_quit=shutdown,
    )

    pipeline.start()
    hud.start()
    if not (args.minimized or cfg.ui.start_minimized):
        window.show()

    exit_code = app.exec()
    shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
