<div align="center">
  <img src="assets/airdeck_icon.png" alt="AirDeck Logo" width="128" height="128" />
  <h1>AirDeck</h1>
  <p><strong>CPU-Only Holographic Webcam Gesture Control &amp; 3D Spatial Interface for Windows &amp; Blender</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-00E5FF?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/Platform-Windows-00B8FF?style=flat-square&logo=windows&logoColor=white" alt="Platform Windows" />
    <img src="https://img.shields.io/badge/Tracking-MediaPipe%20Hands%20Lite-00FFA3?style=flat-square" alt="MediaPipe Hands Lite" />
    <img src="https://img.shields.io/badge/UI-PyQt6%2060%20FPS%20HUD-FFB300?style=flat-square" alt="PyQt6 HUD" />
    <img src="https://img.shields.io/badge/Blender-3.0%2B%20UDP%20Link-FF2EC4?style=flat-square&logo=blender&logoColor=white" alt="Blender 3.0+" />
  </p>
</div>

---

**AirDeck** turns a standard webcam into a low-latency, Tony Stark / JARVIS-inspired spatial gesture deck. Designed from the ground up to run **100% on CPU** with zero cloud dependencies, it pairs MediaPipe Hands (Lite) with vectorized One Euro + Kalman filtering, native Win32 `SendInput` OS control, a direct UDP bridge for Blender 3D manipulation, and a 60 FPS click-through holographic HUD overlay.

---

## Highlights

- **Zero-GPU Real-Time Tracking** — Runs MediaPipe Hands (`model_complexity=0`, up to 2 hands) with latest-frame-only capture (`CAP_DSHOW` + `MJPG` 640×480 @ 30 FPS), low-light frame rejection, and adaptive frame skipping.
- **Silky-Smooth Filtering & Prediction** — Vectorized One Euro Filter across all `21×3` landmarks per hand, 1D Depth Kalman Filter for Z-axis stability, and velocity extrapolation for 60 FPS HUD reticle interpolation.
- **Cross-Hand Identity Tracking** — Mirror-corrected handedness, nearest-wrist assignment across hand crossings, 200 ms occlusion dropout hold, hand-size normalization, and pinch hysteresis/debounce.
- **4 Dedicated Operation Modes**:
  - **Desktop** — Precision cursor control, crisp click/drag separation, right-click, smooth scrolling, window/overview swipes, and undo.
  - **3D Modelling** — Direct low-latency UDP streaming to the included Blender add-on (`dx/dy/dz`, orbit, scale, roll, axis locks) with automatic fallback to Universal 3D Viewport Mouse (`MMB` / `Shift+MMB` / wheel).
  - **Presentation** — Laser pointer cursor, pinch annotation, slide navigation swipes, and presentation launch/blackout shortcuts.
  - **Media** — Play/pause, next/previous track swipes, smooth volume control, and mute toggle.
- **Holographic Control Panel & HUD** — Frameless chamfered PyQt6 interface with live optical preview, telemetry graphs (FPS, latency, CPU, RAM), 4-step calibration wizard, 4 HUD accent themes (`cyan`, `amber`, `magenta`, `green`), summonable radial mode menu, and system tray integration (`Ctrl+Alt+A` failsafe pause/resume).

---

## Architecture

```text
Webcam (CAP_DSHOW / MJPG, buffer=1)
   │
   ▼
Inference Thread ──► MediaPipe Hands Lite (CPU, adaptive skip)
   │
   ▼
TwoHandTracker ────► Cross-hand matching + Vectorized One Euro + Depth Kalman
   │
   ▼
GestureEngine ─────► Pure-logic state machine (IDLE, POINTING, PINCHING, SCROLLING,
   │                  TWO_HAND_TRANSFORM, PRECISION, LOCKED, PAUSED)
   ├──► Output Adapters ──► Desktop (Win32 SendInput)
   │                    ──► 3D Modelling (Blender UDP :9450 / Universal 3D Mouse)
   │                    ──► Presentation & Media (Win32 SendInput)
   │
   └──► 60 FPS PyQt6 HUD Overlay (Click-through) + Control Panel + System Tray
```

---

## Installation

### Prerequisites
- **Python 3.10+** (tested on Python 3.12)
- **Windows 10 / 11** (for Win32 `SendInput` OS automation; `--synthetic` and core tests also run cross-platform)
- A standard USB or built-in webcam (optional if testing with `--synthetic`)

### Setup
```powershell
git clone https://github.com/<your-username>/AirDeck.git
cd AirDeck
python -m pip install -r requirements.txt
```

---

## Quick Start

```powershell
# Launch AirDeck (Webcam + Control Panel + HUD Overlay + System Tray)
python airdeck/main.py

# Launch in synthetic two-hand simulation mode (no webcam required)
python airdeck/main.py --synthetic

# Start minimized in the system tray
python airdeck/main.py --minimized

# Disable the fullscreen click-through HUD overlay
python airdeck/main.py --no-overlay

# Run the built-in CPU / FPS / latency benchmark
python airdeck/main.py --benchmark
```

> **Failsafe Shortcut:** Press **`Ctrl + Alt + A`** anywhere (or hold **Both Fists** for `1.2 s`, or click **Failsafe Stop** in the Dashboard) to immediately pause tracking and release all held inputs.

---

## Calibration

1. Open the **Calibration** tab in the AirDeck Control Panel and click **Start Wizard**.
2. Follow the 4-step optical calibration:
   - **Open Palm** — Measures baseline hand scale.
   - **Fist** — Confirms closed-hand detection.
   - **Pinch** — Personalizes thumb-index close/release thresholds.
   - **Active Region** — Move your index finger across the corners of your comfortable reach box.
3. Your profile is saved to `%APPDATA%\AirDeck\profiles\<name>.json` (and settings to `%APPDATA%\AirDeck\config.json`).

---

## Gesture Reference

### Single-Hand & Modifier Gestures

| Gesture | Desktop | 3D Modelling (Blender / 3D Mouse) | Presentation | Media |
|---|---|---|---|---|
| **Index Point** | Move cursor | Pointer / Hover | Laser pointer | — |
| **Firm Pinch (Thumb + Index)** | Click / Hold to drag | Clutch Translate (`dx, dy, dz`) | Annotate draw | Play / Pause (tap) |
| **Thumb + Middle Pinch** | Right-click | Context right-click | — | — |
| **Two Fingers (V-Sign) + Move** | Smooth vertical scroll | Viewport zoom | — | Volume up / down |
| **Open Palm Swipe (L / R / U)** | Prev window / Next window / Task View | — | Prev / Next slide | Prev / Next track |
| **Thumbs Up** | Confirm (`Enter`) | — | Start presentation (`F5`) | Mute toggle |
| **Right Fist (Hold)** | Neutral cursor rest clutch | Smooth viewport orbit | — | — |
| **Left Fist (Hold)** | Precision mode (`0.15×` gain) | Precision mode (`0.15×` gain) | Precision mode | — |
| **Left Pinky Up** | Cycle axis lock (`FREE → X → Y → Z`) | Cycle axis lock (`FREE → X → Y → Z`) | — | — |
| **Index Dwell** *(optional)* | Left click | Select | — | Play / Pause |

### Two-Hand Gestures

| Gesture | Action |
|---|---|
| **Both Pinch (≤ 150 ms sync)** | 3D Pan / Scale / Roll / Anchor-Orbit (hold one hand still as anchor to orbit) |
| **Both Palms Hold (`0.75 s`)** | Summon / close the Holographic Radial Mode Menu |
| **Both Palms Pull Apart** | Explode view (3D) / Laser toggle `Ctrl+L` (Presentation) |
| **Both Palms Push Forward** | Undo `Ctrl+Z` (Desktop) / Reset 3D viewport (3D) / Black screen `B` (Presentation) |
| **Both Fists Hold (`1.2 s`)** | **Global Pause / Resume** |

---

## Blender 3D Integration

AirDeck includes a lightweight Blender add-on for direct, zero-lag 3D object & viewport manipulation over local UDP:

1. Open **Blender 3.0+**.
2. Navigate to **Edit → Preferences → Add-ons → Install...** and select:
   ```text
   airdeck/blender_addon/airdeck_receiver.py
   ```
3. Enable **3D View: AirDeck Gesture Receiver**.
4. In the 3D Viewport, press **`N`** to open the Sidebar, select the **AirDeck** tab, and click **Start Receiver** (default `127.0.0.1:9450`).
5. Switch AirDeck to **3D Modelling** mode via the **Modes** tab, System Tray menu, or Radial Mode Menu.

> **Auto Transport:** When Blender isn't connected, AirDeck's `auto` transport seamlessly falls back to Universal 3D Mouse navigation (`MMB` orbit, `Shift+MMB` pan, scroll zoom) in Blender, FreeCAD, Fusion, or any standard 3D viewport.

---

## Tuning & Troubleshooting

- **Cursor jitter at rest:** Lower `min_cutoff` (e.g. `0.8`) or slightly raise `dead_zone` in the **Settings** tab.
- **Lag during fast hand sweeps:** Increase `beta` (e.g. `0.07`–`0.10`) in **Settings**.
- **Accidental pinch clicks:** Lower `pinch_close_threshold` in **Settings** or increase `pinch_debounce_frames` in `config.json`.
- **High CPU usage:** Disable **Live Preview** in the Dashboard, set `skeleton_mode` to `"fingertips"`, or set `overlay_mode` to `"minimal"` in `config.json`.
- **Camera unavailable / black feed:** Ensure no other app (OBS, Zoom, Teams) holds exclusive access to the webcam; AirDeck automatically retries every `1 s`.
- **Low-light warning:** Improve front lighting; AirDeck rejects low-confidence frames to prevent sudden cursor jumps.

---

## Packaging (Windows Single Executable)

Build a standalone windowed `.exe` with the bundled AirDeck icon and fonts using PyInstaller:

```powershell
pip install pyinstaller
pyinstaller --noconfirm --onefile --windowed --name AirDeck `
  --icon assets/airdeck_icon.ico `
  --add-data "assets;assets" `
  --add-data "airdeck/default_config.json;airdeck" `
  airdeck/main.py
```

---

## Running Tests

```powershell
python -m pytest -v
```

---

## Project Structure

```text
AirDeck/
├── airdeck/
│   ├── main.py                        # Entry point & CLI (--benchmark, --synthetic, --minimized, --no-overlay)
│   ├── config.py                      # Dataclass configuration & JSON persistence
│   ├── default_config.json            # Default camera, filter, gesture, adapter & UI settings
│   ├── platform_layer.py              # Win32 SendInput, click-through HWND, mutex & startup registry
│   ├── adapters/
│   │   ├── base.py                    # OutputAdapter ABC & AdapterManager
│   │   ├── blender_socket.py          # Blender UDP/TCP link + Universal 3D Mouse fallback
│   │   ├── desktop.py                 # Desktop cursor, click/drag, scroll & hotkey adapter
│   │   └── keyboard.py                # Presentation & Media adapters
│   ├── blender_addon/
│   │   └── airdeck_receiver.py        # Blender 3.0+ N-panel UDP receiver add-on
│   ├── core/
│   │   ├── camera.py                  # Latest-frame-only capture thread with auto-reconnect
│   │   ├── tracker.py                 # MediaPipe Hands Lite & synthetic tracker backends
│   │   ├── filters.py                 # Vectorized One Euro Filter & 1D Depth Kalman Filter
│   │   ├── hand_state.py              # Two-hand identity, normalization & pinch hysteresis
│   │   ├── gesture_engine.py          # Pure-logic gesture state machine
│   │   ├── calibration.py             # 4-step calibration wizard & profile persistence
│   │   ├── pipeline.py                # Threaded Camera → Inference → Engine → Adapter loop
│   │   └── types.py                   # Shared enums & dataclasses
│   └── ui/
│       ├── theme.py                   # HUD theme presets, bundled font loader & vector icon renderer
│       ├── main_window.py             # Frameless chamfered Control Panel
│       ├── hud_overlay.py             # 60 FPS transparent click-through HUD overlay
│       ├── tray.py                    # System tray menu & global hotkey listener
│       └── widgets/hud_widgets.py     # Custom angular HUD widgets & live telemetry graphs
├── assets/
│   ├── airdeck_icon.png               # 256×256 AirDeck holographic emblem
│   ├── airdeck_icon.ico               # Multi-resolution Windows icon (16–256 px)
│   └── fonts/                         # Bundled Orbitron & JetBrains Mono fonts
├── tests/                             # Pytest unit test suite (filters, hand state, engine, adapters)
└── requirements.txt
```
