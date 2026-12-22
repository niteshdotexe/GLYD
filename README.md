# GLYD — Touchless Web OS

> AI-powered browser gesture control, eye-blink scrolling, air cursor DOM interaction, air drawing, and gesture arcade — running 100% locally on-device with MediaPipe Tasks Vision.

[![GitHub Pages](https://img.shields.io/badge/Deploy-GitHub%20Pages-black?style=flat-square)](https://pages.github.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-white?style=flat-square)](LICENSE)

## Features

- **Real-Time Vision Engine (`MediaPipe Tasks Vision`)**: On-device `HandLandmarker` (21 landmarks) and `FaceLandmarker` (Eye Aspect Ratio / EAR blink detection) with live PiP HUD, FPS, and inference latency metrics.
- **Simulation Mode Fallback**: Full mouse & keyboard simulation (`Mouse` = aim, `Click` = pinch, `Space` = blink, `F` = Fist, `O` = Open Palm, `V` = Peace, `T` = Thumbs Up) when no webcam is available.
- **1€ (One Euro) Adaptive Air Cursor**: Smooths fingertip coordinates across the DOM with hover detection, pinch-to-click, and pinch-drag scrolling.
- **Lab Experiments**:
  - **Blink Scroll**: Short-feed simulator triggered by calibrated eye blinks.
  - **Magic Pad**: Air-drawing studio with trailing-stroke trim and Thumbs-Up PNG export (`glyd-magic-pad.png`).
  - **Mossy**: Anti-doomscroll overlay cleared with a 2-second Open Palm hold.
  - **Draw Gesture**: Quick-launch gesture pad.
- **Unified Gesture Arcade**: 5 mini-games (**Dino**, **Balloon Darts**, **Chop**, **Glide**, and **Duel vs. GLYD AI**) wired to a single gesture event bus.
- **Training, Calibration & Macros**: Interactive gesture checklist, 3-step EAR/pinch calibration wizard, and persistent `localStorage` macro builder (`glyd_touchless_os_state_v2`).
- **Session Timer & Pro Toggle**: `88:00` session countdown with an offline-ready Unlock Unlimited toggle.

## Project Structure

```text
glyd-touchless-os/
├── index.html                  # Self-contained GLYD Web OS entry point
├── src/
│   └── app-meta.json           # App manifest metadata & shortcut mappings
├── .github/
│   └── workflows/
│       └── pages.yml         # Automated GitHub Pages deployment
├── .gitignore
├── LICENSE
└── README.md
```

## Quick Start (GitHub Pages)

1. Upload the contents of this repository (or extract `glyd-github-repo.zip`) to a new GitHub repository.
2. Go to **Settings → Pages → Build and deployment**.
3. Set **Source** to **GitHub Actions** (or **Deploy from a branch** → `main` / `/ (root)`).
4. Open the published URL — grant camera permission or toggle **SIM** mode to test immediately.

## Privacy

Raw camera frames never leave your device or get persisted to disk; all landmark inference and `localStorage` preferences remain local.

## License

Released under the [MIT License](LICENSE).
