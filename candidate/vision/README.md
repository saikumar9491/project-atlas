# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Modular, CPU-only computer vision pipeline that grounds an arbitrary plain-English description asynchronously via a pluggable VLM/LLM adapter and maintains a morphologically cleaned binary segmentation mask + spatial geometry at **~128 FPS** on CPU (`640×480`).

---

## Architecture

- [`grounder.py`](./grounder.py) — `VisionGrounder`: non-blocking background-thread VLM/LLM adapter supporting **OpenAI-compatible** (`/v1/chat/completions`) and **Google Gemini REST** (`generativelanguage.googleapis.com/...:generateContent`) endpoints via environment variables, plus an **offline heuristic / mock JSON** mode when no API key is configured.
- [`segmenter_tracker.py`](./segmenter_tracker.py) — `SegmenterTracker`: exposes `process_frame(frame, timestamp, description) -> result`. Fits a foreground-vs-ring LAB + Hue-Saturation likelihood model on the exact VLM-annotated frame, runs fast local ROI segmentation, morphological opening/closing + connected-component selection, exact mask-moment geometry (`centroid_px`, `centroid_norm`, `bbox`, `orientation_deg`, `area_px`, `area_pct`, `obb_points`), velocity prediction, and `TRACKING` / `REACQUIRING` / `LOST` state management.
- [`runner.py`](./runner.py) — Unified CLI supporting `--video <file>` and `--live <camera_idx | frame_dir | stream_url>`, emitting `out/tracks.jsonl` and `out/annotated.mp4`.
- [`test_and_benchmark.py`](./test_and_benchmark.py) — Synthetic rotated-shape geometry unit test, 600 ms slow-VLM non-blocking test, dual-mode absence/re-acquisition test, and 200-frame CPU FPS benchmark.

---

## 2-Minute Setup & Run

### 1. Install Dependencies (Python >= 3.10)
```bash
pip install -r candidate/vision/requirements.txt
```

### 2. Run Offline Verification & CPU Benchmark (No API Key Needed)
```bash
python candidate/vision/test_and_benchmark.py
```
Generates `candidate/vision/out/sample_clip.mp4`, `candidate/vision/out/tracks.jsonl`, and `candidate/vision/out/annotated.mp4`.

### 3. Live Evaluation With Evaluator API Key (Zero Code Edits)
Copy `.env.example` to `.env` (or export environment variables directly):
```bash
# OpenAI-compatible example
export VISION_API_URL="https://api.openai.com/v1/chat/completions"
export VISION_API_KEY="sk-..."
export VISION_MODEL="gpt-4o-mini"

# Or Google Gemini REST example
# export VISION_API_URL="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
# export VISION_API_KEY="AIza..."
# export VISION_MODEL="gemini-2.5-flash"
```

Run on a **complete video file**:
```bash
python candidate/vision/runner.py --prompt "the silver wrench" --video path/to/video.mp4
```

Run on a **live stream** (webcam index `0`, sequential frame directory, or HTTP/RTSP stream):
```bash
python candidate/vision/runner.py --prompt "the red coffee mug" --live 0 --preview
python candidate/vision/runner.py --prompt "the red coffee mug" --live path/to/frames/
python candidate/vision/runner.py --prompt "the red coffee mug" --live http://localhost:8080/stream
```

Outputs are written to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.
