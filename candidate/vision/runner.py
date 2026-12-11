"""
Unified Dual-Input Runner for Project ATLAS Level 3 Vision Pipeline.

Supports both:
  1. Complete video file:  python runner.py --prompt "the red coffee mug" --video sample.mp4
  2. Live frame stream:    python runner.py --prompt "the red coffee mug" --live 0
                           python runner.py --prompt "the red coffee mug" --live path/to/frame_dir
                           python runner.py --prompt "the red coffee mug" --live http://host:port/stream

Both input modes call the exact same `tracker.process_frame(frame, timestamp_ms, prompt)` API
and emit `out/tracks.jsonl` and `out/annotated.mp4`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2
import httpx
import numpy as np

# Ensure local imports work whether invoked from repo root or candidate/vision/
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker, annotate_frame


def _iter_video_frames(video_path: Path) -> Iterator[Tuple[np.ndarray, float, float]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = 30.0
    frame_period_ms = 1000.0 / fps
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts_ms = pos_ms if pos_ms and pos_ms > 0 else idx * frame_period_ms
            yield frame, ts_ms, fps
            idx += 1
    finally:
        cap.release()


def _iter_live_frames(
    live_source: str,
    max_frames: Optional[int] = None,
    poll_fps: float = 30.0,
) -> Iterator[Tuple[np.ndarray, float, float]]:
    """
    Ingest live frame-by-frame input from:
      - Webcam / capture device index (e.g., "0")
      - Directory of sequential image frames (png/jpg/jpeg/bmp)
      - HTTP/RTSP video stream or single-frame JPEG snapshot endpoint
    """
    src = live_source.strip()
    src_path = Path(src)

    # Mode A: Directory stream of frames
    if src_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        files = sorted(p for p in src_path.iterdir() if p.suffix.lower() in exts)
        if not files:
            raise RuntimeError(f"No image frames found in directory: {src_path}")
        period_ms = 1000.0 / max(1.0, poll_fps)
        for idx, img_path in enumerate(files):
            if max_frames is not None and idx >= max_frames:
                break
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            yield frame, idx * period_ms, poll_fps
        return

    # Mode B: HTTP single-JPEG snapshot polling (if URL doesn't open in VideoCapture or ends with .jpg/.jpeg/snapshot)
    if src.startswith(("http://", "https://")) and any(
        tok in src.lower() for tok in (".jpg", ".jpeg", "/snapshot", "/frame")
    ):
        t0 = time.perf_counter()
        idx = 0
        with httpx.Client(timeout=5.0) as client:
            while max_frames is None or idx < max_frames:
                resp = client.get(src)
                resp.raise_for_status()
                arr = np.frombuffer(resp.content, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    ts_ms = (time.perf_counter() - t0) * 1000.0
                    yield frame, ts_ms, poll_fps
                    idx += 1
                time.sleep(1.0 / max(1.0, poll_fps))
        return

    # Mode C: Webcam index or OpenCV stream URL (RTSP / MJPEG)
    if src.isdigit():
        cam_idx = int(src)
        print(f"[ATLAS Vision] Opening camera {cam_idx}...", file=sys.stderr, flush=True)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
    else:
        print(f"[ATLAS Vision] Opening live stream: {src}...", file=sys.stderr, flush=True)
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open live source: {live_source}. "
            "Check that no other app (Camera/Zoom/Teams/Browser) is using the webcam and Windows camera privacy is enabled."
        )
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = poll_fps
    t0 = time.perf_counter()
    idx = 0
    warmup_retries = 0
    try:
        while max_frames is None or idx < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                if idx == 0 and warmup_retries < 10:
                    warmup_retries += 1
                    time.sleep(0.05)
                    continue
                break
            if idx == 0:
                print("[ATLAS Vision] Live feed started (press 'q' in preview window to quit).", file=sys.stderr, flush=True)
            ts_ms = (time.perf_counter() - t0) * 1000.0
            yield frame, ts_ms, fps
            idx += 1
    finally:
        cap.release()


def run_pipeline(
    prompt: str,
    video_path: Optional[str] = None,
    live_source: Optional[str] = None,
    out_dir: Optional[str] = None,
    offline: Optional[bool] = None,
    mock_grounding: Optional[Dict[str, Any]] = None,
    save_video: bool = True,
    preview: bool = False,
    max_frames: Optional[int] = None,
    keyframe_interval_s: Optional[float] = None,
) -> Dict[str, Any]:
    if bool(video_path) == bool(live_source):
        raise ValueError("Specify exactly one of --video or --live.")

    out_root = Path(out_dir) if out_dir else (_HERE / "out")
    out_root.mkdir(parents=True, exist_ok=True)
    tracks_path = out_root / "tracks.jsonl"
    video_out_path = out_root / "annotated.mp4"

    kf_interval = (
        keyframe_interval_s
        if keyframe_interval_s is not None
        else float(os.environ.get("VISION_KEYFRAME_INTERVAL_S", "2.0"))
    )

    grounder = VisionGrounder(offline=offline, mock_grounding=mock_grounding)
    tracker = SegmenterTracker(grounder=grounder, keyframe_interval_s=kf_interval)

    frame_iter = (
        _iter_video_frames(Path(video_path))
        if video_path
        else _iter_live_frames(live_source or "0", max_frames=max_frames)
    )

    writer: Optional[cv2.VideoWriter] = None
    preview_window_ready = False
    latencies_ms = []
    status_counts: Dict[str, int] = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}
    total_frames = 0

    try:
        with tracks_path.open("w", encoding="utf-8") as fp:
            for frame, ts_ms, src_fps in frame_iter:
                if max_frames is not None and total_frames >= max_frames:
                    break

                # Core frame-processing API required by Level 3
                result = tracker.process_frame(frame, ts_ms, prompt)

                # Omit bulky OBB corner list from compact JSONL telemetry while keeping all required fields
                jsonl_row = {
                    "frame_idx": result["frame_idx"],
                    "timestamp_ms": result["timestamp_ms"],
                    "status": result["status"],
                    "centroid_px": result["centroid_px"],
                    "centroid_norm": result["centroid_norm"],
                    "bbox": result["bbox"],
                    "orientation_deg": result["orientation_deg"],
                    "area_px": result["area_px"],
                    "area_pct": result["area_pct"],
                    "displacement_px": result["displacement_px"],
                    "velocity_px_s": result["velocity_px_s"],
                    "fps_instant": result["fps_instant"],
                    "vlm_sync_age_ms": result["vlm_sync_age_ms"],
                }
                fp.write(json.dumps(jsonl_row) + "\n")

                latencies_ms.append(result["latency_ms"])
                status_counts[result["status"]] = status_counts.get(result["status"], 0) + 1
                total_frames += 1

                if save_video or preview:
                    annotated = annotate_frame(frame, tracker.last_mask, result, prompt)
                    if save_video:
                        if writer is None:
                            h, w = annotated.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_out_path), fourcc, float(src_fps), (w, h))
                        writer.write(annotated)
                    if preview:
                        if not preview_window_ready:
                            cv2.namedWindow("ATLAS Level 3 Vision", cv2.WINDOW_NORMAL)
                            try:
                                cv2.setWindowProperty("ATLAS Level 3 Vision", cv2.WND_PROP_TOPMOST, 1)
                            except cv2.error:
                                pass
                            preview_window_ready = True
                        cv2.imshow("ATLAS Level 3 Vision", annotated)
                        wait_ms = max(1, int(round(1000.0 / max(1.0, float(src_fps))))) if video_path else 1
                        if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                            break
    finally:
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
        grounder.close()

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    return {
        "prompt": prompt,
        "grounder_mode": grounder.mode_name,
        "frames_processed": total_frames,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": round(avg_fps, 2),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_video_path": str(video_out_path) if save_video else None,
    }


def _parse_mock_arg(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(raw)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PROJECT ATLAS Level 3 — Live Prompt-Driven Object Segmentation & Localization"
    )
    parser.add_argument("--prompt", required=True, help="Plain-English description of target object.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Path to complete input video file (.mp4/.avi).")
    source.add_argument("--live", help="Live source: camera index (0), frame directory, or HTTP/RTSP stream URL.")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: candidate/vision/out).")
    parser.add_argument("--offline", action="store_true", help="Force offline/mock grounder mode.")
    parser.add_argument("--mock-grounding", default=None, help="Optional mock VLM JSON string or path.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for live streams.")
    parser.add_argument("--no-video-out", action="store_true", help="Skip writing annotated.mp4.")
    parser.add_argument("--preview", action="store_true", help="Show live OpenCV preview window.")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video_path=args.video,
        live_source=args.live,
        out_dir=args.out_dir,
        offline=True if args.offline else None,
        mock_grounding=_parse_mock_arg(args.mock_grounding),
        save_video=not args.no_video_out,
        preview=args.preview,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
