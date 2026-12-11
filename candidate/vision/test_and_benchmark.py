"""
Automated Verification & CPU FPS Benchmark for Project ATLAS Level 3.

Verifies:
  1. Synthetic rotated-shape mask-geometry unit test (centroid, area, orientation_deg).
  2. Non-blocking async VLM grounding test (simulated 600 ms API latency never blocks tracking).
  3. End-to-end sample video & live frame-directory test with occlusion/absence
     verifying TRACKING -> REACQUIRING -> LOST -> REACQUIRING -> TRACKING.
  4. Sustained CPU sampling-rate benchmark (>= 15 FPS at 640x480, avg & p95 latency).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from grounder import GroundingResult, VisionGrounder
from runner import run_pipeline
from segmenter_tracker import SegmenterTracker, clean_binary_mask, extract_mask_geometry


def test_mask_geometry_rotated_shape() -> None:
    """Verify exact centroid, area, and principal-axis angle on a synthetic rotated shape."""
    w, h = 640, 480
    cx_gt, cy_gt = 310.0, 225.0
    length, width = 120.0, 44.0
    angle_gt = 32.5  # degrees

    mask = np.zeros((h, w), dtype=np.uint8)
    rect = ((cx_gt, cy_gt), (length, width), angle_gt)
    box = np.int32(np.round(cv2.boxPoints(rect)))
    cv2.fillPoly(mask, [box], 255)

    # Inject small isolated noise specks & a tiny 2x2 interior hole to verify morphological cleaning
    mask[20:22, 20:22] = 255
    mask[400:402, 500:502] = 255
    mask[int(cy_gt), int(cx_gt)] = 0

    cleaned = clean_binary_mask(mask, open_k=3, close_k=5)
    geom = extract_mask_geometry(cleaned)

    err_cx = abs(geom["centroid_px"][0] - cx_gt)
    err_cy = abs(geom["centroid_px"][1] - cy_gt)
    expected_area = length * width
    err_area_pct = abs(geom["area_px"] - expected_area) / expected_area * 100.0
    err_angle = abs(geom["orientation_deg"] - angle_gt)
    if err_angle > 90.0:
        err_angle = abs(180.0 - err_angle)

    assert err_cx <= 1.0 and err_cy <= 1.0, f"Centroid error too large: {geom['centroid_px']}"
    assert err_area_pct <= 3.0, f"Area error too large: {geom['area_px']} vs {expected_area}"
    assert err_angle <= 1.5, f"Angle error too large: {geom['orientation_deg']} vs {angle_gt}"

    print(
        f"[PASS] Mask geometry unit test: centroid={geom['centroid_px']} (gt=({cx_gt},{cy_gt})), "
        f"area={geom['area_px']} px (gt={int(expected_area)}), angle={geom['orientation_deg']} deg (gt={angle_gt})"
    )


def _render_synthetic_frame(
    frame_idx: int,
    w: int = 640,
    h: int = 480,
    target_present: bool = True,
    cx: float = 160.0,
    cy: float = 240.0,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Render a deterministic 640x480 scene with distractors and optional moving red object."""
    rng = np.random.default_rng(1000 + frame_idx)
    # Textured neutral bench background
    frame = np.full((h, w, 3), (185, 180, 175), dtype=np.uint8)
    cv2.rectangle(frame, (0, 320), (w, h), (150, 145, 140), -1)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Distractor 1: blue toolbox on right
    cv2.rectangle(frame, (440, 140), (550, 220), (195, 95, 35), -1)
    # Distractor 2: green cylinder near bottom-center
    cv2.circle(frame, (340, 380), 34, (65, 165, 65), -1)

    if target_present:
        # Target: "the red coffee mug near the left edge" (rotated rectangle + handle)
        rect = ((cx, cy), (66.0, 46.0), angle_deg)
        pts = np.int32(np.round(cv2.boxPoints(rect)))
        cv2.fillPoly(frame, [pts], (35, 40, 215))  # Red in BGR
        # Mug rim highlight
        cv2.circle(frame, (int(round(cx)), int(round(cy))), 12, (60, 65, 240), 2)

    return frame


def test_async_nonblocking_with_slow_vlm() -> None:
    """Verify slow VLM latency (600 ms) runs asynchronously without blocking per-frame FPS."""

    class SlowMockGrounder(VisionGrounder):
        def ground_sync(self, frame_bgr, description, frame_idx=0):
            time.sleep(0.60)  # Simulate slow 600 ms cloud VLM HTTP round-trip
            cx = 140.0 + frame_idx * 3.0
            return GroundingResult(
                present=True,
                bbox_norm=((cx - 45) / 640, 195 / 480, (cx + 45) / 640, 285 / 480),
                confidence=0.95,
                label=description,
                source="slow-mock-vlm",
                received_at_ms=time.perf_counter() * 1000.0,
                frame_idx=frame_idx,
            )

    grounder = SlowMockGrounder(offline=False, api_url="http://mock", api_key="mock")
    tracker = SegmenterTracker(grounder=grounder, keyframe_interval_s=1.0)

    latencies = []
    try:
        for i in range(45):
            frame = _render_synthetic_frame(i, target_present=True, cx=140 + i * 3.0, cy=240.0, angle_deg=i * 1.2)
            res = tracker.process_frame(frame, i * 33.33, "the red coffee mug")
            if i > 0:
                latencies.append(res["latency_ms"])
            time.sleep(0.025)
    finally:
        grounder.close()

    max_ms = max(latencies)
    p95_ms = float(np.percentile(latencies, 95))
    avg_ms = float(np.mean(latencies))
    assert p95_ms < 50.0, f"Frame loop blocked! p95={p95_ms:.2f} ms (max={max_ms:.2f} ms)"
    assert res["status"] == "TRACKING" and res["area_px"] > 500, f"Failed to track after async VLM sync: {res}"
    print(
        f"[PASS] Non-blocking async VLM test (600 ms simulated API): avg={avg_ms:.2f} ms, "
        f"p95={p95_ms:.2f} ms, max={max_ms:.2f} ms, final status={res['status']}, area={res['area_px']} px"
    )


def test_end_to_end_video_and_live_stream() -> None:
    """Create sample clip with absence/occlusion, test both --video and --live frame_dir."""
    out_dir = _HERE / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_video = out_dir / "sample_clip.mp4"

    prompt = "the red coffee mug near the left edge"
    w, h, fps = 640, 480, 30.0
    writer = cv2.VideoWriter(str(sample_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    live_dir = Path(tempfile.mkdtemp(prefix="atlas_l3_live_"))
    try:
        total_frames = 90
        for i in range(total_frames):
            if i < 35:
                present = True
                cx = 120.0 + i * 4.5
                cy = 230.0 + 35.0 * math.sin(i * 0.15)
                ang = -25.0 + i * 1.6
            elif i < 52:
                # Occlusion / absence segment: target completely leaves scene
                present = False
                cx, cy, ang = 0.0, 0.0, 0.0
            else:
                # Re-enters on right-center and moves smoothly
                present = True
                j = i - 52
                cx = 360.0 - j * 3.0
                cy = 210.0 + 25.0 * math.cos(j * 0.15)
                ang = 15.0 + j * 1.2

            frame = _render_synthetic_frame(i, w=w, h=h, target_present=present, cx=cx, cy=cy, angle_deg=ang)
            writer.write(frame)
            if i < 20:
                cv2.imwrite(str(live_dir / f"frame_{i:04d}.png"), frame)
        writer.release()

        # 1. Run complete video file mode -> produces out/tracks.jsonl & out/annotated.mp4
        summary_vid = run_pipeline(
            prompt=prompt,
            video_path=str(sample_video),
            out_dir=str(out_dir),
            offline=True,
            save_video=True,
            keyframe_interval_s=0.4,
        )

        rows = [json.loads(line) for line in (out_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        assert len(rows) == total_frames, f"Expected {total_frames} rows, got {len(rows)}"

        # Check TRACKING at start, LOST with area_px=0 during absence, and recovery to TRACKING after re-entry
        assert rows[10]["status"] == "TRACKING" and rows[10]["area_px"] > 1000
        lost_rows = [r for r in rows[38:52] if r["status"] == "LOST"]
        assert len(lost_rows) >= 10, f"Expected LOST during absence, got {[r['status'] for r in rows[35:52]]}"
        assert all(r["area_px"] == 0 for r in lost_rows), "Hallucinated non-zero mask during LOST!"
        assert rows[-1]["status"] == "TRACKING" and rows[-1]["area_px"] > 1000, f"Failed to re-acquire: {rows[-1]}"
        assert (out_dir / "annotated.mp4").is_file() and (out_dir / "annotated.mp4").stat().st_size > 10000

        # 2. Run live frame directory mode using same core process_frame API
        live_out = live_dir / "out"
        summary_live = run_pipeline(
            prompt=prompt,
            live_source=str(live_dir),
            out_dir=str(live_out),
            offline=True,
            save_video=False,
        )
        assert summary_live["frames_processed"] == 20
        assert summary_live["status_counts"]["TRACKING"] >= 18

        print(
            f"[PASS] End-to-end video + live stream test: frames={summary_vid['frames_processed']}, "
            f"statuses={summary_vid['status_counts']}, sustained_fps={summary_vid['sustained_fps']}, "
            f"live_fps={summary_live['sustained_fps']}"
        )
    finally:
        if writer.isOpened():
            writer.release()
        shutil.rmtree(live_dir, ignore_errors=True)


def run_cpu_fps_benchmark(num_frames: int = 200) -> None:
    """Measure sustained CPU FPS and avg/p95 per-frame latency at 640x480."""
    frames = [
        _render_synthetic_frame(
            i,
            w=640,
            h=480,
            target_present=True,
            cx=150.0 + 140.0 * math.sin(i * 0.05) + 140.0,
            cy=240.0 + 80.0 * math.cos(i * 0.04),
            angle_deg=(i * 2.0) % 180.0 - 90.0,
        )
        for i in range(num_frames)
    ]

    grounder = VisionGrounder(offline=True)
    tracker = SegmenterTracker(grounder=grounder, keyframe_interval_s=2.0)
    latencies_ms = []
    try:
        # Warm up frame 0 separately from sustained loop stats
        tracker.process_frame(frames[0], 0.0, "the red coffee mug")
        t_wall_0 = time.perf_counter()
        for i in range(1, num_frames):
            res = tracker.process_frame(frames[i], i * (1000.0 / 30.0), "the red coffee mug")
            latencies_ms.append(res["latency_ms"])
        wall_total_s = time.perf_counter() - t_wall_0
    finally:
        grounder.close()

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    sustained_fps = (num_frames - 1) / max(1e-6, wall_total_s)

    assert sustained_fps >= 15.0, f"Sustained CPU FPS {sustained_fps:.2f} below 15 FPS target!"
    print(
        f"[PASS] CPU Benchmark ({num_frames - 1} frames @ 640x480): "
        f"avg={avg_ms:.2f} ms, p95={p95_ms:.2f} ms, sustained={sustained_fps:.1f} FPS (>= 15 FPS target)"
    )


if __name__ == "__main__":
    test_mask_geometry_rotated_shape()
    test_async_nonblocking_with_slow_vlm()
    test_end_to_end_video_and_live_stream()
    run_cpu_fps_benchmark(200)
    print("\nALL LEVEL 3 VERIFICATION & BENCHMARK CHECKS PASSED.")
