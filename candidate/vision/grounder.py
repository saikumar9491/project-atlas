"""
Async Plain-English Vision Grounder for Project ATLAS (Level 3).

Decouples slow VLM/LLM plain-English semantic grounding from the high-FPS local
segmentation/tracking loop using a non-blocking background worker thread.

Supports:
  - OpenAI-compatible Chat Completions APIs (OpenAI, OpenRouter, Groq, vLLM, etc.)
  - Google Gemini REST APIs (`generativelanguage.googleapis.com/...:generateContent`)
  - Offline / zero-key deterministic heuristic + mock JSON fallback for testing
"""

from __future__ import annotations

import base64
import json
import os
import re
import ssl
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import httpx
import numpy as np


def _load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE pairs from candidate/vision/.env or repo .env if unset."""
    candidates = [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            pass


@dataclass
class GroundingResult:
    """Structured result from semantic VLM/LLM or offline grounding."""

    present: bool
    bbox_norm: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2) in [0, 1]
    confidence: float = 0.0
    label: str = ""
    color_hint: Optional[str] = None
    source: str = "offline"
    received_at_ms: float = 0.0
    frame_idx: int = 0
    frame_bgr: Optional[np.ndarray] = field(default=None, repr=False)
    raw_response: Optional[Dict[str, Any]] = field(default=None, repr=False)


# HSV color ranges (OpenCV H in [0, 179], S in [0, 255], V in [0, 255])
_COLOR_PROFILES = {
    "red": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))],
    "crimson": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))],
    "orange": [((6, 115, 65), (24, 255, 255))],
    "yellow": [((23, 100, 80), (36, 255, 255))],
    "green": [((38, 70, 50), (85, 255, 255))],
    "teal": [((80, 70, 50), (98, 255, 255))],
    "cyan": [((82, 80, 70), (102, 255, 255))],
    "blue": [((98, 80, 50), (132, 255, 255))],
    "purple": [((130, 60, 50), (160, 255, 255))],
    "pink": [((148, 50, 80), (172, 255, 255))],
}


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Parse raw JSON or markdown-fenced JSON from a VLM text reply."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def _clamp_bbox_norm(bbox: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox]
    # Auto-normalize if model returned 0..1000 scale
    if max(x1, y1, x2, y2) > 1.5:
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    if x2 <= x1 + 0.005 or y2 <= y1 + 0.005:
        return None
    return (x1, y1, x2, y2)


def _skin_mask_ycrcb(frame_bgr: np.ndarray) -> np.ndarray:
    """Detect human skin regions in YCrCb so non-person object prompts avoid locking onto faces/hands."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycrcb, np.array([0, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8))


def _detect_card_rectangle(frame_bgr: np.ndarray, desc_low: str) -> Optional[Tuple[float, float, float, float]]:
    """Detect a rectangular handheld card/badge using bright-card + edge-quad cues while suppressing skin/walls."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    skin = _skin_mask_ycrcb(frame_bgr)

    # Candidate map 1: bright low-saturation card body (typical PVC / paper ID card)
    bright_card = cv2.inRange(hsv, np.array([0, 0, 150], dtype=np.uint8), np.array([179, 85, 255], dtype=np.uint8))
    bright_card[skin > 0] = 0
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bright_card = cv2.morphologyEx(bright_card, cv2.MORPH_CLOSE, k5)
    bright_card = cv2.morphologyEx(bright_card, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    # Candidate map 2: closed Canny edges
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    min_area = 0.006 * w * h
    max_area = 0.20 * w * h
    best_score = -1.0
    best_box = None

    for source_map, weight_boost in ((bright_card, 1.3), (edges, 1.0)):
        contours, _ = cv2.findContours(source_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri < 50:
                continue
            approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
            if len(approx) < 4 or len(approx) > 6:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            rect_area = max(1, bw * bh)
            solidity = area / float(rect_area)
            aspect = bw / float(max(1, bh))
            if solidity < 0.72 or aspect < 0.45 or aspect > 2.2:
                continue

            # Reject regions that overlap heavily with skin (face/hand)
            skin_frac = float(np.count_nonzero(skin[by:by + bh, bx:bx + bw])) / float(rect_area)
            if skin_frac > 0.25:
                continue

            # ID cards have internal print/photo texture contrast (unlike a blank white wall)
            patch = gray[by:by + bh, bx:bx + bw]
            luma_std = float(np.std(patch))
            mean_luma = float(np.mean(patch))
            if luma_std < 8.0:
                continue

            nx, ny = (bx + bw * 0.5) / w, (by + bh * 0.5) / h
            spatial = 1.0
            if "left" in desc_low:
                spatial *= max(0.2, 1.3 - nx)
            if "right" in desc_low:
                spatial *= max(0.2, 0.3 + nx)
            score = area * solidity * weight_boost * (0.6 + mean_luma / 255.0) * min(2.0, luma_std / 20.0) * spatial
            if len(approx) == 4:
                score *= 1.4
            if score > best_score:
                best_score = score
                best_box = (bx / w, by / h, (bx + bw) / w, (by + bh) / h)

    return best_box


def _offline_ground_frame(
    frame_bgr: np.ndarray,
    description: str,
    frame_idx: int,
    mock_override: Optional[Dict[str, Any]] = None,
) -> GroundingResult:
    """
    Deterministic zero-key grounder for offline verification & CPU benchmarking.

    Supports either an explicit mock VLM JSON payload OR prompt-guided color/shape/spatial
    salience grounding when no API key is provided.
    """
    now_ms = time.perf_counter() * 1000.0
    if mock_override is not None:
        present = bool(mock_override.get("present", True))
        bbox = _clamp_bbox_norm(mock_override.get("bbox_norm")) if present else None
        return GroundingResult(
            present=present and bbox is not None,
            bbox_norm=bbox,
            confidence=float(mock_override.get("confidence", 0.95 if present else 0.0)),
            label=str(mock_override.get("label", description)),
            color_hint=mock_override.get("color_hint"),
            source="mock-json",
            received_at_ms=now_ms,
            frame_idx=frame_idx,
            raw_response=mock_override,
        )

    h, w = frame_bgr.shape[:2]
    desc_low = description.lower()
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    matched_color = None
    mask = None
    for cname, ranges in _COLOR_PROFILES.items():
        if re.search(rf"\b{re.escape(cname)}\b", desc_low):
            matched_color = cname
            mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            break

    # If prompt asks for a card/badge/id/phone/paper without a chromatic color, try rectangle detector only
    if mask is None and any(k in desc_low for k in ("card", "badge", "id", "passport", "phone", "paper", "note")):
        card_box = _detect_card_rectangle(frame_bgr, desc_low)
        if card_box is not None:
            return GroundingResult(
                present=True,
                bbox_norm=card_box,
                confidence=0.82,
                label=description,
                color_hint="rectangle",
                source="offline-card-detector",
                received_at_ms=now_ms,
                frame_idx=frame_idx,
            )
        return GroundingResult(
            present=False,
            bbox_norm=None,
            confidence=0.0,
            label=description,
            color_hint="rectangle",
            source="offline-card-detector",
            received_at_ms=now_ms,
            frame_idx=frame_idx,
        )

    if mask is None:
        if any(k in desc_low for k in ("white", "silver", "bright")):
            # Bright low-saturation foreground regions
            mask = cv2.inRange(hsv, np.array([0, 0, 175], dtype=np.uint8), np.array([179, 75, 255], dtype=np.uint8))
        else:
            # Fallback for neutral/achromatic prompts: regions contrasting with border background
            lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            border = np.concatenate(
                [lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]],
                axis=0,
            )
            bg_med = np.median(border, axis=0)
            dist = np.linalg.norm(lab - bg_med, axis=2)
            mask = np.where(dist > 24.0, 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(36, int(0.0005 * w * h))

    best_idx = -1
    best_score = -1.0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = centroids[idx]
        nx, ny = cx / w, cy / h
        spatial_weight = 1.0
        if "left" in desc_low:
            spatial_weight *= max(0.15, 1.3 - nx)
        if "right" in desc_low:
            spatial_weight *= max(0.15, 0.3 + nx)
        if "top" in desc_low or "upper" in desc_low:
            spatial_weight *= max(0.15, 1.3 - ny)
        if "bottom" in desc_low or "lower" in desc_low:
            spatial_weight *= max(0.15, 0.3 + ny)
        sat_weight = 1.0
        if matched_color is not None:
            mean_s = float(np.mean(hsv[:, :, 1][labels == idx]))
            sat_weight = (mean_s / 255.0) ** 2 + 0.05
        score = area * spatial_weight * sat_weight
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        return GroundingResult(
            present=False,
            bbox_norm=None,
            confidence=0.0,
            label=description,
            color_hint=matched_color,
            source="offline-heuristic",
            received_at_ms=now_ms,
            frame_idx=frame_idx,
        )

    bx, by, bw, bh, _ = stats[best_idx]
    bbox_norm = (
        max(0.0, bx / w),
        max(0.0, by / h),
        min(1.0, (bx + bw) / w),
        min(1.0, (by + bh) / h),
    )
    return GroundingResult(
        present=True,
        bbox_norm=bbox_norm,
        confidence=0.90,
        label=description,
        color_hint=matched_color,
        source="offline-heuristic",
        received_at_ms=now_ms,
        frame_idx=frame_idx,
    )


class VisionGrounder:
    """
    Non-blocking asynchronous VLM/LLM grounding adapter.

    Calls `request_async(frame_bgr, description, frame_idx)` from the fast tracking
    loop and retrieves completed results without blocking via `poll_result()`.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        offline: Optional[bool] = None,
        timeout_s: Optional[float] = None,
        mock_grounding: Optional[Dict[str, Any]] = None,
    ) -> None:
        _load_dotenv_if_present()
        self.api_url = (api_url or os.environ.get("VISION_API_URL") or "").strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY") or "").strip()
        self.model = (model or os.environ.get("VISION_MODEL") or "gpt-4o-mini").strip()
        self.timeout_s = timeout_s or float(os.environ.get("VISION_API_TIMEOUT_S", "12.0"))
        self.mock_grounding = mock_grounding

        has_real_key = bool(self.api_key) and "your_" not in self.api_key.lower()
        if offline is None:
            self.offline = not (has_real_key and bool(self.api_url))
        else:
            self.offline = bool(offline)

        self._lock = threading.Lock()
        self._pending_job: Optional[Tuple[np.ndarray, str, int]] = None
        self._latest_result: Optional[GroundingResult] = None
        self._in_flight = False
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="vision-grounder", daemon=True)
        self._worker.start()

    @property
    def mode_name(self) -> str:
        if self.offline:
            return "mock-json" if self.mock_grounding is not None else "offline-heuristic"
        return "gemini-rest" if "generativelanguage.googleapis.com" in self.api_url else "openai-compatible"

    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight or self._pending_job is not None

    def request_async(self, frame_bgr: np.ndarray, description: str, frame_idx: int) -> bool:
        """Queue a grounding request without blocking; drops stale queued jobs if busy."""
        with self._lock:
            if self._in_flight:
                return False
            self._pending_job = (frame_bgr.copy(), description, frame_idx)
            self._wake_event.set()
            return True

    def poll_result(self) -> Optional[GroundingResult]:
        """Pop the latest completed grounding result if available (non-blocking)."""
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            return res

    def ground_sync(self, frame_bgr: np.ndarray, description: str, frame_idx: int = 0) -> GroundingResult:
        """Synchronous helper used for offline unit tests or startup if desired."""
        if self.offline:
            return _offline_ground_frame(frame_bgr, description, frame_idx, self.mock_grounding)
        return self._call_remote_vlm(frame_bgr, description, frame_idx)

    def close(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.5)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.25)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                job = self._pending_job
                self._pending_job = None
                if job is None:
                    continue
                self._in_flight = True

            frame_bgr, description, frame_idx = job
            try:
                result = self.ground_sync(frame_bgr, description, frame_idx)
                result.frame_bgr = frame_bgr
            except Exception as exc:
                print(f"[VisionGrounder ERROR] frame={frame_idx}: {exc}", file=sys.stderr)
                result = GroundingResult(
                    present=False,
                    bbox_norm=None,
                    confidence=0.0,
                    label=f"error: {exc}",
                    source=self.mode_name,
                    received_at_ms=time.perf_counter() * 1000.0,
                    frame_idx=frame_idx,
                    frame_bgr=frame_bgr,
                )

            with self._lock:
                self._latest_result = result
                self._in_flight = False

    def _encode_frame_jpeg(self, frame_bgr: np.ndarray, max_dim: int = 640) -> str:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        resized = (
            cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame_bgr
        )
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for VLM grounding.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _build_prompt(self, description: str) -> str:
        return (
            "Locate the object matching this plain-English description in the image:\n"
            f'Description: "{description}"\n'
            "Respond ONLY with strict JSON matching this schema:\n"
            '{"present": true|false, "x_min": 0.0-1.0, "y_min": 0.0-1.0, "x_max": 0.0-1.0, "y_max": 0.0-1.0, "confidence": 0.0-1.0, "color_hint": "string_or_null"}\n'
            "Rules:\n"
            "- Coordinates must be normalized floats in [0.0, 1.0]: x_min/x_max are horizontal left/right, y_min/y_max are vertical top/bottom.\n"
            '- If the object is absent or not clearly visible, return {"present": false, "x_min": null, "y_min": null, "x_max": null, "y_max": null, "confidence": 0.0, "color_hint": null}.\n'
            "- Return tightly cropped bounds around the object itself."
        )

    def _call_remote_vlm(self, frame_bgr: np.ndarray, description: str, frame_idx: int) -> GroundingResult:
        b64_img = self._encode_frame_jpeg(frame_bgr)
        prompt = self._build_prompt(description)
        is_gemini = "generativelanguage.googleapis.com" in self.api_url

        if is_gemini:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 200,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}", "detail": "low"},
                            },
                        ],
                    }
                ],
            }
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

        ca_bundle = os.environ.get("VISION_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE")
        ssl_ctx = ssl.create_default_context(cafile=ca_bundle) if ca_bundle else ssl.create_default_context()

        with httpx.Client(timeout=self.timeout_s, verify=ssl_ctx) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            raw = resp.json()

        if is_gemini:
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = raw["choices"][0]["message"]["content"]

        parsed = _extract_json_block(text)
        present = bool(parsed.get("present", False))
        raw_box = parsed.get("bbox_norm")
        if raw_box is None and all(k in parsed and parsed[k] is not None for k in ("x_min", "y_min", "x_max", "y_max")):
            raw_box = [parsed["x_min"], parsed["y_min"], parsed["x_max"], parsed["y_max"]]
        elif raw_box is None and isinstance(parsed.get("box_2d"), (list, tuple)) and len(parsed["box_2d"]) == 4:
            ymin, xmin, ymax, xmax = parsed["box_2d"]
            raw_box = [xmin, ymin, xmax, ymax]
        bbox = _clamp_bbox_norm(raw_box) if present else None
        return GroundingResult(
            present=present and bbox is not None,
            bbox_norm=bbox,
            confidence=float(parsed.get("confidence", 0.0)),
            label=description,
            color_hint=parsed.get("color_hint"),
            source=self.mode_name,
            received_at_ms=time.perf_counter() * 1000.0,
            frame_idx=frame_idx,
            raw_response=parsed,
        )
