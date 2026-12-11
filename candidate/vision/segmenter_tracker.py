"""
High-FPS Local Segmentation, Mask Processing & Tracking Engine (Level 3).

Combines asynchronous semantic grounding (`VisionGrounder`) with a fast local
LAB + Hue-Saturation likelihood segmenter, morphological denoising, connected
component selection, exact mask-moment geometry extraction, and temporal
drift/absence state handling (`TRACKING` -> `REACQUIRING` -> `LOST`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from grounder import GroundingResult, VisionGrounder


def extract_mask_geometry(binary_mask: np.ndarray) -> Dict[str, Any]:
    """
    Compute exact spatial geometry directly from a single-channel binary mask (0/255).

    Returns:
      - area_px, area_pct
      - centroid_px, centroid_norm
      - bbox: [x, y, w, h]
      - orientation_deg: principal axis angle in (-90, 90] from central moments
      - obb_points: 4 corners [[x, y], ...] of cv2.minAreaRect
    """
    h, w = binary_mask.shape[:2]
    mask_u8 = np.where(binary_mask > 0, 255, 0).astype(np.uint8)
    m = cv2.moments(mask_u8, binaryImage=True)
    area_px = int(round(m["m00"]))

    if area_px <= 0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": [0, 0, 0, 0],
            "orientation_deg": 0.0,
            "obb_points": [],
        }

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    area_pct = 100.0 * area_px / max(1, h * w)

    # Principal-axis angle from second-order central image moments
    mu20 = float(m["mu20"])
    mu02 = float(m["mu02"])
    mu11 = float(m["mu11"])
    if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
        orientation_deg = 0.0
    else:
        theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        orientation_deg = math.degrees(theta_rad)
        if orientation_deg <= -90.0:
            orientation_deg += 180.0
        elif orientation_deg > 90.0:
            orientation_deg -= 180.0

    bx, by, bw, bh = cv2.boundingRect(mask_u8)
    pts = cv2.findNonZero(mask_u8)
    obb_points = []
    if pts is not None and len(pts) >= 3:
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        obb_points = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in box]

    return {
        "area_px": area_px,
        "area_pct": round(area_pct, 4),
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / w, 5), round(cy / h, 5)],
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "orientation_deg": round(orientation_deg, 3),
        "obb_points": obb_points,
    }


def clean_binary_mask(raw_mask: np.ndarray, open_k: int = 3, close_k: int = 5) -> np.ndarray:
    """Apply morphological opening (denoise) and closing (fill holes) to a binary mask."""
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)
    return cleaned


class SegmenterTracker:
    """
    Real-time local segmentation & tracking engine backed by async VLM grounding.

    Core API required by Level 3:
      `process_frame(frame, timestamp, description) -> result_dict`
    """

    def __init__(
        self,
        grounder: VisionGrounder,
        keyframe_interval_s: float = 2.0,
        reacq_cooldown_s: float = 0.4,
        work_max_width: int = 320,
        max_missed_reacq: int = 2,
    ) -> None:
        self.grounder = grounder
        self.keyframe_interval_s = keyframe_interval_s
        self.reacq_cooldown_s = reacq_cooldown_s
        self.work_max_width = work_max_width
        self.max_missed_reacq = max_missed_reacq

        self._frame_idx = 0
        self._last_vlm_req_wall_s = -1e9
        self._last_vlm_rx_wall_ms: Optional[float] = None
        self._last_vlm_result: Optional[GroundingResult] = None

        # Appearance model (in working resolution)
        self._fg_lab_mean: Optional[np.ndarray] = None
        self._fg_lab_std: Optional[np.ndarray] = None
        self._bg_lab_mean: Optional[np.ndarray] = None
        self._bg_lab_std: Optional[np.ndarray] = None
        self._fg_hs_hist: Optional[np.ndarray] = None
        self._bg_hs_hist: Optional[np.ndarray] = None
        self._use_hs: bool = False

        # Temporal state (in working resolution)
        self._status: str = "LOST"
        self._prev_centroid_work: Optional[Tuple[float, float]] = None
        self._velocity_work: Tuple[float, float] = (0.0, 0.0)
        self._prev_bbox_work: Optional[Tuple[int, int, int, int]] = None
        self._ema_area_work: Optional[float] = None
        self._prev_timestamp_ms: Optional[float] = None
        self._missed_frames: int = 0

        # Output state (in original frame coordinates)
        self._prev_centroid_orig: Optional[Tuple[float, float]] = None
        self._last_mask_work: Optional[np.ndarray] = None
        self._last_orig_shape: Optional[Tuple[int, int]] = None

    @property
    def last_mask(self) -> Optional[np.ndarray]:
        if self._last_mask_work is None or self._last_orig_shape is None:
            return None
        oh, ow = self._last_orig_shape
        wh, ww = self._last_mask_work.shape[:2]
        if (oh, ow) == (wh, ww):
            return self._last_mask_work
        return cv2.resize(self._last_mask_work, (ow, oh), interpolation=cv2.INTER_NEAREST)

    def _to_work(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        if w <= self.work_max_width:
            return frame_bgr, 1.0
        scale = self.work_max_width / float(w)
        work = cv2.resize(
            frame_bgr,
            (self.work_max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        return work, scale

    def _fit_appearance_from_bbox(
        self,
        work_bgr: np.ndarray,
        bbox_norm: Tuple[float, float, float, float],
    ) -> Optional[Tuple[int, int, int, int]]:
        """Fit foreground vs surrounding-ring LAB & HS appearance models from VLM bbox."""
        h, w = work_bgr.shape[:2]
        x1 = max(0, min(w - 2, int(round(bbox_norm[0] * w))))
        y1 = max(0, min(h - 2, int(round(bbox_norm[1] * h))))
        x2 = max(x1 + 2, min(w, int(round(bbox_norm[2] * w))))
        y2 = max(y1 + 2, min(h, int(round(bbox_norm[3] * h))))
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            return None

        lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)

        # Inner 70% core as initial foreground sample, outer ring as background sample
        pad_x = max(1, int(round(0.15 * bw)))
        pad_y = max(1, int(round(0.15 * bh)))
        ix1, iy1 = min(x2 - 1, x1 + pad_x), min(y2 - 1, y1 + pad_y)
        ix2, iy2 = max(ix1 + 1, x2 - pad_x), max(iy1 + 1, y2 - pad_y)

        fg_lab = lab[iy1:iy2, ix1:ix2].reshape(-1, 3)

        # Background ring around bbox (fallback to image border if bbox fills frame)
        ring_mask = np.zeros((h, w), dtype=np.uint8)
        rx1 = max(0, x1 - max(12, bw // 2))
        ry1 = max(0, y1 - max(12, bh // 2))
        rx2 = min(w, x2 + max(12, bw // 2))
        ry2 = min(h, y2 + max(12, bh // 2))
        ring_mask[ry1:ry2, rx1:rx2] = 255
        ring_mask[max(0, y1 - 2):min(h, y2 + 2), max(0, x1 - 2):min(w, x2 + 2)] = 0
        bg_pixels = lab[ring_mask > 0]
        if len(bg_pixels) < 50:
            border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
            bg_pixels = border

        self._bg_lab_mean = np.median(bg_pixels, axis=0)
        self._bg_lab_std = np.maximum(np.std(bg_pixels, axis=0), np.array([10.0, 6.0, 6.0], dtype=np.float32))

        # Refine FG pixels inside bbox: keep pixels sufficiently distinct from background
        box_lab = lab[y1:y2, x1:x2]
        bg_dist = np.linalg.norm((box_lab - self._bg_lab_mean) / self._bg_lab_std, axis=2)
        fg_sel = box_lab[bg_dist > 1.8]
        if len(fg_sel) >= 24:
            fg_samples = fg_sel
        else:
            fg_samples = fg_lab

        self._fg_lab_mean = np.median(fg_samples, axis=0)
        self._fg_lab_std = np.maximum(np.std(fg_samples, axis=0), np.array([14.0, 8.0, 8.0], dtype=np.float32))

        # 2D Hue-Saturation histogram if foreground has chromatic saturation
        fg_hsv_patch = hsv[iy1:iy2, ix1:ix2]
        mean_sat = float(np.mean(fg_hsv_patch[:, :, 1]))
        self._use_hs = mean_sat > 40.0
        if self._use_hs:
            fg_sat_mask = cv2.inRange(
                hsv[y1:y2, x1:x2],
                np.array([0, 35, 30], dtype=np.uint8),
                np.array([179, 255, 255], dtype=np.uint8),
            )
            fg_hist = cv2.calcHist([hsv[y1:y2, x1:x2]], [0, 1], fg_sat_mask, [24, 16], [0, 180, 0, 256])
            cv2.normalize(fg_hist, fg_hist, 0, 255, cv2.NORM_MINMAX)
            self._fg_hs_hist = fg_hist
        else:
            self._fg_hs_hist = None

        return (x1, y1, bw, bh)

    def _segment_roi(
        self,
        work_bgr: np.ndarray,
        roi: Tuple[int, int, int, int],
        pred_center: Optional[Tuple[float, float]],
        max_jump_px: Optional[float],
        strict_prior: bool,
    ) -> Optional[np.ndarray]:
        """Compute cleaned binary mask inside `roi` = (rx1, ry1, rx2, ry2) in work coords."""
        if self._fg_lab_mean is None or self._bg_lab_mean is None:
            return None

        h, w = work_bgr.shape[:2]
        rx1, ry1, rx2, ry2 = roi
        if rx2 <= rx1 + 2 or ry2 <= ry1 + 2:
            return None

        patch_bgr = work_bgr[ry1:ry2, rx1:rx2]
        lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        inv_fg0 = 1.0 / self._fg_lab_std[0]
        inv_fg1 = 1.0 / self._fg_lab_std[1]
        inv_fg2 = 1.0 / self._fg_lab_std[2]
        d_fg_sq = (
            ((l_ch - self._fg_lab_mean[0]) * inv_fg0) ** 2
            + ((a_ch - self._fg_lab_mean[1]) * inv_fg1) ** 2
            + ((b_ch - self._fg_lab_mean[2]) * inv_fg2) ** 2
        )

        inv_bg0 = 1.0 / self._bg_lab_std[0]
        inv_bg1 = 1.0 / self._bg_lab_std[1]
        inv_bg2 = 1.0 / self._bg_lab_std[2]
        d_bg_sq = (
            ((l_ch - self._bg_lab_mean[0]) * inv_bg0) ** 2
            + ((a_ch - self._bg_lab_mean[1]) * inv_bg1) ** 2
            + ((b_ch - self._bg_lab_mean[2]) * inv_bg2) ** 2
        )

        # Must look genuinely like the foreground object (prevents spilling onto background/room)
        if self._use_hs and self._fg_hs_hist is not None:
            lab_match = (d_fg_sq < 6.0) | ((d_fg_sq < 14.0) & ((d_bg_sq - d_fg_sq) > 0.6))
            hsv_patch = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
            bp = cv2.calcBackProject([hsv_patch], [0, 1], self._fg_hs_hist, [0, 180, 0, 256], 1.0)
            sat_ok = hsv_patch[:, :, 1] > 35
            hs_match = (bp > 18) & sat_ok
            raw_patch = np.where((lab_match & (bp > 8)) | (hs_match & (d_fg_sq < 18.0)), 255, 0).astype(np.uint8)
        else:
            lab_match = (d_fg_sq < 4.5) & ((d_bg_sq - d_fg_sq) > 0.8)
            raw_patch = np.where(lab_match, 255, 0).astype(np.uint8)

        cleaned_patch = clean_binary_mask(raw_patch, open_k=3, close_k=5)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned_patch, connectivity=8)
        if num_labels <= 1:
            return None

        min_area = max(25, int(0.0003 * w * h))
        best_label = -1
        best_score = -1e18

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            # Reject abrupt anomalous area spikes (> 2.5x expected) during active tracking
            if strict_prior and self._ema_area_work is not None:
                if area > 2.5 * self._ema_area_work or area < 0.2 * self._ema_area_work:
                    continue

            cx_full = rx1 + float(centroids[lbl][0])
            cy_full = ry1 + float(centroids[lbl][1])

            dist = 0.0
            if pred_center is not None:
                dist = math.hypot(cx_full - pred_center[0], cy_full - pred_center[1])
                if strict_prior and max_jump_px is not None and dist > max_jump_px:
                    continue

            # Score prefers high foreground likelihood, consistent area, and proximity to prediction
            comp_mask = labels == lbl
            mean_ll = float(np.mean((d_bg_sq - d_fg_sq)[comp_mask]))
            mean_fg = float(np.mean(d_fg_sq[comp_mask]))
            if mean_ll < 0.35 and mean_fg > 4.5:
                continue

            area_score = float(area)
            if self._ema_area_work is not None:
                ratio = min(area, self._ema_area_work) / max(area, self._ema_area_work)
                area_score *= 0.4 + 0.6 * ratio

            prox_penalty = dist * (2.5 if strict_prior else 0.25)
            score = area_score + mean_ll * 25.0 - prox_penalty
            if score > best_score:
                best_score = score
                best_label = lbl

        if best_label == -1:
            return None

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry1:ry2, rx1:rx2] = np.where(labels == best_label, 255, 0).astype(np.uint8)
        return full_mask

    def _update_appearance_ema(self, work_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.08) -> None:
        """Gently adapt foreground LAB mean under slow illumination changes."""
        if self._fg_lab_mean is None:
            return
        lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        fg_px = lab[mask > 0]
        if len(fg_px) >= 30:
            cur_mean = np.median(fg_px, axis=0)
            self._fg_lab_mean = (1.0 - alpha) * self._fg_lab_mean + alpha * cur_mean

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        description: str,
    ) -> Dict[str, Any]:
        """
        Process a single video/stream frame without blocking on VLM calls.

        Args:
            frame: BGR uint8 image (H x W x 3).
            timestamp: Timestamp in milliseconds.
            description: Plain-English target object description.

        Returns:
            Structured spatial telemetry dict including `status`, `centroid_px`,
            `centroid_norm`, `bbox`, `orientation_deg`, `area_px`, `area_pct`,
            `displacement_px`, `velocity_px_s`, `fps_instant`, and `vlm_sync_age_ms`.
        """
        t_start = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]
        work_bgr, scale = self._to_work(frame)
        work_h, work_w = work_bgr.shape[:2]

        dt_s = 0.0
        if self._prev_timestamp_ms is not None:
            dt_s = max(1e-4, (timestamp - self._prev_timestamp_ms) / 1000.0)

        # 1. Non-blocking poll of any completed async VLM grounding result
        vlm_res = self.grounder.poll_result()
        just_grounded = False
        if vlm_res is not None:
            self._last_vlm_result = vlm_res
            self._last_vlm_rx_wall_ms = vlm_res.received_at_ms
            if vlm_res.present and vlm_res.bbox_norm is not None:
                # Fit appearance on the exact frame the VLM inspected (handles async latency under motion)
                fit_src = self._to_work(vlm_res.frame_bgr)[0] if vlm_res.frame_bgr is not None else work_bgr
                vlm_box = self._fit_appearance_from_bbox(fit_src, vlm_res.bbox_norm)
                if vlm_box is not None:
                    just_grounded = True
                    vx, vy, vw, vh = vlm_box
                    # Seed search position if currently lost or reacquiring
                    if self._status != "TRACKING" or self._prev_centroid_work is None:
                        self._prev_bbox_work = vlm_box
                        self._prev_centroid_work = (vx + vw * 0.5, vy + vh * 0.5)
                        self._velocity_work = (0.0, 0.0)
            else:
                # VLM confirmed object is absent: drop stale track immediately if not actively locked
                if self._status != "TRACKING":
                    self._status = "LOST"
                    self._prev_centroid_work = None
                    self._prev_bbox_work = None
                    self._ema_area_work = None

        # 2. Decide whether to trigger a non-blocking async VLM request
        now_wall_s = time.perf_counter()
        need_startup = self._frame_idx == 0 and self._last_vlm_result is None
        need_keyframe = (now_wall_s - self._last_vlm_req_wall_s) >= self.keyframe_interval_s
        eff_reacq_cd = 0.05 if (self.grounder.offline and self._fg_lab_mean is None) else self.reacq_cooldown_s
        need_reacq = self._status in ("REACQUIRING", "LOST") and (
            (now_wall_s - self._last_vlm_req_wall_s) >= eff_reacq_cd
        )
        if need_startup or need_keyframe or need_reacq:
            if self.grounder.request_async(frame, description, self._frame_idx):
                self._last_vlm_req_wall_s = now_wall_s

        # 3. Bootstrap first frame synchronously ONLY in offline mode if worker hasn't delivered yet
        if self._frame_idx == 0 and self._fg_lab_mean is None and self.grounder.offline:
            sync_res = self.grounder.ground_sync(frame, description, self._frame_idx)
            self._last_vlm_result = sync_res
            self._last_vlm_rx_wall_ms = sync_res.received_at_ms
            if sync_res.present and sync_res.bbox_norm is not None:
                vlm_box = self._fit_appearance_from_bbox(work_bgr, sync_res.bbox_norm)
                if vlm_box is not None:
                    just_grounded = True
                    vx, vy, vw, vh = vlm_box
                    self._prev_bbox_work = vlm_box
                    self._prev_centroid_work = (vx + vw * 0.5, vy + vh * 0.5)

        # 4. Fast local per-frame segmentation inside predicted ROI (or full frame if reacquiring)
        mask_work: Optional[np.ndarray] = None
        if self._fg_lab_mean is not None:
            pred_c: Optional[Tuple[float, float]] = None
            if self._prev_centroid_work is not None:
                pred_c = (
                    max(0.0, min(work_w - 1.0, self._prev_centroid_work[0] + self._velocity_work[0] * dt_s)),
                    max(0.0, min(work_h - 1.0, self._prev_centroid_work[1] + self._velocity_work[1] * dt_s)),
                )

            diag_work = math.hypot(work_w, work_h)
            if self._status == "TRACKING" and self._prev_bbox_work is not None and pred_c is not None:
                _, _, bw, bh = self._prev_bbox_work
                half_w = max(75, int(round(bw * 1.4)))
                half_h = max(75, int(round(bh * 1.4)))
                roi = (
                    max(0, int(round(pred_c[0] - half_w))),
                    max(0, int(round(pred_c[1] - half_h))),
                    min(work_w, int(round(pred_c[0] + half_w))),
                    min(work_h, int(round(pred_c[1] + half_h))),
                )
                mask_work = self._segment_roi(
                    work_bgr,
                    roi=roi,
                    pred_center=pred_c,
                    max_jump_px=max(60.0, 0.25 * diag_work),
                    strict_prior=True,
                )
            else:
                # Full-frame search during REACQUIRING / LOST
                mask_work = self._segment_roi(
                    work_bgr,
                    roi=(0, 0, work_w, work_h),
                    pred_center=pred_c,
                    max_jump_px=None,
                    strict_prior=False,
                )

        # 5. Update tracking state & extract geometry directly from binary mask
        if mask_work is not None and int(np.count_nonzero(mask_work)) > 0:
            geom_work = extract_mask_geometry(mask_work)
            if geom_work["area_px"] > 0:
                inv = 1.0 / scale
                cx_w, cy_w = geom_work["centroid_px"]
                bx_w, by_w, bw_w, bh_w = geom_work["bbox"]
                geom = {
                    "area_px": int(round(geom_work["area_px"] * (inv * inv))),
                    "area_pct": geom_work["area_pct"],
                    "centroid_px": [round(cx_w * inv, 2), round(cy_w * inv, 2)],
                    "centroid_norm": geom_work["centroid_norm"],
                    "bbox": [
                        int(round(bx_w * inv)),
                        int(round(by_w * inv)),
                        int(round(bw_w * inv)),
                        int(round(bh_w * inv)),
                    ],
                    "orientation_deg": geom_work["orientation_deg"],
                    "obb_points": [[round(p[0] * inv, 2), round(p[1] * inv, 2)] for p in geom_work["obb_points"]],
                }

                prev_status = self._status
                if prev_status == "LOST":
                    self._status = "REACQUIRING"
                else:
                    self._status = "TRACKING"
                self._missed_frames = 0

                if self._prev_centroid_work is not None and dt_s > 0 and prev_status == "TRACKING":
                    inst_vx = (cx_w - self._prev_centroid_work[0]) / dt_s
                    inst_vy = (cy_w - self._prev_centroid_work[1]) / dt_s
                    self._velocity_work = (
                        0.6 * self._velocity_work[0] + 0.4 * inst_vx,
                        0.6 * self._velocity_work[1] + 0.4 * inst_vy,
                    )
                else:
                    self._velocity_work = (0.0, 0.0)

                self._prev_centroid_work = (cx_w, cy_w)
                self._prev_bbox_work = (bx_w, by_w, bw_w, bh_w)
                w_area = float(geom_work["area_px"])
                self._ema_area_work = w_area if self._ema_area_work is None else (0.8 * self._ema_area_work + 0.2 * w_area)

                if self._status == "TRACKING" and not just_grounded:
                    self._update_appearance_ema(work_bgr, mask_work)

                cx_orig, cy_orig = geom["centroid_px"]
                if self._prev_centroid_orig is not None and prev_status == "TRACKING":
                    disp_px = math.hypot(cx_orig - self._prev_centroid_orig[0], cy_orig - self._prev_centroid_orig[1])
                    vel_px_s = disp_px / dt_s if dt_s > 0 else 0.0
                else:
                    disp_px = 0.0
                    vel_px_s = 0.0

                self._prev_centroid_orig = (cx_orig, cy_orig)
                self._last_mask_work = mask_work
                self._last_orig_shape = (orig_h, orig_w)
            else:
                mask_work = None

        if mask_work is None or int(np.count_nonzero(mask_work)) == 0:
            self._missed_frames += 1
            if self._status == "TRACKING" and self._missed_frames <= self.max_missed_reacq:
                self._status = "REACQUIRING"
            else:
                self._status = "LOST"
                self._velocity_work = (0.0, 0.0)
            self._prev_centroid_orig = None
            self._last_mask_work = np.zeros((work_h, work_w), dtype=np.uint8)
            self._last_orig_shape = (orig_h, orig_w)
            geom = extract_mask_geometry(self._last_mask_work)
            disp_px = 0.0
            vel_px_s = 0.0

        elapsed_s = max(1e-6, time.perf_counter() - t_start)
        fps_instant = 1.0 / elapsed_s
        vlm_sync_age_ms = (
            round(max(0.0, time.perf_counter() * 1000.0 - self._last_vlm_rx_wall_ms), 2)
            if self._last_vlm_rx_wall_ms is not None
            else -1.0
        )

        result = {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(float(timestamp), 3),
            "status": self._status,
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "displacement_px": round(disp_px, 3),
            "velocity_px_s": round(vel_px_s, 2),
            "fps_instant": round(fps_instant, 2),
            "latency_ms": round(elapsed_s * 1000.0, 3),
            "vlm_sync_age_ms": vlm_sync_age_ms,
            "obb_points": geom["obb_points"],
        }

        self._frame_idx += 1
        self._prev_timestamp_ms = float(timestamp)
        return result


def annotate_frame(
    frame_bgr: np.ndarray,
    binary_mask: Optional[np.ndarray],
    result: Dict[str, Any],
    description: str = "",
) -> np.ndarray:
    """Render semi-transparent mask, contour, OBB, centroid crosshair, orientation arrow & HUD."""
    vis = frame_bgr.copy()
    status = result.get("status", "LOST")
    status_colors = {
        "TRACKING": (40, 210, 80),
        "REACQUIRING": (0, 190, 255),
        "LOST": (40, 60, 235),
    }
    badge_color = status_colors.get(status, (200, 200, 200))

    if binary_mask is not None and result.get("area_px", 0) > 0:
        fg = binary_mask > 0
        overlay = vis.copy()
        overlay[fg] = (0, 220, 120)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0.0)

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 160), 2)

        obb_pts = result.get("obb_points") or []
        if len(obb_pts) == 4:
            poly = np.array(obb_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [poly], True, (255, 210, 0), 1, cv2.LINE_AA)

        bx, by, bw, bh = result["bbox"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 180, 40), 1)

        cx, cy = result["centroid_px"]
        cxi, cyi = int(round(cx)), int(round(cy))
        cv2.drawMarker(vis, (cxi, cyi), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

        theta_rad = math.radians(result["orientation_deg"])
        arrow_len = max(28, min(90, int(0.55 * max(bw, bh))))
        ax = int(round(cxi + arrow_len * math.cos(theta_rad)))
        ay = int(round(cyi + arrow_len * math.sin(theta_rad)))
        cv2.arrowedLine(vis, (cxi, cyi), (ax, ay), (0, 140, 255), 2, tipLength=0.25)

    # Top HUD bar
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 54), (20, 24, 30), -1)
    cv2.rectangle(vis, (10, 10), (145, 42), badge_color, -1)
    cv2.putText(vis, status, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 15, 15), 2, cv2.LINE_AA)

    hud_line1 = (
        f"FPS: {result.get('fps_instant', 0):.1f} | Area: {result.get('area_px', 0)} px "
        f"({result.get('area_pct', 0):.2f}%) | Angle: {result.get('orientation_deg', 0):.1f} deg"
    )
    cv2.putText(vis, hud_line1, (160, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1, cv2.LINE_AA)

    c_txt = (
        f"Centroid: {result['centroid_px']}" if result.get("centroid_px") else "Centroid: None"
    )
    hud_line2 = f"{c_txt} | VLM age: {result.get('vlm_sync_age_ms', -1):.0f} ms | Prompt: {description[:42]}"
    cv2.putText(vis, hud_line2, (160, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 190, 205), 1, cv2.LINE_AA)
    return vis
