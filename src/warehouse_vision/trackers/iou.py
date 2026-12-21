"""Lightweight CPU IoU + constant-velocity Hungarian multi-object tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from warehouse_vision.contracts.models import Detection, FramePacket, Track, TrackerConfig
from warehouse_vision.trackers.base import BaseTracker

_IMPOSSIBLE_COST = 1e6


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape `(len(boxes_a), len(boxes_b))`."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union > 0.0, inter_area / union, 0.0)


@dataclass
class _IoUTrackState:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    age_frames: int = 1
    hits: int = 1
    time_since_update: int = 0
    velocity_xy: tuple[float, float] = (0.0, 0.0)

    def predict_bbox(self) -> tuple[float, float, float, float]:
        """Shift current box by damped constant velocity for next-frame association."""
        x1, y1, x2, y2 = self.bbox_xyxy
        vx, vy = self.velocity_xy
        return (x1 + vx, y1 + vy, x2 + vx, y2 + vy)


class IoUTracker(BaseTracker):
    """Two-stage (high/low confidence) IoU + Hungarian tracker for lightweight CPU execution."""

    def __init__(self, config: TrackerConfig) -> None:
        self._config = config
        default_iou = max(0.15, round(1.0 - config.match_thresh, 4))
        self._iou_thresh = float(config.extra_params.get("iou_thresh", default_iou))
        self._min_hits = int(config.extra_params.get("min_hits", 1))
        self._next_id: int = 1
        self._tracks: list[_IoUTrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def _associate(
        self,
        track_indices: list[int],
        detections: list[Detection],
        predicted_boxes: list[tuple[float, float, float, float]],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_indices or not detections:
            return ([], list(track_indices), list(range(len(detections))))

        t_boxes = np.asarray([predicted_boxes[i] for i in track_indices], dtype=np.float64)
        d_boxes = np.asarray([det.bbox_xyxy for det in detections], dtype=np.float64)
        iou_mat = compute_iou_matrix(t_boxes, d_boxes)

        cost = 1.0 - iou_mat
        for row_idx, t_idx in enumerate(track_indices):
            track_cls = self._tracks[t_idx].class_id
            for col_idx, det in enumerate(detections):
                if det.class_id != track_cls or iou_mat[row_idx, col_idx] < self._iou_thresh:
                    cost[row_idx, col_idx] = _IMPOSSIBLE_COST

        row_ind, col_ind = linear_sum_assignment(cost)
        matched: list[tuple[int, int]] = []
        matched_rows: set[int] = set()
        matched_cols: set[int] = set()

        for r, c in zip(row_ind, col_ind, strict=True):
            if cost[r, c] < _IMPOSSIBLE_COST:
                matched.append((track_indices[int(r)], int(c)))
                matched_rows.add(int(r))
                matched_cols.add(int(c))

        unmatched_tracks = [
            track_indices[i] for i in range(len(track_indices)) if i not in matched_rows
        ]
        unmatched_dets = [j for j in range(len(detections)) if j not in matched_cols]
        return (matched, unmatched_tracks, unmatched_dets)

    def _apply_match(self, track: _IoUTrackState, det: Detection) -> None:
        prev_cx = (track.bbox_xyxy[0] + track.bbox_xyxy[2]) / 2.0
        prev_cy = (track.bbox_xyxy[1] + track.bbox_xyxy[3]) / 2.0
        curr_cx, curr_cy = det.center
        step = max(1, track.time_since_update + 1)
        raw_vx = (curr_cx - prev_cx) / step
        raw_vy = (curr_cy - prev_cy) / step
        vx = 0.7 * raw_vx + 0.3 * track.velocity_xy[0]
        vy = 0.7 * raw_vy + 0.3 * track.velocity_xy[1]

        track.bbox_xyxy = det.bbox_xyxy
        track.confidence = det.confidence
        track.class_id = det.class_id
        track.class_name = det.class_name
        track.hits += 1
        track.time_since_update = 0
        track.velocity_xy = (vx, vy)

    def update(self, detections: list[Detection], frame: FramePacket) -> list[Track]:
        # Step 1: predict next positions and increment age for existing tracks.
        predicted_boxes: list[tuple[float, float, float, float]] = []
        for trk in self._tracks:
            trk.age_frames += 1
            predicted_boxes.append(trk.predict_bbox())

        high_dets = [d for d in detections if d.confidence >= self._config.track_high_thresh]
        low_dets = [
            d
            for d in detections
            if self._config.track_low_thresh <= d.confidence < self._config.track_high_thresh
        ]

        # Step 2: primary association using high-confidence detections.
        all_track_indices = list(range(len(self._tracks)))
        matched_high, unmatched_tracks, unmatched_high_dets = self._associate(
            all_track_indices, high_dets, predicted_boxes
        )
        matched_track_set: set[int] = set()
        for t_idx, d_idx in matched_high:
            self._apply_match(self._tracks[t_idx], high_dets[d_idx])
            matched_track_set.add(t_idx)

        # Step 3: secondary ByteTrack-style association for recently active tracks.
        recently_active = [i for i in unmatched_tracks if self._tracks[i].time_since_update == 0]
        matched_low, _still_unmatched_active, _ = self._associate(
            recently_active, low_dets, predicted_boxes
        )
        for t_idx, d_idx in matched_low:
            self._apply_match(self._tracks[t_idx], low_dets[d_idx])
            matched_track_set.add(t_idx)

        # Step 4: age out unmatched tracks and slightly damp coasting velocity.
        for idx, trk in enumerate(self._tracks):
            if idx not in matched_track_set:
                trk.time_since_update += 1
                trk.bbox_xyxy = predicted_boxes[idx]
                trk.velocity_xy = (trk.velocity_xy[0] * 0.8, trk.velocity_xy[1] * 0.8)

        # Step 5: spawn new tracks from unmatched high-confidence detections.
        for d_idx in unmatched_high_dets:
            det = high_dets[d_idx]
            if det.confidence < self._config.new_track_thresh:
                continue
            self._tracks.append(
                _IoUTrackState(
                    track_id=self._next_id,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    class_name=det.class_name,
                )
            )
            self._next_id += 1

        # Step 6: prune expired tracks beyond `track_buffer`.
        self._tracks = [
            trk for trk in self._tracks if trk.time_since_update <= self._config.track_buffer
        ]

        output: list[Track] = []
        for trk in self._tracks:
            if trk.time_since_update != 0:
                continue
            if trk.hits < self._min_hits:
                continue
            output.append(
                Track(
                    track_id=trk.track_id,
                    bbox_xyxy=trk.bbox_xyxy,
                    confidence=trk.confidence,
                    class_id=trk.class_id,
                    class_name=trk.class_name,
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    age_frames=trk.age_frames,
                    hits=trk.hits,
                    time_since_update=trk.time_since_update,
                    velocity_xy=trk.velocity_xy,
                    is_confirmed=True,
                )
            )
        return output
