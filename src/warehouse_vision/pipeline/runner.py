"""Pipeline orchestrator connecting source, detector, tracker, analytics, overlay, and GT eval."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from warehouse_vision.analytics.engine import AnalyticsEngine
from warehouse_vision.contracts.models import (
    DwellRecord,
    PipelineConfig,
    SourceType,
    TrackerType,
    ZoneEvent,
)
from warehouse_vision.detectors.base import BaseDetector
from warehouse_vision.detectors.factory import create_detector
from warehouse_vision.evaluation.ground_truth import (
    MOTBox,
    load_camera_calibration,
    load_ground_truth,
    resolve_camera_id,
)
from warehouse_vision.evaluation.mot_metrics import (
    compute_macro_mot_metrics,
    evaluate_mot,
    evaluate_mot_by_class,
)
from warehouse_vision.io.video_source import BaseFrameSource, create_frame_source
from warehouse_vision.io.video_writer import BaseVideoWriter, OpenCVVideoWriter
from warehouse_vision.presentation.overlay import OverlayRenderer
from warehouse_vision.reporting.sinks import EventReportWriter, LatencyStats
from warehouse_vision.synthetic.scenarios import SyntheticScenario, get_synthetic_scenario
from warehouse_vision.trackers.base import BaseTracker
from warehouse_vision.trackers.factory import create_tracker

_KNOWN_SYNTHETIC_SCENARIOS = {"warehouse_mixed_demo"}


@dataclass(frozen=True)
class RunResult:
    """Artifacts and structured results produced by a completed pipeline run."""

    output_dir: Path
    summary: dict[str, Any]
    events: list[ZoneEvent]
    dwell_records: list[DwellRecord]
    metrics: dict[str, Any] | None = None


def _infer_source_type(source_uri: str, fallback: SourceType) -> SourceType:
    lowered = source_uri.lower()
    if lowered.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return SourceType.RTSP
    if source_uri in _KNOWN_SYNTHETIC_SCENARIOS:
        return SourceType.SYNTHETIC
    if Path(source_uri).is_dir():
        return SourceType.IMAGE_SEQUENCE
    if fallback == SourceType.SYNTHETIC:
        return SourceType.VIDEO
    return SourceType.VIDEO


def apply_runtime_overrides(
    config: PipelineConfig,
    *,
    camera_id: str | None = None,
    source_uri: str | None = None,
    device: str | None = None,
    output_dir: str | Path | None = None,
    tracker_type: TrackerType | None = None,
    max_frames: int | None = None,
    warmup_frames: int | None = None,
    render_video: bool | None = None,
    detector_model_path: str | None = None,
    detector_imgsz: int | None = None,
    detector_conf_threshold: float | None = None,
    tracker_det_thresh: float | None = None,
    tracker_high_thresh: float | None = None,
    tracker_new_track_thresh: float | None = None,
    tracker_with_reid: bool | None = None,
    tracker_buffer: int | None = None,
    tracker_match_thresh: float | None = None,
) -> PipelineConfig:
    """Return a copy of `PipelineConfig` with CLI/benchmark runtime overrides applied cleanly."""
    source_updates: dict[str, Any] = {}
    if source_uri is not None:
        source_updates["uri"] = source_uri
        source_updates["source_type"] = _infer_source_type(source_uri, config.source.source_type)
    if max_frames is not None:
        source_updates["max_frames"] = max_frames

    detector_updates: dict[str, Any] = {}
    if device is not None:
        detector_updates["device"] = device
    if detector_model_path is not None:
        detector_updates["model_path"] = detector_model_path
    if detector_imgsz is not None:
        detector_updates["imgsz"] = detector_imgsz
    if detector_conf_threshold is not None:
        detector_updates["confidence_threshold"] = detector_conf_threshold

    tracker_updates: dict[str, Any] = {}
    if tracker_type is not None:
        tracker_updates["tracker_type"] = tracker_type
    if tracker_det_thresh is not None:
        tracker_updates["det_thresh"] = tracker_det_thresh
    elif detector_conf_threshold is not None and config.tracker.det_thresh is not None:
        tracker_updates["det_thresh"] = detector_conf_threshold
    if tracker_high_thresh is not None:
        tracker_updates["track_high_thresh"] = tracker_high_thresh
        if config.tracker.track_low_thresh > tracker_high_thresh:
            tracker_updates["track_low_thresh"] = tracker_high_thresh
    if tracker_new_track_thresh is not None:
        tracker_updates["new_track_thresh"] = tracker_new_track_thresh
    if tracker_with_reid is not None:
        tracker_updates["with_reid"] = tracker_with_reid
    if tracker_buffer is not None:
        tracker_updates["track_buffer"] = tracker_buffer
    if tracker_match_thresh is not None:
        tracker_updates["match_thresh"] = tracker_match_thresh

    output_updates: dict[str, Any] = {}
    if output_dir is not None:
        output_updates["output_dir"] = str(output_dir)
    if render_video is not None:
        output_updates["render_video"] = render_video

    top_updates: dict[str, Any] = {
        "source": config.source.model_copy(update=source_updates)
        if source_updates
        else config.source,
        "detector": config.detector.model_copy(update=detector_updates)
        if detector_updates
        else config.detector,
        "tracker": config.tracker.model_copy(update=tracker_updates)
        if tracker_updates
        else config.tracker,
        "output": config.output.model_copy(update=output_updates)
        if output_updates
        else config.output,
    }
    if camera_id is not None and camera_id.strip():
        top_updates["camera_id"] = camera_id.strip()
    if warmup_frames is not None:
        top_updates["warmup_frames"] = warmup_frames

    return config.model_copy(update=top_updates)


class PipelineRunner:
    """Executes the decoupled video analytics pipeline, optional rendering, and GT evaluation."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        source: BaseFrameSource | None = None,
        detector: BaseDetector | None = None,
        tracker: BaseTracker | None = None,
        analytics: AnalyticsEngine | None = None,
        reporter: EventReportWriter | None = None,
        renderer: OverlayRenderer | None = None,
        video_writer: BaseVideoWriter | None = None,
        ground_truth_path: Path | None = None,
        gt_camera_id: str | None = None,
    ) -> None:
        self._config = config
        self._ground_truth_path = ground_truth_path
        self._gt_camera_id = gt_camera_id

        scenario: SyntheticScenario | None = None
        if config.source.source_type == SourceType.SYNTHETIC:
            scenario = get_synthetic_scenario(
                config.source.uri,
                num_frames=config.source.max_frames,
                fps=config.source.fps_override,
                width=config.source.frame_width,
                height=config.source.frame_height,
            )

        self._source = source or create_frame_source(
            config.source,
            camera_id=config.camera_id,
            scenario=scenario,
        )
        self._detector = detector or create_detector(
            config.detector,
            device=config.detector.device,
            scenario=scenario,
        )
        self._tracker = tracker or create_tracker(
            config.tracker,
            class_mapping=config.detector.class_mapping,
            device=config.detector.device,
            det_thresh=config.detector.confidence_threshold,
            scenario=scenario,
        )
        homography = None
        scale_factor = 1.0
        cal_candidate = (
            Path(config.calibration_path)
            if config.calibration_path
            else (
                ground_truth_path.parent / "calibration.json"
                if ground_truth_path is not None
                else None
            )
        )
        if cal_candidate is not None and cal_candidate.is_file() and config.proximity_rules:
            cal_cam = self._resolve_gt_camera_id() or config.camera_id
            try:
                cal_info = load_camera_calibration(cal_candidate, cal_cam)
                homography = cal_info.homography
                scale_factor = cal_info.scale_factor if cal_info.scale_factor is not None else 1.0
            except (KeyError, ValueError):
                homography = None

        self._analytics = analytics or AnalyticsEngine(
            camera_id=config.camera_id,
            zones=config.zones,
            proximity_rules=config.proximity_rules,
            homography=homography,
            scale_factor=scale_factor,
        )
        self._reporter = reporter or EventReportWriter(config.output)
        self._renderer = renderer
        self._video_writer = video_writer

    def _resolve_gt_camera_id(self) -> str | None:
        if self._gt_camera_id is not None and self._gt_camera_id.strip():
            return self._gt_camera_id.strip()
        if self._config.source.source_type != SourceType.SYNTHETIC:
            inferred = resolve_camera_id(source_uri=self._config.source.uri)
            if inferred:
                return inferred
        return self._config.camera_id

    def run(self) -> RunResult:
        """Run the full pipeline to completion and return structured outputs."""
        latency = LatencyStats()
        all_events: list[ZoneEvent] = []
        pred_boxes_by_frame: dict[int, list[MOTBox]] = {}
        processed_frames: list[int] = []
        frames_processed = 0
        last_timestamp_sec = 0.0

        render_enabled = self._config.output.render_video or self._video_writer is not None
        renderer = self._renderer
        video_writer = self._video_writer
        annotated_video_name: str | None = None

        if render_enabled:
            if renderer is None:
                renderer = OverlayRenderer(self._config.zones)
            if video_writer is None:
                video_out = self._reporter.output_dir / self._config.output.video_filename
                video_writer = OpenCVVideoWriter(
                    video_out,
                    fps=self._source.fps,
                    codec=self._config.output.video_codec,
                )
            annotated_video_name = self._config.output.video_filename

        wall_start = time.perf_counter()
        metrics_payload: dict[str, Any] | None = None

        try:
            with self._source as frame_stream:
                iterator = iter(frame_stream)
                while True:
                    t0 = time.perf_counter()
                    try:
                        frame = next(iterator)
                    except StopIteration:
                        break
                    t_src = time.perf_counter()

                    detections = self._detector.detect(frame)
                    t_det = time.perf_counter()

                    tracks = self._tracker.update(detections, frame)
                    t_trk = time.perf_counter()

                    analytics_result = self._analytics.process_frame(
                        frame_index=frame.frame_index,
                        timestamp_sec=frame.timestamp_sec,
                        frame_width=frame.width,
                        frame_height=frame.height,
                        tracks=tracks,
                    )
                    t_ana = time.perf_counter()

                    if render_enabled and renderer is not None and video_writer is not None:
                        elapsed_so_far = time.perf_counter() - wall_start
                        live_fps = (
                            (frames_processed + 1) / elapsed_so_far if elapsed_so_far > 0 else None
                        )
                        annotated = renderer.render(
                            frame,
                            tracks,
                            analytics_result,
                            live_fps=live_fps,
                        )
                        video_writer.write(annotated)
                    t_ren = time.perf_counter()

                    self._reporter.write_events(analytics_result.events)
                    self._reporter.write_tracks_mot(frame.frame_index, tracks)
                    t_rep = time.perf_counter()

                    if self._ground_truth_path is not None:
                        pred_boxes_by_frame[frame.frame_index] = [
                            MOTBox(
                                frame_index=frame.frame_index,
                                track_id=trk.track_id,
                                bbox_xyxy=trk.bbox_xyxy,
                                class_name=trk.class_name,
                                confidence=trk.confidence,
                            )
                            for trk in tracks
                        ]
                        processed_frames.append(frame.frame_index)

                    all_events.extend(analytics_result.events)
                    frames_processed += 1
                    last_timestamp_sec = frame.timestamp_sec

                    latency.source_ms.append((t_src - t0) * 1000.0)
                    latency.detect_ms.append((t_det - t_src) * 1000.0)
                    latency.track_ms.append((t_trk - t_det) * 1000.0)
                    latency.analytics_ms.append((t_ana - t_trk) * 1000.0)
                    latency.render_ms.append((t_ren - t_ana) * 1000.0)
                    latency.report_ms.append((t_rep - t_ren) * 1000.0)
                    latency.total_ms.append((t_rep - t0) * 1000.0)

            flush_events = self._analytics.flush()
            if flush_events:
                self._reporter.write_events(flush_events)
                all_events.extend(flush_events)

            elapsed_wall = time.perf_counter() - wall_start
            avg_fps = round(frames_processed / elapsed_wall, 2) if elapsed_wall > 0.0 else 0.0
            warmup = self._config.warmup_frames
            latency_summary = latency.to_summary_dict(warmup_frames=warmup)

            mot_summary_for_report: dict[str, Any] | None = None
            if self._ground_truth_path is not None:
                eval_cfg = self._config.evaluation
                gt_cam = self._resolve_gt_camera_id()
                eval_classes = (
                    {v.strip().lower() for v in eval_cfg.gt_class_mapping.values() if v.strip()}
                    if eval_cfg.ignore_unmapped_gt_classes and eval_cfg.gt_class_mapping
                    else None
                )
                gt_data = load_ground_truth(
                    self._ground_truth_path,
                    camera_id=gt_cam,
                    source_uri=self._config.source.uri,
                    gt_class_mapping=eval_cfg.gt_class_mapping,
                    ignore_unmapped_gt_classes=eval_cfg.ignore_unmapped_gt_classes,
                    target_classes=self._config.detector.target_classes,
                    min_box_area_px=eval_cfg.min_box_area_px,
                )
                filtered_preds = (
                    {
                        f_idx: [b for b in boxes if b.class_name.lower() in eval_classes]
                        for f_idx, boxes in pred_boxes_by_frame.items()
                    }
                    if eval_classes is not None
                    else pred_boxes_by_frame
                )
                mot_result = evaluate_mot(
                    gt_data.frames,
                    filtered_preds,
                    iou_threshold=eval_cfg.iou_threshold,
                    frame_indices=processed_frames,
                )
                ordered_eval_classes: list[str] = []
                if eval_cfg.gt_class_mapping:
                    for mapped_cls in eval_cfg.gt_class_mapping.values():
                        norm_cls = mapped_cls.strip().lower()
                        if norm_cls and norm_cls not in ordered_eval_classes:
                            ordered_eval_classes.append(norm_cls)
                per_class_results = evaluate_mot_by_class(
                    gt_data.frames,
                    filtered_preds,
                    iou_threshold=eval_cfg.iou_threshold,
                    frame_indices=processed_frames,
                    classes=ordered_eval_classes or None,
                )
                per_class_dict = {
                    cls_name: res.to_dict() for cls_name, res in per_class_results.items()
                }
                per_class_macro = compute_macro_mot_metrics(per_class_results)
                mot_dict = mot_result.to_dict()
                metrics_payload = {
                    **mot_dict,
                    "per_class": per_class_dict,
                    "per_class_macro": per_class_macro,
                    "camera_id": gt_data.camera_id or self._config.camera_id,
                    "ground_truth_path": str(self._ground_truth_path),
                    "ground_truth_format": gt_data.source_format,
                    "gt_stats": gt_data.stats,
                    "avg_fps": avg_fps,
                    "mean_frame_latency_ms": latency_summary["total_mean_ms"],
                    "warmup_frames": warmup,
                    "warmup_frames_excluded": latency_summary["warmup_frames_excluded"],
                    "steady_avg_fps": latency_summary["steady_avg_fps"],
                    "steady_mean_frame_latency_ms": latency_summary["steady_mean_ms"],
                    "steady_p50_ms": latency_summary["steady_p50_ms"],
                    "steady_p95_ms": latency_summary["steady_p95_ms"],
                    "latency_ms": latency_summary,
                }
                self._reporter.write_metrics(metrics_payload)
                mot_summary_for_report = {
                    "hota": mot_dict["hota"],
                    "deta": mot_dict["deta"],
                    "assa": mot_dict["assa"],
                    "idf1": mot_dict["idf1"],
                    "mota": mot_dict["mota"],
                    "idsw": mot_dict["idsw"],
                    "precision": mot_dict["precision"],
                    "recall": mot_dict["recall"],
                    "per_class": {
                        cls_name: {
                            "hota": cls_metrics["hota"],
                            "deta": cls_metrics["deta"],
                            "assa": cls_metrics["assa"],
                            "idf1": cls_metrics["idf1"],
                            "mota": cls_metrics["mota"],
                            "idsw": cls_metrics["idsw"],
                            "precision": cls_metrics["precision"],
                            "recall": cls_metrics["recall"],
                            "num_gt": cls_metrics["num_gt"],
                            "num_pred": cls_metrics["num_pred"],
                        }
                        for cls_name, cls_metrics in per_class_dict.items()
                    },
                    "per_class_macro": per_class_macro,
                    "avg_fps": avg_fps,
                    "mean_frame_latency_ms": latency_summary["total_mean_ms"],
                    "steady_avg_fps": latency_summary["steady_avg_fps"],
                    "steady_mean_frame_latency_ms": latency_summary["steady_mean_ms"],
                    "steady_p50_ms": latency_summary["steady_p50_ms"],
                    "steady_p95_ms": latency_summary["steady_p95_ms"],
                }

            dwell_records = self._analytics.get_all_dwell_records()
            summary = self._reporter.finalize(
                camera_id=self._config.camera_id,
                source_uri=self._config.source.uri,
                detector_type=self._config.detector.detector_type.value,
                tracker_type=self._config.tracker.tracker_type.value,
                device=self._config.detector.device,
                zones=self._config.zones,
                dwell_records=dwell_records,
                line_counts=self._analytics.get_line_counts(),
                frames_processed=frames_processed,
                elapsed_wall_sec=elapsed_wall,
                stream_duration_sec=last_timestamp_sec,
                latency=latency,
                warmup_frames=warmup,
                ground_truth_path=(
                    str(self._ground_truth_path) if self._ground_truth_path is not None else None
                ),
                mot_metrics=mot_summary_for_report,
                proximity_summary=self._analytics.get_proximity_summary(),
                annotated_video_filename=annotated_video_name,
            )
        finally:
            if video_writer is not None:
                video_writer.close()
            self._reporter.close()

        return RunResult(
            output_dir=self._reporter.output_dir,
            summary=summary,
            events=all_events,
            dwell_records=dwell_records,
            metrics=metrics_payload,
        )
