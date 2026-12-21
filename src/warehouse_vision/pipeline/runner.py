"""Pipeline orchestrator connecting frame source, detector, tracker, analytics, and reporting."""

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
from warehouse_vision.io.video_source import BaseFrameSource, create_frame_source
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
    source_uri: str | None = None,
    device: str | None = None,
    output_dir: str | Path | None = None,
    tracker_type: TrackerType | None = None,
    max_frames: int | None = None,
    render_video: bool | None = None,
) -> PipelineConfig:
    """Return a copy of `PipelineConfig` with CLI runtime overrides applied cleanly."""
    source_updates: dict[str, Any] = {}
    if source_uri is not None:
        source_updates["uri"] = source_uri
        source_updates["source_type"] = _infer_source_type(source_uri, config.source.source_type)
    if max_frames is not None:
        source_updates["max_frames"] = max_frames

    detector_updates: dict[str, Any] = {}
    if device is not None:
        detector_updates["device"] = device

    tracker_updates: dict[str, Any] = {}
    if tracker_type is not None:
        tracker_updates["tracker_type"] = tracker_type

    output_updates: dict[str, Any] = {}
    if output_dir is not None:
        output_updates["output_dir"] = str(output_dir)
    if render_video is not None:
        output_updates["render_video"] = render_video

    return config.model_copy(
        update={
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
    )


class PipelineRunner:
    """Executes the decoupled video analytics pipeline and writes structured reports."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        source: BaseFrameSource | None = None,
        detector: BaseDetector | None = None,
        tracker: BaseTracker | None = None,
        analytics: AnalyticsEngine | None = None,
        reporter: EventReportWriter | None = None,
        ground_truth_path: Path | None = None,
    ) -> None:
        self._config = config
        self._ground_truth_path = ground_truth_path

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
            scenario=scenario,
        )
        self._analytics = analytics or AnalyticsEngine(
            camera_id=config.camera_id,
            zones=config.zones,
        )
        self._reporter = reporter or EventReportWriter(config.output)

    def run(self) -> RunResult:
        """Run the full pipeline to completion and return structured outputs."""
        latency = LatencyStats()
        all_events: list[ZoneEvent] = []
        frames_processed = 0
        last_timestamp_sec = 0.0

        wall_start = time.perf_counter()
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

                    self._reporter.write_events(analytics_result.events)
                    self._reporter.write_tracks_mot(frame.frame_index, tracks)
                    t_rep = time.perf_counter()

                    all_events.extend(analytics_result.events)
                    frames_processed += 1
                    last_timestamp_sec = frame.timestamp_sec

                    latency.source_ms.append((t_src - t0) * 1000.0)
                    latency.detect_ms.append((t_det - t_src) * 1000.0)
                    latency.track_ms.append((t_trk - t_det) * 1000.0)
                    latency.analytics_ms.append((t_ana - t_trk) * 1000.0)
                    latency.report_ms.append((t_rep - t_ana) * 1000.0)
                    latency.total_ms.append((t_rep - t0) * 1000.0)

            flush_events = self._analytics.flush()
            if flush_events:
                self._reporter.write_events(flush_events)
                all_events.extend(flush_events)

            elapsed_wall = time.perf_counter() - wall_start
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
                ground_truth_path=(
                    str(self._ground_truth_path) if self._ground_truth_path is not None else None
                ),
            )
        finally:
            self._reporter.close()

        return RunResult(
            output_dir=self._reporter.output_dir,
            summary=summary,
            events=all_events,
            dwell_records=dwell_records,
        )
