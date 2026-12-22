"""Event and summary report writers decoupled from analytics and visualization."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from warehouse_vision.analytics.counting import LineCountSummary
from warehouse_vision.contracts.models import (
    DwellRecord,
    EventType,
    ExitReason,
    OutputConfig,
    Track,
    ZoneConfig,
    ZoneEvent,
    ZoneType,
)

_CSV_FIELDNAMES = [
    "event_id",
    "wall_time_utc",
    "timestamp_sec",
    "frame_index",
    "camera_id",
    "zone_id",
    "zone_type",
    "event_type",
    "track_id",
    "class_name",
    "dwell_sec",
    "anchor_x",
    "anchor_y",
    "confidence",
    "metadata_json",
]


@dataclass
class LatencyStats:
    """Collects per-frame and per-stage execution latencies in milliseconds."""

    total_ms: list[float] = field(default_factory=list)
    source_ms: list[float] = field(default_factory=list)
    detect_ms: list[float] = field(default_factory=list)
    track_ms: list[float] = field(default_factory=list)
    analytics_ms: list[float] = field(default_factory=list)
    render_ms: list[float] = field(default_factory=list)
    report_ms: list[float] = field(default_factory=list)

    def to_summary_dict(self, *, warmup_frames: int = 5) -> dict[str, float | int]:
        def _mean(values: list[float]) -> float:
            return round(float(np.mean(values)), 3) if values else 0.0

        def _pct(values: list[float], q: float) -> float:
            return round(float(np.percentile(values, q)), 3) if values else 0.0

        total_count = len(self.total_ms)
        excluded = warmup_frames if warmup_frames > 0 and total_count > warmup_frames else 0
        steady_total = self.total_ms[excluded:]
        steady_mean_ms = _mean(steady_total)
        steady_sum_sec = float(np.sum(steady_total)) / 1000.0 if steady_total else 0.0
        steady_fps = round(len(steady_total) / steady_sum_sec, 2) if steady_sum_sec > 0.0 else 0.0

        return {
            "total_mean_ms": _mean(self.total_ms),
            "p50_ms": _pct(self.total_ms, 50),
            "p95_ms": _pct(self.total_ms, 95),
            "p99_ms": _pct(self.total_ms, 99),
            "warmup_frames": warmup_frames,
            "warmup_frames_excluded": excluded,
            "steady_frames_count": len(steady_total),
            "steady_avg_fps": steady_fps,
            "steady_mean_ms": steady_mean_ms,
            "steady_p50_ms": _pct(steady_total, 50),
            "steady_p95_ms": _pct(steady_total, 95),
            "steady_p99_ms": _pct(steady_total, 99),
            "source_mean_ms": _mean(self.source_ms),
            "detect_mean_ms": _mean(self.detect_ms),
            "track_mean_ms": _mean(self.track_ms),
            "analytics_mean_ms": _mean(self.analytics_ms),
            "render_mean_ms": _mean(self.render_ms),
            "report_mean_ms": _mean(self.report_ms),
        }


class EventReportWriter:
    """Writes timestamped JSONL/CSV events, MOT track logs, and `summary.json` reports."""

    def __init__(self, output_config: OutputConfig, output_dir: Path | None = None) -> None:
        self._config = output_config
        self._output_dir = (
            Path(output_dir) if output_dir is not None else Path(output_config.output_dir)
        )
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._jsonl_file: TextIO | None = None
        self._csv_file: TextIO | None = None
        self._csv_writer: csv.DictWriter[str] | None = None
        self._mot_file: TextIO | None = None
        self._artifacts: dict[str, str] = {}
        self._events: list[ZoneEvent] = []

        if self._config.write_jsonl:
            jsonl_path = self._output_dir / "events.jsonl"
            self._jsonl_file = jsonl_path.open("w", encoding="utf-8")
            self._artifacts["events_jsonl"] = jsonl_path.name

        if self._config.write_csv:
            csv_path = self._output_dir / "events.csv"
            self._csv_file = csv_path.open("w", encoding="utf-8", newline="")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=_CSV_FIELDNAMES)
            self._csv_writer.writeheader()
            self._artifacts["events_csv"] = csv_path.name

        if self._config.write_mot_txt:
            mot_path = self._output_dir / "tracks_mot.txt"
            self._mot_file = mot_path.open("w", encoding="utf-8")
            self._artifacts["tracks_mot"] = mot_path.name

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def write_events(self, events: list[ZoneEvent]) -> None:
        """Append domain events to configured JSONL and CSV sinks."""
        for event in events:
            self._events.append(event)
            if self._jsonl_file is not None:
                self._jsonl_file.write(event.model_dump_json() + "\n")
            if self._csv_writer is not None:
                self._csv_writer.writerow(
                    {
                        "event_id": event.event_id,
                        "wall_time_utc": event.wall_time_utc.isoformat(),
                        "timestamp_sec": f"{event.timestamp_sec:.6f}",
                        "frame_index": event.frame_index,
                        "camera_id": event.camera_id,
                        "zone_id": event.zone_id,
                        "zone_type": event.zone_type.value,
                        "event_type": event.event_type.value,
                        "track_id": event.track_id,
                        "class_name": event.class_name,
                        "dwell_sec": f"{event.dwell_sec:.6f}",
                        "anchor_x": f"{event.anchor_xy[0]:.3f}",
                        "anchor_y": f"{event.anchor_xy[1]:.3f}",
                        "confidence": f"{event.confidence:.4f}",
                        "metadata_json": json.dumps(event.metadata, ensure_ascii=False),
                    }
                )

    def write_tracks_mot(self, frame_index: int, tracks: list[Track]) -> None:
        """Write tracks in 1-based MOTChallenge format (`frame,id,x,y,w,h,conf,-1,-1,-1`)."""
        if self._mot_file is None:
            return
        mot_frame = frame_index + 1
        for trk in tracks:
            x1, y1, _x2, _y2 = trk.bbox_xyxy
            self._mot_file.write(
                f"{mot_frame},{trk.track_id},{x1:.2f},{y1:.2f},"
                f"{trk.width:.2f},{trk.height:.2f},{trk.confidence:.4f},-1,-1,-1\n"
            )

    def write_metrics(self, metrics_payload: dict[str, Any]) -> Path:
        """Write full MOT evaluation metrics payload to `metrics.json`."""
        metrics_path = self._output_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._artifacts["metrics_json"] = metrics_path.name
        return metrics_path

    def close(self) -> None:
        """Flush and close all open file handles safely."""
        for handle in (self._jsonl_file, self._csv_file, self._mot_file):
            if handle is not None and not handle.closed:
                handle.flush()
                handle.close()
        self._jsonl_file = None
        self._csv_file = None
        self._csv_writer = None
        self._mot_file = None

    def finalize(
        self,
        *,
        camera_id: str,
        source_uri: str,
        detector_type: str,
        tracker_type: str,
        device: str,
        zones: list[ZoneConfig],
        dwell_records: list[DwellRecord],
        line_counts: dict[str, LineCountSummary],
        frames_processed: int,
        elapsed_wall_sec: float,
        stream_duration_sec: float,
        latency: LatencyStats,
        warmup_frames: int = 5,
        ground_truth_path: str | None = None,
        mot_metrics: dict[str, Any] | None = None,
        proximity_summary: dict[str, dict[str, Any]] | None = None,
        annotated_video_filename: str | None = None,
    ) -> dict[str, Any]:
        """Close streaming sinks and write the aggregate `summary.json` report."""
        self.close()

        event_counts: dict[str, int] = {}
        for event in self._events:
            key = event.event_type.value
            event_counts[key] = event_counts.get(key, 0) + 1

        records_by_zone: dict[str, list[DwellRecord]] = {}
        for rec in dwell_records:
            records_by_zone.setdefault(rec.zone_id, []).append(rec)

        zone_summaries: dict[str, dict[str, Any]] = {}
        for zone in zones:
            zid = zone.zone_id
            z_events = [evt for evt in self._events if evt.zone_id == zid]
            z_records = records_by_zone.get(zid, [])
            dwells = [rec.total_dwell_sec for rec in z_records]

            z_summary: dict[str, Any] = {
                "name": zone.name,
                "zone_type": zone.zone_type.value,
                "target_classes": list(zone.target_classes),
                "entries": sum(1 for e in z_events if e.event_type == EventType.ZONE_ENTER),
                "exits": sum(1 for e in z_events if e.event_type == EventType.ZONE_EXIT),
                "normal_exits": sum(1 for r in z_records if r.exit_reason == ExitReason.NORMAL),
                "end_of_stream_exits": sum(
                    1 for r in z_records if r.exit_reason == ExitReason.END_OF_STREAM
                ),
                "violations": sum(
                    1 for e in z_events if e.event_type == EventType.SAFETY_VIOLATION
                ),
                "dwell_threshold_hits": sum(
                    1 for e in z_events if e.event_type == EventType.DWELL_THRESHOLD_REACHED
                ),
                "sessions_count": len(z_records),
                "mean_dwell_sec": round(float(np.mean(dwells)), 4) if dwells else 0.0,
                "max_dwell_sec": round(float(np.max(dwells)), 4) if dwells else 0.0,
                "p95_dwell_sec": round(float(np.percentile(dwells, 95)), 4) if dwells else 0.0,
                "grace_recoveries_total": sum(rec.grace_recovery_count for rec in z_records),
            }

            if zone.zone_type == ZoneType.COUNTING_LINE:
                line_sum = line_counts.get(zid)
                z_summary["line_in"] = line_sum.in_count if line_sum else 0
                z_summary["line_out"] = line_sum.out_count if line_sum else 0
                z_summary["net_count"] = line_sum.net_count if line_sum else 0

            zone_summaries[zid] = z_summary

        avg_fps = round(frames_processed / elapsed_wall_sec, 2) if elapsed_wall_sec > 0.0 else 0.0

        if annotated_video_filename is not None:
            self._artifacts["annotated_video"] = annotated_video_filename

        if self._config.write_summary_json:
            self._artifacts["summary_json"] = "summary.json"

        latency_summary = latency.to_summary_dict(warmup_frames=warmup_frames)
        summary: dict[str, Any] = {
            "camera_id": camera_id,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "source_uri": source_uri,
            "detector_type": detector_type,
            "tracker_type": tracker_type,
            "device": device,
            "ground_truth_path": ground_truth_path,
            "frames_processed": frames_processed,
            "stream_duration_sec": round(stream_duration_sec, 4),
            "elapsed_wall_sec": round(elapsed_wall_sec, 4),
            "avg_fps": avg_fps,
            "mean_frame_latency_ms": latency_summary["total_mean_ms"],
            "warmup_frames": warmup_frames,
            "warmup_frames_excluded": latency_summary["warmup_frames_excluded"],
            "steady_frames_count": latency_summary["steady_frames_count"],
            "steady_avg_fps": latency_summary["steady_avg_fps"],
            "steady_mean_frame_latency_ms": latency_summary["steady_mean_ms"],
            "steady_p50_ms": latency_summary["steady_p50_ms"],
            "steady_p95_ms": latency_summary["steady_p95_ms"],
            "latency_ms": latency_summary,
            "mot_metrics": mot_metrics,
            "total_events": len(self._events),
            "event_counts_by_type": event_counts,
            "zones": zone_summaries,
            "proximity_rules": proximity_summary or {},
            "dwell_records": [rec.model_dump(mode="json") for rec in dwell_records],
            "artifacts": dict(self._artifacts),
        }

        if self._config.write_summary_json:
            summary_path = self._output_dir / "summary.json"
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return summary
