"""Unit tests for core data contracts, YAML configuration loading, and CLI validation."""

from __future__ import annotations

import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from warehouse_vision.cli import app
from warehouse_vision.config.loader import (
    ConfigError,
    expand_env_vars,
    load_config,
    resolve_config_path,
    validate_config_dict,
)
from warehouse_vision.contracts.models import (
    AnchorPoint,
    CoordinateMode,
    Detection,
    DwellRecord,
    DwellState,
    EventType,
    FramePacket,
    Track,
    TrackerConfig,
    ZoneConfig,
    ZoneEvent,
    ZoneType,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


class TestDetectionAndTrackContracts:
    def test_detection_geometry_properties(self) -> None:
        det = Detection(
            bbox_xyxy=(10.0, 20.0, 50.0, 100.0),
            confidence=0.92,
            class_id=0,
            class_name="person",
            frame_index=5,
            timestamp_sec=0.5,
        )
        assert det.width == pytest.approx(40.0)
        assert det.height == pytest.approx(80.0)
        assert det.area == pytest.approx(3200.0)
        assert det.center == pytest.approx((30.0, 60.0))
        assert det.bottom_center == pytest.approx((30.0, 100.0))

    @pytest.mark.parametrize(
        "bad_bbox",
        [
            (50.0, 20.0, 50.0, 100.0),  # zero width
            (60.0, 20.0, 50.0, 100.0),  # inverted x
            (10.0, 100.0, 50.0, 100.0),  # zero height
            (10.0, 120.0, 50.0, 100.0),  # inverted y
            (float("nan"), 0.0, 10.0, 10.0),
        ],
    )
    def test_detection_rejects_invalid_bbox(
        self, bad_bbox: tuple[float, float, float, float]
    ) -> None:
        with pytest.raises(ValidationError):
            Detection(
                bbox_xyxy=bad_bbox,
                confidence=0.8,
                class_id=0,
                class_name="person",
                frame_index=0,
                timestamp_sec=0.0,
            )

    def test_detection_rejects_out_of_range_confidence_and_blank_class(self) -> None:
        with pytest.raises(ValidationError):
            Detection(
                bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
                confidence=1.2,
                class_id=0,
                class_name="person",
                frame_index=0,
                timestamp_sec=0.0,
            )
        with pytest.raises(ValidationError):
            Detection(
                bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
                confidence=0.5,
                class_id=0,
                class_name="   ",
                frame_index=0,
                timestamp_sec=0.0,
            )

    def test_track_immutability_and_defaults(self) -> None:
        track = Track(
            track_id=7,
            bbox_xyxy=(100.0, 50.0, 140.0, 150.0),
            confidence=0.85,
            class_id=0,
            class_name="person",
            frame_index=12,
            timestamp_sec=1.2,
            velocity_xy=(2.5, -1.0),
        )
        assert track.age_frames == 1
        assert track.hits == 1
        assert track.time_since_update == 0
        assert track.is_confirmed is True
        assert track.bottom_center == pytest.approx((120.0, 150.0))

        with pytest.raises(ValidationError):
            track.track_id = 9  # type: ignore[misc]


class TestZoneConfigContract:
    def test_valid_normalized_polygon_and_counting_line(self) -> None:
        zone = ZoneConfig(
            zone_id="z_safe",
            name="Restricted Zone",
            zone_type=ZoneType.RESTRICTED_SAFETY,
            polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)],
            coordinate_mode=CoordinateMode.NORMALIZED,
            target_classes=["person", "forklift"],
            anchor_point=AnchorPoint.BOTTOM_CENTER,
            min_dwell_sec=2.0,
            grace_period_sec=0.5,
            color_bgr=(0, 0, 255),
        )
        assert zone.enabled is True
        assert len(zone.polygon) == 4

        line = ZoneConfig(
            zone_id="z_line",
            name="Door Gate",
            zone_type=ZoneType.COUNTING_LINE,
            polygon=[(0.2, 0.5), (0.8, 0.5)],
            counting_direction=(0.0, 1.0),
        )
        assert line.zone_type == ZoneType.COUNTING_LINE

    def test_polygon_requires_at_least_three_vertices(self) -> None:
        with pytest.raises(ValidationError, match="at least 3 vertices"):
            ZoneConfig(
                zone_id="bad_poly",
                name="Too Few Points",
                zone_type=ZoneType.DWELL_ZONE,
                polygon=[(0.1, 0.1), (0.5, 0.5)],
            )

    def test_counting_line_requires_two_distinct_points(self) -> None:
        with pytest.raises(ValidationError, match="exactly 2 points"):
            ZoneConfig(
                zone_id="bad_line_3",
                name="Three Points Line",
                zone_type=ZoneType.COUNTING_LINE,
                polygon=[(0.1, 0.1), (0.5, 0.5), (0.8, 0.8)],
            )
        with pytest.raises(ValidationError, match="distinct"):
            ZoneConfig(
                zone_id="bad_line_same",
                name="Zero Length Line",
                zone_type=ZoneType.COUNTING_LINE,
                polygon=[(0.5, 0.5), (0.5, 0.5)],
            )

    def test_normalized_and_pixel_bounds_validation(self) -> None:
        with pytest.raises(ValidationError, match=r"\[0.0, 1.0\]"):
            ZoneConfig(
                zone_id="out_of_norm",
                name="Out of Normalized Bounds",
                zone_type=ZoneType.DWELL_ZONE,
                coordinate_mode=CoordinateMode.NORMALIZED,
                polygon=[(0.1, 0.1), (1.2, 0.1), (0.5, 0.5)],
            )
        with pytest.raises(ValidationError, match="non-negative"):
            ZoneConfig(
                zone_id="neg_pixel",
                name="Negative Pixel",
                zone_type=ZoneType.DWELL_ZONE,
                coordinate_mode=CoordinateMode.PIXEL,
                polygon=[(-5.0, 10.0), (100.0, 10.0), (100.0, 100.0)],
            )

    def test_invalid_color_and_zero_direction_rejected(self) -> None:
        with pytest.raises(ValidationError, match="color_bgr"):
            ZoneConfig(
                zone_id="bad_color",
                name="Bad Color",
                zone_type=ZoneType.DWELL_ZONE,
                polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)],
                color_bgr=(0, 300, 0),
            )
        with pytest.raises(ValidationError, match="non-zero vector"):
            ZoneConfig(
                zone_id="zero_dir",
                name="Zero Direction",
                zone_type=ZoneType.COUNTING_LINE,
                polygon=[(0.1, 0.5), (0.9, 0.5)],
                counting_direction=(0.0, 0.0),
            )


class TestEventDwellAndFrameContracts:
    def test_zone_event_json_roundtrip(self) -> None:
        now = datetime.now(UTC)
        event = ZoneEvent(
            event_id="evt-001",
            event_type=EventType.SAFETY_VIOLATION,
            camera_id="cam_01",
            zone_id="safety_forklift_lane",
            zone_type=ZoneType.RESTRICTED_SAFETY,
            track_id=42,
            class_name="person",
            frame_index=100,
            timestamp_sec=10.0,
            wall_time_utc=now,
            dwell_sec=2.1,
            anchor_xy=(320.0, 480.0),
            confidence=0.91,
            metadata={"grace_recoveries": 1},
        )
        raw_json = event.model_dump_json()
        restored = ZoneEvent.model_validate_json(raw_json)
        assert restored == event

    def test_dwell_record_timeline_validation(self) -> None:
        valid = DwellRecord(
            session_id="cam01-z1-t3-s1",
            camera_id="cam_01",
            zone_id="z1",
            track_id=3,
            class_name="person",
            state=DwellState.EXITED,
            entry_frame=10,
            entry_time_sec=1.0,
            last_seen_frame=40,
            last_seen_time_sec=4.0,
            exit_frame=40,
            exit_time_sec=4.0,
            active_dwell_sec=2.8,
            total_dwell_sec=3.0,
            grace_recovery_count=1,
            violation_triggered=True,
            violation_time_sec=2.5,
        )
        assert valid.total_dwell_sec == pytest.approx(3.0)

        # EXITED requires exit_frame and exit_time_sec
        with pytest.raises(ValidationError, match="EXITED"):
            DwellRecord(
                session_id="s2",
                camera_id="cam_01",
                zone_id="z1",
                track_id=3,
                class_name="person",
                state=DwellState.EXITED,
                entry_frame=10,
                entry_time_sec=1.0,
                last_seen_frame=20,
                last_seen_time_sec=2.0,
                active_dwell_sec=1.0,
                total_dwell_sec=1.0,
            )

        # last_seen_time_sec < entry_time_sec rejected
        with pytest.raises(ValidationError, match="last_seen_time_sec"):
            DwellRecord(
                session_id="s3",
                camera_id="cam_01",
                zone_id="z1",
                track_id=3,
                class_name="person",
                state=DwellState.ACTIVE,
                entry_frame=10,
                entry_time_sec=5.0,
                last_seen_frame=12,
                last_seen_time_sec=4.5,
                active_dwell_sec=0.0,
                total_dwell_sec=0.0,
            )

    def test_tracker_threshold_ordering_and_frame_packet(self) -> None:
        with pytest.raises(ValidationError, match="track_low_thresh"):
            TrackerConfig(track_high_thresh=0.3, track_low_thresh=0.5)

        pkt = FramePacket(
            camera_id="cam_01",
            frame_index=0,
            timestamp_sec=0.0,
            width=1280,
            height=720,
        )
        assert pkt.image is None


class TestConfigLoaderAndSamples:
    @pytest.mark.parametrize(
        "yaml_name",
        [
            "synthetic_demo.yaml",
            "default_warehouse.yaml",
            "safety_factory.yaml",
            "retail_dwell.yaml",
            "warehouse_020.yaml",
            "warehouse_026.yaml",
            "warehouse_020_3class.yaml",
            "warehouse_026_3class.yaml",
        ],
    )
    def test_all_sample_yaml_configs_load_cleanly(self, yaml_name: str) -> None:
        cfg = load_config(CONFIGS_DIR / yaml_name)
        assert cfg.camera_id
        assert len(cfg.zones) >= 2
        assert cfg.output.output_dir

    def test_env_var_expansion_and_defaults(self) -> None:
        env = {"DATA_ROOT": "/content/drive/MyDrive/aicity"}
        expanded = expand_env_vars(
            {
                "video": "${DATA_ROOT}/seq01.mp4",
                "output": "${OUTPUT_ROOT:-outputs}/run1",
            },
            env=env,
        )
        assert expanded["video"] == "/content/drive/MyDrive/aicity/seq01.mp4"
        assert expanded["output"] == "outputs/run1"

        with pytest.raises(ConfigError, match="MISSING_VAR"):
            expand_env_vars("${MISSING_VAR}/clip.mp4", env={})

    def test_resolve_config_path_behavior(self, tmp_path: Path) -> None:
        resolved = resolve_config_path("outputs/run1", base_dir=tmp_path)
        assert resolved == (tmp_path / "outputs" / "run1").resolve()

        absolute_target = tmp_path / "already_abs.mp4"
        assert resolve_config_path(absolute_target, base_dir=tmp_path) == absolute_target

    def test_duplicate_zone_ids_rejected(self) -> None:
        payload = {
            "camera_id": "cam_dup",
            "source": {"source_type": "synthetic", "uri": "demo"},
            "zones": [
                {
                    "zone_id": "dup_zone",
                    "name": "Zone A",
                    "zone_type": "dwell_zone",
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                },
                {
                    "zone_id": "dup_zone",
                    "name": "Zone B",
                    "zone_type": "restricted_safety",
                    "polygon": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]],
                },
            ],
        }
        with pytest.raises(ConfigError, match="Duplicate zone_id"):
            validate_config_dict(payload)

    def test_missing_or_malformed_yaml_raises_config_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "nonexistent.yaml")

        bad_yaml = tmp_path / "broken.yaml"
        bad_yaml.write_text("camera_id: [unclosed", encoding="utf-8")
        with pytest.raises(ConfigError, match="Failed to parse YAML"):
            load_config(bad_yaml)

        list_yaml = tmp_path / "list.yaml"
        list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="YAML mapping"):
            load_config(list_yaml)


class TestCliConfigValidation:
    def test_cli_validate_config_success_and_failure(self, tmp_path: Path) -> None:
        runner = CliRunner()
        ok = runner.invoke(
            app,
            ["validate-config", "--config", str(CONFIGS_DIR / "synthetic_demo.yaml")],
        )
        assert ok.exit_code == 0
        assert "Valid config: camera_id='cam_synthetic_01'" in ok.stdout

        missing = runner.invoke(
            app,
            ["validate-config", "--config", str(tmp_path / "missing.yaml")],
        )
        assert missing.exit_code == 1


class TestPackagingAndColabCompatibility:
    def test_vision_extra_preserves_colab_cuda_torch(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        vision_deps: list[str] = pyproject["project"]["optional-dependencies"]["vision"]
        lowered = [dep.lower() for dep in vision_deps]

        assert any(dep.startswith("ultralytics") for dep in lowered)
        assert "boxmot>=26.0,<27.0" in lowered
        assert not any(dep.startswith("torch") for dep in lowered)

    def test_colab_notebook_uses_vision_extra_without_overwriting_torch(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "colab_runner.ipynb"
        notebook = json.loads(nb_path.read_text(encoding="utf-8"))
        code_text = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        assert ".[vision]" in code_text
        assert "only-if-needed" in code_text
        assert "torch.cuda.is_available()" in code_text
        assert "configs/default_warehouse.yaml" in code_text
        assert "PASS_GROUND_TRUTH = True" in code_text
        assert "--camera-id" in code_text
        assert "metrics.json" in code_text
        assert "run.log" in code_text
        assert "[-35:]" in code_text
        assert "warehouse_ablation.yaml" in code_text
        assert "benchmark_report.md" in code_text
        assert "WEIGHTS_ROOT" in code_text

    def test_colab_train_notebook_and_3class_benchmark_valid(self) -> None:
        from warehouse_vision.evaluation.benchmark import load_sweep_config

        sweep = load_sweep_config(
            REPO_ROOT / "configs" / "benchmarks" / "warehouse_3class_eval.yaml"
        )
        assert len(sweep.resolved_experiments()) == 4
        assert {exp.imgsz for exp in sweep.resolved_experiments()} == {960, 1280}
        for scene in sweep.scenes:
            assert scene.cameras == ["Camera_0000.mp4", "Camera_0001.mp4", "Camera_0002.mp4"]

        train_nb = json.loads(
            (REPO_ROOT / "notebooks" / "colab_train.ipynb").read_text(encoding="utf-8")
        )
        train_code = "\n".join(
            "".join(cell.get("source", []))
            for cell in train_nb["cells"]
            if cell.get("cell_type") == "code"
        )
        assert ".[vision]" in train_code
        assert "only-if-needed" in train_code
        assert "torch.cuda.is_available()" in train_code
        assert "prepare-dataset" in train_code
        assert "/content/datasets/warehouse_3class" in train_code
        assert "best.pt" in train_code
        assert "warehouse_3class_best.pt" in train_code
        assert "PYTHONUNBUFFERED" in train_code
        assert "PROGRESS_LOG_INTERVAL_SEC = 60" in train_code
        assert "stream_subprocess_output" in train_code
        assert "sync_final_artifacts" in train_code
        assert "Drive" in train_code
        assert "F5" in train_code
        assert 'TRAIN_PROFILE = "calibration_1280_nomosaic"' in train_code
        assert "configs/training/warehouse_3class_calibration.yaml" in train_code
        assert "yolo11m.pt" in train_code
        assert 'DATASET_TAR_PATH = DRIVE_ROOT / "datasets" / "warehouse_3class_13k.tar"' in (
            train_code
        )
        assert "USE_DATASET_CACHE_TAR = True" in train_code
        assert "FORCE_REBUILD_DATASET = False" in train_code
        assert 'RESUME_RUN_TAG = ""' in train_code
        assert "PREP_ONLY = False" in train_code
        assert 'RAW_DATA_ROOT = "/content/raw_aicity"' in train_code
        assert "CLEANUP_RAW_AFTER_PREP = True" in train_code
        assert "MIN_BOX_AREA_PX = 256.0" in train_code
        assert "DO_DOWNLOAD = True" in train_code
        assert "download_selected_aicity_scenes" in train_code
        assert "pack_dataset_tar" in train_code
        assert "extract_dataset_tar" in train_code
        assert "prepare_resume_workspace" in train_code
        assert "cleanup_raw_download_dir" in train_code
        assert "FRAME_STRIDE = 60" in train_code
        assert "MAX_FRAMES_PER_VIDEO = 150" in train_code
        assert "BACKUP_PRE_CALIB_BEST = True" in train_code
        assert "--raw-root" in train_code
        assert "--min-box-area-px" in train_code
        assert "--checkpoint-sync-dir" in train_code
        assert "--resume" in train_code
        assert "--base-model" in train_code
        assert "--run-name" in train_code
        assert "--patience" in train_code
        assert "--imgsz" in train_code
        assert "--batch" in train_code
        assert "--cache" in train_code
        assert "--workers" in train_code
        assert "--optimizer" in train_code
        assert "--lr0" in train_code
        assert "--lrf" in train_code
        assert "--warmup-epochs" in train_code
        assert "--scale" in train_code
        assert "--mosaic" in train_code
        assert "--mixup" in train_code
        assert "--close-mosaic" in train_code
        assert "--export-onnx" in train_code
        assert 'CACHE = "false"' in train_code
        assert "WORKERS = 8" in train_code
