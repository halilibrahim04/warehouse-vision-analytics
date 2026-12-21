"""Unit tests for AI City (MTMC_Tracking_2026) JSON, calibration JSON, and MOT TXT loaders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from warehouse_vision.evaluation.ground_truth import (
    load_aicity_ground_truth,
    load_camera_calibration,
    load_ground_truth,
    load_mot_txt,
    resolve_camera_id,
)


def _write_aicity_gt(tmp_path: Path) -> Path:
    payload = {
        "0": [
            {
                "object type": "PalletTruck",
                "object id": 2833,
                "3d location": [-14.6, -51.4, 0.97],
                "3d bounding box scale": [0.82, 1.88, 1.96],
                "3d bounding box rotation": [0.0, 0.0, 2.17],
                "2d bounding box visible": {
                    "Camera_0000": [100, 100, 220, 260],
                    "Camera_0003": [344, 173, 443, 324],
                },
            },
            {
                "object type": "Person",
                "object id": 101,
                "2d bounding box visible": {
                    "Camera_0000": [300, 120, 360, 280],
                    "Camera_0005": [932, 174, 957, 261],
                },
            },
            {
                # Tiny box (8x1 = 8 px^2) matching real Warehouse_020 edge case
                "object type": "PERSON",
                "object id": 102,
                "2d bounding box visible": {
                    "Camera_0000": [1896, 81, 1904, 82],
                },
            },
            {
                # Malformed inverted box (x2 <= x1)
                "object type": "person",
                "object id": 103,
                "2d bounding box visible": {
                    "Camera_0000": [500, 100, 500, 200],
                },
            },
        ],
        "1": [
            {
                "object type": "Person",
                "object id": 101,
                "2d bounding box visible": {
                    "Camera_0000": [310, 122, 370, 282],
                },
            },
            {
                # Visible only on a different camera
                "object type": "Person",
                "object id": 205,
                "2d bounding box visible": {
                    "Camera_0001": [50, 50, 120, 220],
                },
            },
        ],
    }
    gt_file = tmp_path / "ground_truth.json"
    gt_file.write_text(json.dumps(payload), encoding="utf-8")
    return gt_file


class TestAICityGroundTruthLoader:
    def test_camera_class_area_and_malformed_box_filtering(self, tmp_path: Path) -> None:
        gt_file = _write_aicity_gt(tmp_path)

        gt = load_aicity_ground_truth(
            gt_file,
            source_uri="/content/video_cache/Warehouse_020/Camera_0000.mp4",
            gt_class_mapping={"Person": "person"},
            ignore_unmapped_gt_classes=True,
            min_box_area_px=100.0,
        )

        assert gt.source_format == "aicity_json"
        assert gt.camera_id == "Camera_0000"
        assert sorted(gt.frames.keys()) == [0, 1]
        assert len(gt.frames[0]) == 1
        assert len(gt.frames[1]) == 1

        box0 = gt.frames[0][0]
        assert box0.frame_index == 0
        assert box0.track_id == 101
        assert box0.class_name == "person"
        assert box0.bbox_xyxy == (300.0, 120.0, 360.0, 280.0)

        assert gt.stats["kept_boxes"] == 2
        assert gt.stats["skipped_unmapped_class"] == 1  # PalletTruck ignored
        assert gt.stats["skipped_small_box"] == 1  # 8x1 px box skipped
        assert gt.stats["skipped_invalid_bbox"] == 1  # x2 <= x1 skipped
        assert gt.stats["skipped_other_camera"] == 1  # Camera_0001 skipped

    def test_keep_unmapped_classes_when_ignore_flag_false(self, tmp_path: Path) -> None:
        gt_file = _write_aicity_gt(tmp_path)

        gt = load_aicity_ground_truth(
            gt_file,
            camera_id="Camera_0000",
            gt_class_mapping={"Person": "person"},
            ignore_unmapped_gt_classes=False,
            min_box_area_px=0.0,
        )
        frame0_classes = {b.track_id: b.class_name for b in gt.frames[0]}
        assert frame0_classes == {
            2833: "pallettruck",
            101: "person",
            102: "person",
        }

    def test_resolve_camera_id_precedence(self) -> None:
        assert resolve_camera_id("Camera_0002", "Camera_0000.mp4") == "Camera_0002"
        assert resolve_camera_id(None, "/data/videos/Camera_0001.mp4") == "Camera_0001"
        assert resolve_camera_id(None, None) is None


class TestMOTTextAndCalibrationLoaders:
    def test_load_mot_txt_converts_one_based_xywh_to_zero_based_xyxy(self, tmp_path: Path) -> None:
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text(
            "\n".join(
                [
                    "1,10,100,50,40,80,1,-1,-1,-1",
                    "2,10,105,52,40,80,1,-1,-1,-1",
                    "2,11,10,10,5,5,1,-1,-1,-1",  # area=25 < min_box_area_px=100
                    "2,12,20,20,30,30,0,-1,-1,-1",  # conf=0 ignored
                    "2,13,20,20,0,30,1,-1,-1,-1",  # degenerate w=0 ignored
                ]
            ),
            encoding="utf-8",
        )
        loaded = load_ground_truth(mot_file, min_box_area_px=100.0)
        assert loaded.source_format == "mot_txt"
        assert sorted(loaded.frames.keys()) == [0, 1]
        assert loaded.frames[0][0].bbox_xyxy == (100.0, 50.0, 140.0, 130.0)
        assert loaded.stats["kept_boxes"] == 2
        assert loaded.stats["skipped_small_box"] == 1
        assert loaded.stats["skipped_zero_conf"] == 1
        assert loaded.stats["skipped_invalid_bbox"] == 1

        direct = load_mot_txt(mot_file, min_box_area_px=0.0)
        assert direct.stats["kept_boxes"] == 3

    def test_load_camera_calibration_matrices(self, tmp_path: Path) -> None:
        cal_payload = {
            "calibrationType": "pinhole",
            "sensors": [
                {
                    "type": "camera",
                    "id": "Camera_0000",
                    "coordinates": {"x": 1.0, "y": 2.0, "z": 3.5},
                    "scaleFactor": 1.0,
                    "translationToGlobalCoordinates": [10.0, -5.0, 0.0],
                    "attributes": {"fps": 30},
                    "intrinsicMatrix": [
                        [1000.0, 0.0, 960.0],
                        [0.0, 1000.0, 540.0],
                        [0.0, 0.0, 1.0],
                    ],
                    "extrinsicMatrix": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    "cameraMatrix": [
                        [1000.0, 0.0, 960.0, 0.0],
                        [0.0, 1000.0, 540.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    "homography": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                }
            ],
        }
        cal_file = tmp_path / "calibration.json"
        cal_file.write_text(json.dumps(cal_payload), encoding="utf-8")

        cal = load_camera_calibration(cal_file, "Camera_0000")
        assert cal.camera_id == "Camera_0000"
        assert cal.sensor_type == "camera"
        assert cal.calibration_type == "pinhole"
        assert cal.homography is not None and cal.homography.shape == (3, 3)
        assert cal.camera_matrix is not None and cal.camera_matrix.shape == (3, 4)
        assert cal.intrinsic_matrix is not None and np.allclose(cal.intrinsic_matrix[0, 0], 1000.0)
        assert cal.translation_to_global == [10.0, -5.0, 0.0]
        assert cal.attributes == {"fps": 30}

        with pytest.raises(KeyError, match="Camera_9999"):
            load_camera_calibration(cal_file, "Camera_9999")
