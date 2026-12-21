"""Unit tests for AI City -> YOLO 3-class dataset builder and YOLO fine-tuning workflow."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from src.cli.prepare_dataset import prepare_dataset_app
from src.cli.train import train_app
from typer.testing import CliRunner

from warehouse_vision.cli import app
from warehouse_vision.training.dataset_builder import (
    CLASS_NAMES,
    DatasetBuildConfig,
    build_yolo_dataset,
    clip_and_normalize_xyxy_to_xywh,
    load_dataset_build_config,
)
from warehouse_vision.training.finetune import load_training_config, run_finetune

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONFIG_YAML = REPO_ROOT / "configs" / "training" / "warehouse_3class.yaml"


class TestDatasetBuilder:
    def test_clip_and_normalize_xyxy_to_xywh(self) -> None:
        # Exact centered box inside 1000x500 frame
        norm = clip_and_normalize_xyxy_to_xywh((200.0, 100.0, 400.0, 300.0), 1000, 500)
        assert norm == pytest.approx((0.3, 0.4, 0.2, 0.4))

        # Partially out-of-frame box clipped to [0, 0, 100, 200] inside 1000x500
        clipped = clip_and_normalize_xyxy_to_xywh((-50.0, -25.0, 100.0, 200.0), 1000, 500)
        assert clipped == pytest.approx((0.05, 0.2, 0.1, 0.4))

        # Tiny box below min_box_area_px rejected
        assert (
            clip_and_normalize_xyxy_to_xywh(
                (10.0, 10.0, 20.0, 20.0), 1000, 500, min_box_area_px=200
            )
            is None
        )
        # Inverted / out-of-frame box rejected
        assert clip_and_normalize_xyxy_to_xywh((200.0, 10.0, 100.0, 50.0), 1000, 500) is None
        assert clip_and_normalize_xyxy_to_xywh((1100.0, 10.0, 1200.0, 50.0), 1000, 500) is None

    def test_scene_level_split_blocks_data_leakage(self) -> None:
        with pytest.raises(ValidationError, match="Data leakage"):
            DatasetBuildConfig(
                train_scenes=["MTMC_Tracking_2026/train/Warehouse_001", "val/Warehouse_020"],
                val_scenes=["MTMC_Tracking_2026/val/Warehouse_020"],
            )

    def test_build_yolo_dataset_end_to_end_with_mock_frames(self, tmp_path: Path) -> None:
        data_root = tmp_path / "aicity"
        for scene_rel, cam_name, gt_dict in [
            (
                "train/Warehouse_001",
                "Camera_0000.mp4",
                {
                    "0": [
                        {
                            "object type": "Person",
                            "object id": 1,
                            "2d bounding box visible": {"Camera_0000": [100, 50, 200, 250]},
                        },
                        {
                            "object type": "Forklift",
                            "object id": 2,
                            "2d bounding box visible": {"Camera_0000": [-10, 100, 190, 300]},
                        },
                        {
                            "object type": "PalletTruck",
                            "object id": 3,
                            "2d bounding box visible": {"Camera_0000": [400, 200, 520, 320]},
                        },
                        {
                            # Ignored unmapped robot class
                            "object type": "NovaCarter",
                            "object id": 4,
                            "2d bounding box visible": {"Camera_0000": [300, 100, 380, 220]},
                        },
                        {
                            # Tiny box (< 400 px^2) skipped
                            "object type": "Person",
                            "object id": 5,
                            "2d bounding box visible": {"Camera_0000": [10, 10, 20, 20]},
                        },
                    ],
                    # Frames 2, 4, 6 are empty -> max_empty_ratio=0.05 should skip them
                    "2": [],
                    "4": [],
                    "6": [],
                },
            ),
            (
                "val/Warehouse_020",
                "Camera_0001.mp4",
                {
                    "0": [
                        {
                            "object type": "PERSON",
                            "object id": 9,
                            "2d bounding box visible": {"Camera_0001": [50, 50, 150, 250]},
                        }
                    ]
                },
            ),
        ]:
            scene_dir = data_root / scene_rel
            (scene_dir / "videos").mkdir(parents=True, exist_ok=True)
            (scene_dir / "videos" / cam_name).write_bytes(b"fake")
            (scene_dir / "ground_truth.json").write_text(json.dumps(gt_dict), encoding="utf-8")

        def _fake_iter(
            _video: Path, stride: int, _max_f: int | None
        ) -> Iterator[tuple[int, np.ndarray]]:
            canvas = np.zeros((400, 800, 3), dtype=np.uint8)
            for idx in range(0, 8, stride):
                yield (idx, canvas)

        saved_images: list[Path] = []

        def _fake_save(path: Path, _frame: np.ndarray, _quality: int) -> None:
            path.write_bytes(b"jpg")
            saved_images.append(path)

        out_dir = tmp_path / "yolo_out"
        cfg = DatasetBuildConfig(
            data_root=str(data_root),
            output_dir=str(out_dir),
            train_scenes=["train/Warehouse_001"],
            val_scenes=["val/Warehouse_020"],
            frame_stride=2,
            min_box_area_px=400.0,
            max_empty_ratio=0.05,
        )
        result = build_yolo_dataset(cfg, frame_iterator_fn=_fake_iter, image_saver_fn=_fake_save)

        assert result.dataset_yaml_path.is_file()
        assert result.stats_json_path.is_file()

        ds_yaml = yaml.safe_load(result.dataset_yaml_path.read_text(encoding="utf-8"))
        assert ds_yaml["nc"] == 3
        assert ds_yaml["names"] == CLASS_NAMES

        train_stats = result.stats["splits"]["train"]
        assert train_stats["total_images"] == 1
        assert train_stats["positive_images"] == 1
        assert train_stats["empty_images"] == 0
        assert train_stats["skipped_empty_images"] == 3
        assert train_stats["skipped_boxes"] == 1
        assert train_stats["class_instances"] == {"person": 1, "forklift": 1, "pallet_truck": 1}

        val_stats = result.stats["splits"]["val"]
        assert val_stats["total_images"] == 1
        assert val_stats["class_instances"] == {"person": 1, "forklift": 0, "pallet_truck": 0}

        label_file = out_dir / "labels" / "train" / "Warehouse_001_Camera_0000_f000000.txt"
        lines = label_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        cls_ids = [int(line.split()[0]) for line in lines]
        assert cls_ids == [0, 1, 2]
        for line in lines:
            parts = [float(p) for p in line.split()[1:]]
            assert all(0.0 <= v <= 1.0 for v in parts)


class TestTrainingConfigAndRunner:
    def test_repo_warehouse_3class_training_yaml_validates(self) -> None:
        ds_cfg = load_dataset_build_config(TRAIN_CONFIG_YAML)
        assert [Path(s).name for s in ds_cfg.train_scenes] == ["Warehouse_000", "Warehouse_001"]
        assert [Path(s).name for s in ds_cfg.val_scenes] == ["Warehouse_020", "Warehouse_021"]
        assert ds_cfg.frame_stride == 30
        assert ds_cfg.min_box_area_px == 400.0
        assert ds_cfg.max_empty_ratio == 0.05

        tr_cfg = load_training_config(TRAIN_CONFIG_YAML)
        assert tr_cfg.base_model == "yolo11s.pt"
        assert tr_cfg.imgsz == 960
        assert tr_cfg.amp is True
        assert tr_cfg.batch == 8
        assert tr_cfg.hsv_v >= 0.4

    def test_run_finetune_lazy_import_and_mocked_export(self, tmp_path: Path) -> None:
        assert "ultralytics" not in sys.modules
        ds_yaml = tmp_path / "dataset.yaml"
        ds_yaml.write_text("path: .\ntrain: images/train\nval: images/val\n", encoding="utf-8")

        tr_cfg = load_training_config(TRAIN_CONFIG_YAML)
        with pytest.raises(ImportError, match=r"\.\[vision\]"):
            run_finetune(
                tr_cfg,
                dataset_yaml_override=ds_yaml,
                output_dir_override=tmp_path / "fail_no_ultralytics",
                device_override="cpu",
            )

        class _FakeBoxMetrics:
            map50 = 0.84
            map = 0.62
            mp = 0.88
            mr = 0.79
            p = np.asarray([0.90, 0.86, 0.88])
            r = np.asarray([0.82, 0.77, 0.78])
            ap50 = np.asarray([0.86, 0.83, 0.83])
            ap = np.asarray([0.64, 0.61, 0.61])

        class _FakeTrainResults:
            def __init__(self, save_dir: Path) -> None:
                self.save_dir = save_dir
                self.box = _FakeBoxMetrics()
                self.names = CLASS_NAMES
                self.results_dict = {
                    "metrics/mAP50(B)": 0.84,
                    "metrics/mAP50-95(B)": 0.62,
                    "metrics/precision(B)": 0.88,
                    "metrics/recall(B)": 0.79,
                }

        captured_train_kwargs: dict[str, Any] = {}

        class _FakeYOLO:
            def train(self, **kwargs: Any) -> _FakeTrainResults:
                captured_train_kwargs.update(kwargs)
                run_dir = Path(kwargs["project"]) / kwargs["name"]
                (run_dir / "weights").mkdir(parents=True, exist_ok=True)
                (run_dir / "weights" / "best.pt").write_bytes(b"weights")
                return _FakeTrainResults(run_dir)

            def export(self, **_kwargs: Any) -> str:
                onnx_file = tmp_path / "exported.onnx"
                onnx_file.write_bytes(b"onnx")
                return str(onnx_file)

        out_dir = tmp_path / "train_out"
        result = run_finetune(
            tr_cfg,
            dataset_yaml_override=ds_yaml,
            output_dir_override=out_dir,
            device_override="cpu",
            epochs_override=3,
            batch_override="auto",
            export_onnx_override=True,
            model_loader=lambda _w: _FakeYOLO(),
        )

        assert captured_train_kwargs["epochs"] == 3
        assert captured_train_kwargs["batch"] == -1
        assert captured_train_kwargs["amp"] is True
        assert result.best_weights_path == out_dir / "best.pt"
        assert result.best_weights_path.is_file()
        assert result.onnx_path == out_dir / "best.onnx"
        assert result.onnx_path.is_file()
        assert result.summary_json_path.is_file()

        summary = json.loads(result.summary_json_path.read_text(encoding="utf-8"))
        assert summary["metrics"]["mAP50"] == pytest.approx(0.84)
        assert summary["metrics"]["mAP50_95"] == pytest.approx(0.62)
        assert set(summary["metrics"]["per_class"].keys()) == {"person", "forklift", "pallet_truck"}

    def test_prepare_dataset_and_train_cli_error_handling(self, tmp_path: Path) -> None:
        runner = CliRunner()
        missing = tmp_path / "missing.yaml"
        assert runner.invoke(app, ["prepare-dataset", "--config", str(missing)]).exit_code == 1
        assert runner.invoke(prepare_dataset_app, ["--config", str(missing)]).exit_code == 1
        assert runner.invoke(app, ["train", "--config", str(missing)]).exit_code == 1
        assert runner.invoke(train_app, ["--config", str(missing)]).exit_code == 1
