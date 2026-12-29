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

from warehouse_vision.cli import app, execute_prepare_dataset, execute_train
from warehouse_vision.training.dataset_builder import (
    CLASS_NAMES,
    DatasetBuildConfig,
    build_yolo_dataset,
    clip_and_normalize_xyxy_to_xywh,
    load_dataset_build_config,
)
from warehouse_vision.training.finetune import (
    FINAL_REPORT_ARTIFACTS,
    TrainingConfig,
    collect_diagnostic_artifacts,
    load_training_config,
    parse_batch_value,
    parse_cache_value,
    run_finetune,
    sync_final_artifacts,
)
from warehouse_vision.training.scene_download import (
    cleanup_raw_download_dir,
    download_selected_aicity_scenes,
    ensure_val_scene_symlink,
    extract_dataset_tar,
    pack_dataset_tar,
    prepare_resume_workspace,
    select_diverse_cameras_from_gt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONFIG_YAML = REPO_ROOT / "configs" / "training" / "warehouse_3class.yaml"
CALIB_CONFIG_YAML = REPO_ROOT / "configs" / "training" / "warehouse_3class_calibration.yaml"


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
        assert result.stats["missing_train_classes"] == []

    def test_missing_train_class_warns_and_raises_by_default(self, tmp_path: Path) -> None:
        data_root = tmp_path / "aicity_missing"
        for scene_rel, cam_name, gt_dict in [
            (
                "train/Warehouse_000",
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
                            "2d bounding box visible": {"Camera_0000": [220, 100, 380, 300]},
                        },
                        # Deliberately NO PalletTruck in train split
                    ]
                },
            ),
            (
                "val/Warehouse_020",
                "Camera_0000.mp4",
                {
                    "0": [
                        {
                            "object type": "PalletTruck",
                            "object id": 3,
                            "2d bounding box visible": {"Camera_0000": [300, 150, 450, 300]},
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
            _video: Path, _stride: int, _max_f: int | None
        ) -> Iterator[tuple[int, np.ndarray]]:
            yield (0, np.zeros((400, 800, 3), dtype=np.uint8))

        def _fake_save(path: Path, _frame: np.ndarray, _quality: int) -> None:
            path.write_bytes(b"jpg")

        strict_out = tmp_path / "strict_out"
        strict_cfg = DatasetBuildConfig(
            data_root=str(data_root),
            output_dir=str(strict_out),
            train_scenes=["train/Warehouse_000"],
            val_scenes=["val/Warehouse_020"],
            frame_stride=1,
        )
        assert strict_cfg.require_all_classes_in_train is True

        with (
            pytest.warns(UserWarning, match="pallet_truck"),
            pytest.raises(ValueError, match="pallet_truck"),
        ):
            build_yolo_dataset(
                strict_cfg,
                frame_iterator_fn=_fake_iter,
                image_saver_fn=_fake_save,
            )

        # Stats file should still be written for post-mortem diagnosis.
        strict_stats = json.loads((strict_out / "dataset_stats.json").read_text(encoding="utf-8"))
        assert strict_stats["missing_train_classes"] == ["pallet_truck"]
        assert strict_stats["splits"]["train"]["class_instances"]["pallet_truck"] == 0

        # When require_all_classes_in_train=False, emit warning but allow dataset build to finish.
        permissive_out = tmp_path / "permissive_out"
        permissive_cfg = strict_cfg.model_copy(
            update={
                "output_dir": str(permissive_out),
                "require_all_classes_in_train": False,
            }
        )
        with pytest.warns(UserWarning, match="pallet_truck"):
            result = build_yolo_dataset(
                permissive_cfg,
                frame_iterator_fn=_fake_iter,
                image_saver_fn=_fake_save,
            )
        assert result.dataset_yaml_path.is_file()
        assert result.stats["missing_train_classes"] == ["pallet_truck"]


class TestTrainingConfigAndRunner:
    def test_repo_warehouse_3class_training_yaml_validates(self) -> None:
        ds_cfg = load_dataset_build_config(TRAIN_CONFIG_YAML)
        train_names = [Path(s).name for s in ds_cfg.train_scenes]
        val_names = [Path(s).name for s in ds_cfg.val_scenes]
        assert train_names == [
            "Warehouse_000",
            "Warehouse_001",
            "Warehouse_002",
            "Warehouse_003",
            "Warehouse_004",
            "Warehouse_005",
            "Warehouse_006",
            "Warehouse_007",
            "Warehouse_017",
            "Warehouse_018",
            "Warehouse_019",
        ]
        assert val_names == ["Warehouse_020"]
        assert "Warehouse_021" not in train_names
        assert "Warehouse_021" not in val_names
        assert ds_cfg.frame_stride == 60
        assert ds_cfg.max_frames_per_video == 150
        assert ds_cfg.max_cameras_per_scene is None
        assert ds_cfg.min_box_area_px == pytest.approx(256.0)
        assert DatasetBuildConfig(train_scenes=["a"], val_scenes=["b"]).min_box_area_px == (
            pytest.approx(256.0)
        )
        assert ds_cfg.max_empty_ratio == 0.05
        assert ds_cfg.require_all_classes_in_train is True

        tr_cfg = load_training_config(TRAIN_CONFIG_YAML)
        assert tr_cfg.base_model == "yolo11m.pt"
        assert tr_cfg.run_name == "yolo11m_warehouse_3class"
        assert tr_cfg.epochs == 60
        assert tr_cfg.patience == 25
        assert tr_cfg.close_mosaic == 10
        assert tr_cfg.imgsz == 1280
        assert tr_cfg.amp is True
        assert tr_cfg.batch == pytest.approx(0.80)
        assert tr_cfg.cache is False
        assert tr_cfg.workers == 8
        assert tr_cfg.hsv_h == pytest.approx(0.10)
        assert tr_cfg.hsv_s == pytest.approx(0.70)
        assert tr_cfg.hsv_v == pytest.approx(0.60)
        assert tr_cfg.scale == pytest.approx(0.60)
        assert tr_cfg.mixup == pytest.approx(0.05)

    def test_repo_calibration_yaml_matches_1280_nomosaic_profile(self) -> None:
        ds_cfg = load_dataset_build_config(CALIB_CONFIG_YAML)
        assert len(ds_cfg.train_scenes) == 11
        assert [Path(s).name for s in ds_cfg.val_scenes] == ["Warehouse_020"]
        assert "Warehouse_021" not in [Path(s).name for s in ds_cfg.train_scenes]

        tr_cfg = load_training_config(CALIB_CONFIG_YAML, env={"WEIGHTS_ROOT": "/drive/models"})
        assert tr_cfg.base_model == "/drive/models/warehouse_3class_best.pt"
        assert tr_cfg.run_name == "yolo11m_warehouse_3class_calibration"
        assert tr_cfg.epochs == 12
        assert tr_cfg.imgsz == 1280
        assert tr_cfg.patience == 0
        assert tr_cfg.optimizer == "SGD"
        assert tr_cfg.lr0 == pytest.approx(0.001)
        assert tr_cfg.lrf == pytest.approx(0.05)
        assert tr_cfg.warmup_epochs == pytest.approx(1.0)
        assert tr_cfg.mosaic == pytest.approx(0.0)
        assert tr_cfg.mixup == pytest.approx(0.0)
        assert tr_cfg.close_mosaic == 0
        assert tr_cfg.scale == pytest.approx(0.30)
        assert tr_cfg.hsv_h == pytest.approx(0.10)
        assert tr_cfg.hsv_s == pytest.approx(0.70)
        assert tr_cfg.hsv_v == pytest.approx(0.60)

    def test_calibration_overrides_and_auto_run_name_forward_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds_yaml = tmp_path / "dataset.yaml"
        ds_yaml.write_text("path: .\ntrain: images/train\nval: images/val\n", encoding="utf-8")
        tr_cfg = load_training_config(TRAIN_CONFIG_YAML)

        captured_kwargs: dict[str, Any] = {}

        class _FakeYOLO:
            def train(self, **kwargs: Any) -> Any:
                captured_kwargs.update(kwargs)
                run_dir = Path(kwargs["project"]) / kwargs["name"]
                (run_dir / "weights").mkdir(parents=True, exist_ok=True)
                (run_dir / "weights" / "best.pt").write_bytes(b"calib_best")
                return type(
                    "_Res",
                    (),
                    {"save_dir": run_dir, "results_dict": {"metrics/mAP50(B)": 0.86}},
                )()

        # 1. Auto-derived run_name updates yolo11m_warehouse_3class -> yolo11s_warehouse_3class.
        res_auto = run_finetune(
            tr_cfg,
            base_model_override="yolo11s.pt",
            dataset_yaml_override=ds_yaml,
            output_dir_override=tmp_path / "auto_name_out",
            device_override="cpu",
            epochs_override=12,
            patience_override=0,
            optimizer_override="SGD",
            lr0_override=0.001,
            lrf_override=0.05,
            warmup_epochs_override=1.0,
            scale_override=0.30,
            mosaic_override=0.0,
            mixup_override=0.0,
            close_mosaic_override=0,
            model_loader=lambda _w: _FakeYOLO(),
        )
        assert captured_kwargs["name"] == "yolo11s_warehouse_3class"
        assert captured_kwargs["epochs"] == 12
        assert captured_kwargs["patience"] == 0
        assert captured_kwargs["optimizer"] == "SGD"
        assert captured_kwargs["lr0"] == pytest.approx(0.001)
        assert captured_kwargs["lrf"] == pytest.approx(0.05)
        assert captured_kwargs["warmup_epochs"] == pytest.approx(1.0)
        assert captured_kwargs["scale"] == pytest.approx(0.30)
        assert captured_kwargs["mosaic"] == pytest.approx(0.0)
        assert captured_kwargs["mixup"] == pytest.approx(0.0)
        assert captured_kwargs["close_mosaic"] == 0
        assert res_auto.summary["run_name"] == "yolo11s_warehouse_3class"
        assert res_auto.summary["base_model"] == "yolo11s.pt"
        assert res_auto.summary["optimizer"] == "SGD"
        assert res_auto.summary["lr0"] == pytest.approx(0.001)
        assert res_auto.summary["lrf"] == pytest.approx(0.05)
        assert res_auto.summary["warmup_epochs"] == pytest.approx(1.0)
        assert res_auto.summary["augmentations"]["mosaic"] == pytest.approx(0.0)
        assert res_auto.summary["augmentations"]["mixup"] == pytest.approx(0.0)
        assert res_auto.summary["augmentations"]["close_mosaic"] == 0
        assert res_auto.summary["augmentations"]["scale"] == pytest.approx(0.30)

        # 2. Verify CLI parsing of all calibration flags on both `warehouse-vision train`
        #    and `src.cli.train`.
        cli_captured: dict[str, Any] = {}

        def _fake_exec_train(**kwargs: Any) -> Any:
            cli_captured.update(kwargs)
            return type(
                "_FakeTrainRes",
                (),
                {
                    "summary": {"metrics": {"mAP50": 0.86, "mAP50_95": 0.65}},
                    "best_weights_path": tmp_path / "best.pt",
                    "summary_json_path": tmp_path / "train_summary.json",
                },
            )()

        monkeypatch.setattr("warehouse_vision.cli.execute_train", _fake_exec_train)
        monkeypatch.setattr("src.cli.train.execute_train", _fake_exec_train)
        runner = CliRunner()
        calib_flags = [
            "--config",
            str(CALIB_CONFIG_YAML),
            "--run-name",
            "custom_calib_run",
            "--optimizer",
            "SGD",
            "--mosaic",
            "0.0",
            "--mixup",
            "0.0",
            "--close-mosaic",
            "0",
            "--lr0",
            "0.001",
            "--lrf",
            "0.05",
            "--scale",
            "0.3",
            "--warmup-epochs",
            "1.0",
            "--patience",
            "0",
            "--export-onnx",
        ]
        res_main = runner.invoke(app, ["train", *calib_flags])
        assert res_main.exit_code == 0, res_main.output
        assert cli_captured["run_name"] == "custom_calib_run"
        assert cli_captured["optimizer"] == "SGD"
        assert cli_captured["mosaic"] == pytest.approx(0.0)
        assert cli_captured["mixup"] == pytest.approx(0.0)
        assert cli_captured["close_mosaic"] == 0
        assert cli_captured["lr0"] == pytest.approx(0.001)
        assert cli_captured["lrf"] == pytest.approx(0.05)
        assert cli_captured["scale"] == pytest.approx(0.3)
        assert cli_captured["warmup_epochs"] == pytest.approx(1.0)
        assert cli_captured["patience"] == 0
        assert cli_captured["export_onnx"] is True

        cli_captured.clear()
        res_compat = runner.invoke(train_app, [*calib_flags[:-1], "--no-export-onnx"])
        assert res_compat.exit_code == 0, res_compat.output
        assert cli_captured["mosaic"] == pytest.approx(0.0)
        assert cli_captured["lr0"] == pytest.approx(0.001)
        assert cli_captured["lrf"] == pytest.approx(0.05)
        assert cli_captured["warmup_epochs"] == pytest.approx(1.0)
        assert cli_captured["export_onnx"] is False

    def test_resumed_metadata_all_diagnostic_plots_and_onnx_export(self, tmp_path: Path) -> None:
        base_cfg = load_training_config(TRAIN_CONFIG_YAML)
        assert base_cfg.base_model == "yolo11m.pt"
        assert base_cfg.run_name == "yolo11m_warehouse_3class"
        # Simulate resuming a YOLO11m checkpoint while passing a mismatched yolo11s config.
        tr_cfg = base_cfg.model_copy(
            update={"base_model": "yolo11s.pt", "run_name": "yolo11s_warehouse_3class"}
        )

        resumed_out = tmp_path / "resumed_out"
        sync_dir = tmp_path / "drive_sync"
        run_dir = resumed_out / "ultralytics_runs" / "yolo11m_warehouse_3class"
        (run_dir / "weights").mkdir(parents=True, exist_ok=True)
        last_ckpt = run_dir / "weights" / "last.pt"
        last_ckpt.write_bytes(b"last_ckpt_bytes")

        export_calls: list[dict[str, Any]] = []

        class _FakeInnerModel:
            yaml = {"yaml_file": "yolo11m.yaml", "scale": "m"}

        class _FakeTrainer:
            def __init__(self, save_dir: Path) -> None:
                self.save_dir = save_dir
                self.model = _FakeInnerModel()
                self.args = type(
                    "_Args",
                    (),
                    {
                        "model": str(last_ckpt),
                        "name": "yolo11m_warehouse_3class",
                        "epochs": 60,
                        "patience": 25,
                        "imgsz": 1280,
                        "batch": 8,
                        "lr0": 0.01,
                        "lrf": 0.01,
                        "warmup_epochs": 3.0,
                        "mosaic": 0.8,
                        "mixup": 0.05,
                        "close_mosaic": 10,
                    },
                )()

        class _FakeResumedYOLO:
            def __init__(self) -> None:
                self.ckpt = {
                    "train_args": {
                        "model": "yolo11m.pt",
                        "name": "yolo11m_warehouse_3class",
                        "imgsz": 1280,
                    }
                }
                self.trainer = _FakeTrainer(run_dir)
                self.model = _FakeInnerModel()

            def add_callback(self, _event: str, _fn: Any) -> None:
                return None

            def train(self, **kwargs: Any) -> Any:
                assert kwargs == {"resume": True}
                (run_dir / "weights" / "best.pt").write_bytes(b"yolo11m_best")
                (run_dir / "weights" / "last.pt").write_bytes(b"yolo11m_last")
                for fname in (
                    "results.csv",
                    "args.yaml",
                    "results.png",
                    "confusion_matrix.png",
                    "confusion_matrix_normalized.png",
                    "BoxPR_curve.png",
                    "BoxF1_curve.png",
                    "BoxR_curve.svg",
                    "labels.jpg",
                    "val_batch0_labels.jpg",
                    "val_batch0_pred.jpg",
                ):
                    (run_dir / fname).write_bytes(b"diag_data")
                return type(
                    "_Res",
                    (),
                    {"save_dir": run_dir, "results_dict": {"metrics/mAP50(B)": 0.82}},
                )()

            def export(self, **kwargs: Any) -> str:
                export_calls.append(dict(kwargs))
                onnx_file = run_dir / "weights" / "best.onnx"
                onnx_file.write_bytes(b"onnx_bytes")
                return str(onnx_file)

        res = run_finetune(
            tr_cfg,
            output_dir_override=resumed_out,
            checkpoint_sync_dir=sync_dir,
            resume_path=last_ckpt,
            export_onnx_override=True,
            model_loader=lambda _src: _FakeResumedYOLO(),
        )

        # 1. Real YOLO11m metadata recovered despite yolo11s YAML defaults.
        assert res.summary["base_model"] == "yolo11m.pt"
        assert res.summary["run_name"] == "yolo11m_warehouse_3class"
        assert res.summary["model_architecture"]["yaml_file"] == "yolo11m.yaml"
        assert res.summary["model_architecture"]["scale"] == "m"
        assert res.summary["imgsz"] == 1280
        assert res.summary["batch"] == 8

        # 2. ONNX exported during resume and recorded in summary + synced.
        assert export_calls == [{"format": "onnx", "imgsz": 1280, "opset": 17, "simplify": True}]
        assert res.onnx_path == resumed_out / "best.onnx"
        assert res.onnx_path.is_file()
        assert (sync_dir / "best.onnx").is_file()
        assert res.summary["artifacts"]["best_onnx"] == "best.onnx"

        # 3. Every .png / .jpg / .svg / results.csv / args.yaml plot copied to out_dir & sync_dir.
        expected_plots = {
            "results.csv",
            "args.yaml",
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "BoxPR_curve.png",
            "BoxF1_curve.png",
            "BoxR_curve.svg",
            "labels.jpg",
            "val_batch0_labels.jpg",
            "val_batch0_pred.jpg",
        }
        assert {p.name for p in collect_diagnostic_artifacts(run_dir)} == expected_plots
        assert set(res.summary["artifacts"]["reports"]) == expected_plots
        for plot_name in expected_plots:
            assert (resumed_out / plot_name).is_file()
            assert (sync_dir / plot_name).is_file()

        # 4. sync_final_artifacts mirrors weights, summary, logs, and all plots to Drive dir.
        (resumed_out / "train.log").write_text("done\n", encoding="utf-8")
        final_drive_dir = tmp_path / "final_drive_export"
        synced = sync_final_artifacts(resumed_out, final_drive_dir)
        synced_names = {p.name for p in synced}
        assert expected_plots.issubset(synced_names)
        assert {"best.pt", "last.pt", "best.onnx", "train_summary.json", "train.log"}.issubset(
            synced_names
        )

    def test_training_config_batch_cache_and_workers_validation(self) -> None:
        # Valid batch modes: positive int, -1, float VRAM fraction in (0, 1], "auto"
        assert TrainingConfig().batch == pytest.approx(0.80)
        assert TrainingConfig().cache == "disk"
        assert TrainingConfig().workers == 4

        assert TrainingConfig(batch=16).batch == 16
        assert TrainingConfig(batch=-1).batch == -1
        assert TrainingConfig(batch=0.80).batch == pytest.approx(0.80)
        assert TrainingConfig(batch="auto").batch == -1
        assert TrainingConfig(batch="0.75").batch == pytest.approx(0.75)
        assert parse_batch_value("-1") == -1

        for bad_batch in (0, -2, 1.5, 0.0, -0.5, True, "invalid"):
            with pytest.raises((ValidationError, ValueError)):
                TrainingConfig(batch=bad_batch)  # type: ignore[arg-type]

        # Valid cache modes: "ram", "disk", False
        assert TrainingConfig(cache="ram").cache == "ram"
        assert TrainingConfig(cache="disk").cache == "disk"
        assert TrainingConfig(cache=False).cache is False
        assert TrainingConfig(cache="false").cache is False  # type: ignore[arg-type]
        assert parse_cache_value("DISK") == "disk"

        for bad_cache in (True, "ssd", "invalid"):
            with pytest.raises((ValidationError, ValueError)):
                TrainingConfig(cache=bad_cache)  # type: ignore[arg-type]

        assert TrainingConfig(workers=0).workers == 0
        assert TrainingConfig(workers=6).workers == 6
        with pytest.raises(ValidationError):
            TrainingConfig(workers=-1)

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
        assert captured_train_kwargs["cache"] is False
        assert captured_train_kwargs["workers"] == 8
        assert captured_train_kwargs["amp"] is True
        assert result.best_weights_path == out_dir / "best.pt"
        assert result.best_weights_path.is_file()
        assert result.onnx_path == out_dir / "best.onnx"
        assert result.onnx_path.is_file()
        assert result.summary_json_path.is_file()

        summary = json.loads(result.summary_json_path.read_text(encoding="utf-8"))
        assert summary["batch"] == -1
        assert summary["cache"] is False
        assert summary["workers"] == 8
        assert summary["metrics"]["mAP50"] == pytest.approx(0.84)
        assert summary["metrics"]["mAP50_95"] == pytest.approx(0.62)
        assert set(summary["metrics"]["per_class"].keys()) == {"person", "forklift", "pallet_truck"}

        # Verify base_model, patience, float auto-VRAM batch, mixup, cache, and workers forward.
        captured_train_kwargs.clear()
        loaded_models: list[str] = []

        def _tracking_loader(weight_name: str) -> _FakeYOLO:
            loaded_models.append(weight_name)
            return _FakeYOLO()

        vram_res = run_finetune(
            tr_cfg,
            base_model_override="yolo11m.pt",
            dataset_yaml_override=ds_yaml,
            output_dir_override=tmp_path / "train_out_vram",
            device_override="cpu",
            epochs_override=2,
            patience_override=25,
            batch_override=0.80,
            cache_override="ram",
            workers_override=6,
            model_loader=_tracking_loader,
        )
        assert loaded_models == ["yolo11m.pt"]
        assert captured_train_kwargs["batch"] == pytest.approx(0.80)
        assert captured_train_kwargs["cache"] == "ram"
        assert captured_train_kwargs["workers"] == 6
        assert captured_train_kwargs["patience"] == 25
        assert captured_train_kwargs["mixup"] == pytest.approx(0.05)
        vram_summary = json.loads(vram_res.summary_json_path.read_text(encoding="utf-8"))
        assert vram_summary["base_model"] == "yolo11m.pt"
        assert vram_summary["patience"] == 25
        assert vram_summary["augmentations"]["mixup"] == pytest.approx(0.05)

        captured_train_kwargs.clear()
        run_finetune(
            tr_cfg,
            dataset_yaml_override=ds_yaml,
            output_dir_override=tmp_path / "train_out_nocache",
            device_override="cpu",
            epochs_override=1,
            batch_override=16,
            cache_override=False,
            workers_override=2,
            model_loader=lambda _w: _FakeYOLO(),
        )
        assert captured_train_kwargs["batch"] == 16
        assert captured_train_kwargs["cache"] is False
        assert captured_train_kwargs["workers"] == 2

    def test_execute_train_parses_float_batch_and_cache_cli_strings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_run_finetune(config: TrainingConfig, **kwargs: Any) -> Any:
            captured["config"] = config
            captured.update(kwargs)
            return None

        monkeypatch.setattr("warehouse_vision.cli.run_finetune", _fake_run_finetune)
        execute_train(
            config=TRAIN_CONFIG_YAML,
            base_model="yolo11m.pt",
            out=tmp_path / "out",
            patience=20,
            batch="0.80",
            cache="false",
            workers=6,
            checkpoint_sync_dir=tmp_path / "sync",
            resume=tmp_path / "last.pt",
        )
        assert captured["base_model_override"] == "yolo11m.pt"
        assert captured["patience_override"] == 20
        assert captured["batch_override"] == pytest.approx(0.80)
        assert captured["cache_override"] is False
        assert captured["workers_override"] == 6
        assert captured["checkpoint_sync_dir"] == tmp_path / "sync"
        assert captured["resume_path"] == tmp_path / "last.pt"

        # Verify CLI parsing of --checkpoint-sync-dir and --resume on both entrypoints.
        cli_captured: dict[str, Any] = {}

        def _fake_exec_train(**kwargs: Any) -> Any:
            cli_captured.update(kwargs)
            return type(
                "_FakeTrainRes",
                (),
                {
                    "summary": {"metrics": {"mAP50": 0.8, "mAP50_95": 0.6}},
                    "best_weights_path": tmp_path / "best.pt",
                    "summary_json_path": tmp_path / "train_summary.json",
                },
            )()

        monkeypatch.setattr("warehouse_vision.cli.execute_train", _fake_exec_train)
        monkeypatch.setattr("src.cli.train.execute_train", _fake_exec_train)
        runner = CliRunner()
        res_main = runner.invoke(
            app,
            [
                "train",
                "--config",
                str(TRAIN_CONFIG_YAML),
                "--checkpoint-sync-dir",
                str(tmp_path / "sync_cli"),
                "--resume",
                str(tmp_path / "ckpt_last.pt"),
            ],
        )
        assert res_main.exit_code == 0
        assert cli_captured["checkpoint_sync_dir"] == tmp_path / "sync_cli"
        assert cli_captured["resume"] == tmp_path / "ckpt_last.pt"

        cli_captured.clear()
        res_compat = runner.invoke(
            train_app,
            [
                "--config",
                str(TRAIN_CONFIG_YAML),
                "--checkpoint-sync-dir",
                str(tmp_path / "sync_compat"),
                "--resume",
                str(tmp_path / "compat_last.pt"),
            ],
        )
        assert res_compat.exit_code == 0
        assert cli_captured["checkpoint_sync_dir"] == tmp_path / "sync_compat"
        assert cli_captured["resume"] == tmp_path / "compat_last.pt"

    def test_checkpoint_sync_callback_plots_and_resume_flow(self, tmp_path: Path) -> None:
        ds_yaml = tmp_path / "dataset.yaml"
        ds_yaml.write_text("path: .\ntrain: images/train\nval: images/val\n", encoding="utf-8")
        tr_cfg = load_training_config(TRAIN_CONFIG_YAML)
        sync_dir = tmp_path / "drive_sync"

        class _FakeTrainer:
            def __init__(self, save_dir: Path) -> None:
                self.save_dir = save_dir

        class _FakeTrainResults:
            def __init__(self, save_dir: Path) -> None:
                self.save_dir = save_dir
                self.results_dict = {
                    "metrics/mAP50(B)": 0.85,
                    "metrics/mAP50-95(B)": 0.64,
                    "metrics/precision(B)": 0.90,
                    "metrics/recall(B)": 0.80,
                }

        registered_events: list[str] = []
        train_calls: list[dict[str, Any]] = []
        loaded_sources: list[str] = []

        class _CallbackAwareYOLO:
            def __init__(self, source: str, save_dir: Path) -> None:
                self._source = source
                self._save_dir = save_dir
                self._callbacks: dict[str, list[Any]] = {}
                self.trainer = _FakeTrainer(save_dir)

            def add_callback(self, event: str, func: Any) -> None:
                registered_events.append(event)
                self._callbacks.setdefault(event, []).append(func)

            def train(self, **kwargs: Any) -> _FakeTrainResults:
                train_calls.append(dict(kwargs))
                weights_dir = self._save_dir / "weights"
                weights_dir.mkdir(parents=True, exist_ok=True)
                # Simulate epoch 1 -> epoch 2 updates and trigger `on_fit_epoch_end`.
                for ep in (1, 2):
                    (weights_dir / "last.pt").write_bytes(f"last_ep{ep}".encode())
                    (weights_dir / "best.pt").write_bytes(f"best_ep{ep}".encode())
                    (self._save_dir / "results.csv").write_text(f"epoch\n{ep}\n", encoding="utf-8")
                    for cb in self._callbacks.get("on_fit_epoch_end", []):
                        cb(self.trainer)

                for plot_name in FINAL_REPORT_ARTIFACTS:
                    if plot_name != "results.csv":
                        (self._save_dir / plot_name).write_bytes(b"png_bytes")
                return _FakeTrainResults(self._save_dir)

        fresh_out = tmp_path / "fresh_out"
        fresh_save_dir = fresh_out / "ultralytics_runs" / tr_cfg.run_name

        def _fresh_loader(src: str) -> _CallbackAwareYOLO:
            loaded_sources.append(src)
            return _CallbackAwareYOLO(src, fresh_save_dir)

        fresh_res = run_finetune(
            tr_cfg,
            base_model_override="yolo11m.pt",
            dataset_yaml_override=ds_yaml,
            output_dir_override=fresh_out,
            device_override="cpu",
            epochs_override=2,
            checkpoint_sync_dir=sync_dir,
            model_loader=_fresh_loader,
        )
        assert registered_events == ["on_fit_epoch_end"]
        assert loaded_sources == ["yolo11m.pt"]
        assert train_calls[-1]["epochs"] == 2
        assert (sync_dir / "last.pt").read_bytes() == b"last_ep2"
        assert (sync_dir / "best.pt").read_bytes() == b"best_ep2"
        assert "2" in (sync_dir / "results.csv").read_text(encoding="utf-8")
        assert not list(sync_dir.glob("*.tmp.*"))
        for plot_name in FINAL_REPORT_ARTIFACTS:
            assert (fresh_out / plot_name).is_file()
            assert (sync_dir / plot_name).is_file()
        assert (sync_dir / "train_summary.json").is_file()
        assert fresh_res.summary["checkpoint_sync_dir"] == str(sync_dir)
        assert fresh_res.summary["resumed_from"] is None

        # Now resume from Drive sync folder in a brand-new local workspace.
        resumed_out = tmp_path / "resumed_out"
        restored_last = prepare_resume_workspace(sync_dir, resumed_out, run_name=tr_cfg.run_name)
        assert restored_last.is_file()
        assert restored_last.read_bytes() == b"last_ep2"
        assert (restored_last.parent.parent / "results.csv").is_file()

        resumed_sync_dir = tmp_path / "drive_sync_resumed"
        resumed_save_dir = restored_last.parent.parent

        def _resume_loader(src: str) -> _CallbackAwareYOLO:
            loaded_sources.append(src)
            return _CallbackAwareYOLO(src, resumed_save_dir)

        resumed_res = run_finetune(
            tr_cfg,
            output_dir_override=resumed_out,
            checkpoint_sync_dir=resumed_sync_dir,
            resume_path=restored_last,
            model_loader=_resume_loader,
        )
        assert loaded_sources[-1] == str(restored_last)
        assert train_calls[-1] == {"resume": True}
        assert registered_events == ["on_fit_epoch_end", "on_fit_epoch_end"]
        assert (resumed_sync_dir / "last.pt").read_bytes() == b"last_ep2"
        assert (resumed_sync_dir / "best.pt").read_bytes() == b"best_ep2"
        assert (resumed_out / "best.pt").is_file()
        assert (resumed_out / "train_summary.json").is_file()
        assert resumed_res.summary["resumed_from"] == str(restored_last)

        # Missing resume checkpoint raises FileNotFoundError cleanly.
        with pytest.raises(FileNotFoundError, match="Resume checkpoint not found"):
            run_finetune(
                tr_cfg,
                output_dir_override=tmp_path / "missing_resume_out",
                resume_path=tmp_path / "does_not_exist_last.pt",
                model_loader=_resume_loader,
            )

    def test_prepare_dataset_and_train_cli_error_handling(self, tmp_path: Path) -> None:
        runner = CliRunner()
        missing = tmp_path / "missing.yaml"
        assert runner.invoke(app, ["prepare-dataset", "--config", str(missing)]).exit_code == 1
        assert runner.invoke(prepare_dataset_app, ["--config", str(missing)]).exit_code == 1
        assert runner.invoke(app, ["train", "--config", str(missing)]).exit_code == 1
        assert runner.invoke(train_app, ["--config", str(missing)]).exit_code == 1

    def test_prepare_dataset_cli_raw_root_and_min_box_area_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_build(cfg: DatasetBuildConfig) -> Any:
            captured["cfg"] = cfg
            return type(
                "_FakeRes",
                (),
                {
                    "dataset_yaml_path": tmp_path / "dataset.yaml",
                    "stats": {"splits": {"train": {"total_images": 1}, "val": {"total_images": 1}}},
                },
            )()

        monkeypatch.setattr("warehouse_vision.cli.build_yolo_dataset", _fake_build)
        execute_prepare_dataset(
            config=TRAIN_CONFIG_YAML,
            data_root=tmp_path / "raw_ssd",
            out=tmp_path / "ds_out",
            min_box_area_px=256.0,
        )
        assert captured["cfg"].data_root == str(tmp_path / "raw_ssd")
        assert captured["cfg"].min_box_area_px == pytest.approx(256.0)

        # Verify `--raw-root` and `--min-box-area-px` flags work on both CLI entrypoints.
        runner = CliRunner()
        res_main = runner.invoke(
            app,
            [
                "prepare-dataset",
                "--config",
                str(TRAIN_CONFIG_YAML),
                "--raw-root",
                str(tmp_path / "raw_a"),
                "--min-box-area-px",
                "196",
            ],
        )
        assert res_main.exit_code == 0
        assert captured["cfg"].data_root == str(tmp_path / "raw_a")
        assert captured["cfg"].min_box_area_px == pytest.approx(196.0)

        res_compat = runner.invoke(
            prepare_dataset_app,
            [
                "--config",
                str(TRAIN_CONFIG_YAML),
                "--raw-root",
                str(tmp_path / "raw_b"),
                "--min-box-area-px",
                "256",
            ],
        )
        assert res_compat.exit_code == 0
        assert captured["cfg"].data_root == str(tmp_path / "raw_b")
        assert captured["cfg"].min_box_area_px == pytest.approx(256.0)


class TestSelectiveSceneDownloader:
    def test_selects_6_dense_plus_4_distant_forklift_for_large_and_all_3_for_small(
        self, tmp_path: Path
    ) -> None:
        # Large warehouse with 14 cameras:
        # - Cam_00..Cam_05: very dense (20 persons each)
        # - Cam_06..Cam_09: moderate density with DISTANT forklifts (small 20x20=400px boxes)
        # - Cam_10..Cam_13: moderate density with CLOSE forklifts (large 200x200=40000px boxes)
        large_scene = tmp_path / "Warehouse_002"
        large_scene.mkdir()
        gt_large: dict[str, list[dict[str, Any]]] = {"0": []}
        for idx in range(6):
            cam = f"Camera_{idx:04d}"
            for p in range(20):
                gt_large["0"].append(
                    {
                        "object type": "Person",
                        "object id": idx * 100 + p,
                        "2d bounding box visible": {cam: [10, 10, 80, 180]},
                    }
                )
        for idx in range(6, 10):
            cam = f"Camera_{idx:04d}"
            gt_large["0"].append(
                {
                    "object type": "Forklift",
                    "object id": 500 + idx,
                    "2d bounding box visible": {cam: [100, 100, 120, 120]},  # 400 px^2 (distant)
                }
            )
        for idx in range(10, 14):
            cam = f"Camera_{idx:04d}"
            gt_large["0"].append(
                {
                    "object type": "Forklift",
                    "object id": 600 + idx,
                    "2d bounding box visible": {cam: [100, 100, 300, 300]},  # 40000 px^2 (close)
                }
            )
        large_gt = large_scene / "ground_truth.json"
        large_gt.write_text(json.dumps(gt_large), encoding="utf-8")

        sel_large = select_diverse_cameras_from_gt(
            large_gt,
            available_cameras=[f"Camera_{i:04d}" for i in range(14)],
            dense_count=6,
            distant_forklift_count=4,
            min_box_area_px=256.0,
        )
        assert len(sel_large.selected_cameras) == 10
        assert set(sel_large.dense_cameras) == {f"Camera_{i:04d}" for i in range(6)}
        assert set(sel_large.distant_forklift_cameras) == {f"Camera_{i:04d}" for i in range(6, 10)}

        # Small warehouse with 3 cameras selects all 3.
        small_scene = tmp_path / "Warehouse_000"
        small_scene.mkdir()
        small_gt = small_scene / "ground_truth.json"
        small_gt.write_text(
            json.dumps(
                {
                    "0": [
                        {
                            "object type": "Person",
                            "object id": 1,
                            "2d bounding box visible": {
                                "Camera_0000": [10, 10, 50, 90],
                                "Camera_0001": [10, 10, 50, 90],
                                "Camera_0002": [10, 10, 50, 90],
                            },
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        sel_small = select_diverse_cameras_from_gt(
            small_gt,
            available_cameras=["Camera_0000", "Camera_0001", "Camera_0002"],
        )
        assert sel_small.selected_cameras == ("Camera_0000", "Camera_0001", "Camera_0002")

    def test_download_symlink_and_safe_cleanup_preserves_drive_val(self, tmp_path: Path) -> None:
        drive_root = tmp_path / "drive_aicity"
        val_dir = drive_root / "MTMC_Tracking_2026" / "val" / "Warehouse_020"
        (val_dir / "videos").mkdir(parents=True)
        sentinel = val_dir / "videos" / "Camera_0000.mp4"
        sentinel.write_bytes(b"drive_val_video")

        raw_root = tmp_path / "raw_aicity"

        def _fake_list(_scene_rel: str) -> list[str]:
            return ["Camera_0000", "Camera_0001", "Camera_0002"]

        def _fake_fetch(repo_rel: str, target: Path) -> Path:
            target.parent.mkdir(parents=True, exist_ok=True)
            if repo_rel.endswith("ground_truth.json"):
                target.write_text(
                    json.dumps(
                        {
                            "0": [
                                {
                                    "object type": "Person",
                                    "object id": 1,
                                    "2d bounding box visible": {"Camera_0000": [10, 10, 60, 100]},
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                target.write_bytes(b"mp4_bytes")
            return target

        summary = download_selected_aicity_scenes(
            ["MTMC_Tracking_2026/train/Warehouse_000"],
            raw_data_root=raw_root,
            drive_data_root=None,
            list_scene_videos_fn=_fake_list,
            download_file_fn=_fake_fetch,
        )
        assert summary.total_scenes == 1
        assert summary.total_cameras_selected == 3
        assert summary.downloaded_videos == 3
        assert summary.skipped_existing_videos == 0

        # Second call skips already downloaded videos cleanly.
        resumed = download_selected_aicity_scenes(
            ["MTMC_Tracking_2026/train/Warehouse_000"],
            raw_data_root=raw_root,
            drive_data_root=None,
            list_scene_videos_fn=_fake_list,
            download_file_fn=_fake_fetch,
        )
        assert resumed.downloaded_videos == 0
        assert resumed.skipped_existing_videos == 3

        try:
            link_path = ensure_val_scene_symlink(drive_root, raw_root)
            assert link_path.is_symlink()
            # Idempotent second symlink call returns existing link cleanly.
            assert ensure_val_scene_symlink(drive_root, raw_root) == link_path
        except OSError:
            # Windows without Developer Mode may forbid directory symlinks.
            pass

        removed = cleanup_raw_download_dir(raw_root)
        assert removed >= 4  # ground_truth.json + 3 local mp4s
        assert not raw_root.exists()
        # Drive validation directory and video MUST remain completely untouched!
        assert sentinel.is_file()
        assert sentinel.read_bytes() == b"drive_val_video"

    def test_pack_and_extract_dataset_tar_atomic_roundtrip(self, tmp_path: Path) -> None:
        src_ds = tmp_path / "src_datasets" / "warehouse_3class"
        (src_ds / "images" / "train").mkdir(parents=True)
        (src_ds / "images" / "train" / "f0.jpg").write_bytes(b"jpeg_bytes")
        (src_ds / "dataset.yaml").write_text("path: .\ntrain: images/train\n", encoding="utf-8")
        (src_ds / "dataset_stats.json").write_text(
            json.dumps({"splits": {"train": {"total_images": 1}}}),
            encoding="utf-8",
        )

        tar_dst = tmp_path / "drive_cache" / "warehouse_3class_13k.tar"
        packed = pack_dataset_tar(src_ds, tar_dst)
        assert packed == tar_dst
        assert tar_dst.is_file()
        assert not list(tar_dst.parent.glob("*.tmp.*"))

        extract_parent = tmp_path / "extracted_datasets"
        extracted = extract_dataset_tar(tar_dst, extract_parent)
        assert extracted == extract_parent / "warehouse_3class"
        assert (extracted / "dataset.yaml").is_file()
        assert (extracted / "dataset_stats.json").is_file()
        assert (extracted / "images" / "train" / "f0.jpg").read_bytes() == b"jpeg_bytes"
