"""Unit tests for warmup-adjusted steady latency metrics and benchmark/ablation runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from warehouse_vision.config.loader import load_config
from warehouse_vision.contracts.models import TrackerType
from warehouse_vision.evaluation.benchmark import (
    BenchmarkExperimentSpec,
    BenchmarkGridSpec,
    BenchmarkRow,
    BenchmarkRunner,
    BenchmarkSceneSpec,
    BenchmarkSweepConfig,
    load_sweep_config,
    render_benchmark_markdown,
)
from warehouse_vision.pipeline.runner import apply_runtime_overrides
from warehouse_vision.reporting.sinks import LatencyStats
from warehouse_vision.synthetic.scenarios import build_warehouse_mixed_demo

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestWarmupSteadyLatency:
    def test_excludes_cuda_warmup_spikes_from_steady_metrics(self) -> None:
        # 5 heavy warmup frames followed by 15 steady 40ms frames (exact 25.0 FPS steady-state).
        stats = LatencyStats(total_ms=[500.0, 300.0, 200.0, 150.0, 120.0] + [40.0] * 15)
        summary = stats.to_summary_dict(warmup_frames=5)

        assert summary["total_mean_ms"] > 80.0
        assert summary["warmup_frames"] == 5
        assert summary["warmup_frames_excluded"] == 5
        assert summary["steady_frames_count"] == 15
        assert summary["steady_mean_ms"] == pytest.approx(40.0)
        assert summary["steady_p50_ms"] == pytest.approx(40.0)
        assert summary["steady_p95_ms"] == pytest.approx(40.0)
        assert summary["steady_avg_fps"] == pytest.approx(25.0)

    def test_short_clip_below_warmup_falls_back_cleanly(self) -> None:
        stats = LatencyStats(total_ms=[50.0, 50.0, 50.0])
        summary = stats.to_summary_dict(warmup_frames=5)

        assert summary["warmup_frames_excluded"] == 0
        assert summary["steady_frames_count"] == 3
        assert summary["steady_mean_ms"] == pytest.approx(50.0)
        assert summary["steady_avg_fps"] == pytest.approx(20.0)


class TestBenchmarkSweepAndRunner:
    def test_grid_expansion_skips_reid_on_bytetrack(self) -> None:
        sweep = BenchmarkSweepConfig(
            name="grid_test",
            scenes=[
                BenchmarkSceneSpec(
                    name="Synthetic",
                    base_config="configs/synthetic_demo.yaml",
                    source="warehouse_mixed_demo",
                )
            ],
            grid=BenchmarkGridSpec(
                imgsz=[640, 1280],
                tracker_type=[TrackerType.BYTETRACK, TrackerType.BOTSORT],
                use_reid=[False, True],
            ),
        )
        exps = sweep.resolved_experiments()
        # 2 imgsz * (1 valid bytetrack + 2 valid botsort) = 6 valid combinations
        assert len(exps) == 6
        assert not any(e.tracker_type == TrackerType.BYTETRACK and e.use_reid for e in exps)

    def test_repo_benchmark_yaml_files_load_cleanly(self) -> None:
        wh = load_sweep_config(REPO_ROOT / "configs" / "benchmarks" / "warehouse_ablation.yaml")
        assert wh.headless is True
        assert wh.warmup_frames == 5
        assert len(wh.resolved_experiments()) >= 8
        assert {s.name for s in wh.scenes} == {"Warehouse_020", "Warehouse_021"}

        syn = load_sweep_config(REPO_ROOT / "configs" / "benchmarks" / "synthetic_ablation.yaml")
        assert len(syn.resolved_experiments()) == 3

        eval_3c = load_sweep_config(
            REPO_ROOT / "configs" / "benchmarks" / "warehouse_3class_eval.yaml"
        )
        exps_3c = {e.name: e for e in eval_3c.resolved_experiments()}
        assert set(exps_3c.keys()) == {
            "ft3c_1280_c15_hi25_new30",
            "ft3c_1280_c10_hi18_new22",
            "ft3c_960_c15_hi25_new30",
            "ft3c_960_c10_hi18_new22",
        }
        assert {e.imgsz for e in exps_3c.values()} == {960, 1280}
        for exp in exps_3c.values():
            assert exp.tracker_type == TrackerType.BOTSORT
            assert exp.use_reid is False
            assert exp.track_buffer == 45
        for name in ("ft3c_1280_c15_hi25_new30", "ft3c_960_c15_hi25_new30"):
            assert exps_3c[name].conf_threshold == pytest.approx(0.15)
            assert exps_3c[name].track_high_thresh == pytest.approx(0.25)
            assert exps_3c[name].new_track_thresh == pytest.approx(0.30)
        for name in ("ft3c_1280_c10_hi18_new22", "ft3c_960_c10_hi18_new22"):
            assert exps_3c[name].conf_threshold == pytest.approx(0.10)
            assert exps_3c[name].track_high_thresh == pytest.approx(0.18)
            assert exps_3c[name].new_track_thresh == pytest.approx(0.22)
        for scene in eval_3c.scenes:
            assert scene.cameras == ["Camera_0000.mp4", "Camera_0001.mp4", "Camera_0002.mp4"]

    def test_apply_runtime_overrides_syncs_tracker_det_thresh_and_thresholds(self) -> None:
        for cfg_name in ("warehouse_020_3class.yaml", "warehouse_026_3class.yaml"):
            cfg = load_config(REPO_ROOT / "configs" / cfg_name)
            assert cfg.detector.imgsz == 1280
            assert cfg.detector.confidence_threshold == pytest.approx(0.15)
            assert cfg.tracker.tracker_type == TrackerType.BOTSORT
            assert cfg.tracker.with_reid is False
            assert cfg.tracker.det_thresh == pytest.approx(0.15)
            assert cfg.tracker.track_high_thresh == pytest.approx(0.25)
            assert cfg.tracker.new_track_thresh == pytest.approx(0.30)
            assert cfg.tracker.per_class is True
            assert cfg.tracker.track_buffer == 45

        cfg = load_config(REPO_ROOT / "configs" / "warehouse_020_3class.yaml")
        synced = apply_runtime_overrides(
            cfg,
            detector_conf_threshold=0.20,
            tracker_high_thresh=0.30,
            tracker_new_track_thresh=0.35,
        )
        assert synced.detector.confidence_threshold == pytest.approx(0.20)
        assert synced.tracker.det_thresh == pytest.approx(0.20)
        assert synced.tracker.track_high_thresh == pytest.approx(0.30)
        assert synced.tracker.new_track_thresh == pytest.approx(0.35)

        # Lowering track_high_thresh below track_low_thresh clamps low thresh cleanly.
        clamped = apply_runtime_overrides(cfg, tracker_high_thresh=0.05)
        assert clamped.tracker.track_high_thresh == pytest.approx(0.05)
        assert clamped.tracker.track_low_thresh == pytest.approx(0.05)

    def test_render_benchmark_markdown_handles_absent_and_fp_only_classes(self) -> None:
        sweep = BenchmarkSweepConfig(
            name="absent_class_display_test",
            scenes=[
                BenchmarkSceneSpec(
                    name="Warehouse_020_3Class",
                    base_config="configs/warehouse_020_3class.yaml",
                    source="warehouse_mixed_demo",
                )
            ],
            experiments=[BenchmarkExperimentSpec(name="exp1")],
        )
        row = BenchmarkRow(
            rank=1,
            experiment="exp1",
            scene="Warehouse_020_3Class",
            camera_id="Camera_0000",
            status="ok",
            model_path="warehouse_3class_best.pt",
            imgsz=1280,
            conf_threshold=0.15,
            tracker_type="botsort",
            use_reid=False,
            track_buffer=45,
            track_high_thresh=0.25,
            new_track_thresh=0.30,
            hota=0.70,
            deta=0.70,
            assa=0.70,
            idf1=0.80,
            mota=0.75,
            idsw=1,
            precision=0.95,
            recall=0.78,
            steady_avg_fps=30.0,
            steady_mean_frame_latency_ms=33.3,
            per_class={
                "person": {
                    "hota": 0.72,
                    "deta": 0.71,
                    "assa": 0.73,
                    "idf1": 0.83,
                    "mota": 0.78,
                    "idsw": 1,
                    "precision": 0.99,
                    "recall": 0.79,
                    "num_gt": 100,
                    "num_pred": 80,
                },
                "forklift": {
                    "hota": 0.0,
                    "deta": 0.0,
                    "assa": 0.0,
                    "idf1": 0.0,
                    "mota": 0.0,
                    "idsw": 0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "num_gt": 0,
                    "num_pred": 5,
                },
                "pallet_truck": {
                    "hota": None,
                    "deta": None,
                    "assa": None,
                    "idf1": None,
                    "mota": None,
                    "idsw": 0,
                    "precision": None,
                    "recall": None,
                    "num_gt": 0,
                    "num_pred": 0,
                },
            },
        )
        md = render_benchmark_markdown(sweep, [row], device="cuda")
        assert "| pallet_truck | - | - | - | - | - | - | - | - | 0 | 0 |" in md
        expected_fp_row = (
            "| forklift | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 "
            "| 0 | 0.0000 | 0.0000 | 0 | 5 |"
        )
        assert expected_fp_row in md
        assert "pallet_truck | 1.0000" not in md

    def test_synthetic_sweep_produces_json_csv_markdown_and_fallback_gt(
        self, tmp_path: Path
    ) -> None:
        # Build AI City ground_truth.json matching first 30 frames of warehouse_mixed_demo
        scenario = build_warehouse_mixed_demo(num_frames=30)
        gt_payload: dict[str, list[dict[str, object]]] = {}
        for fdata in scenario.frames:
            gt_payload[str(fdata.frame_index)] = [
                {
                    "object type": "Person" if t.class_name == "person" else "PalletTruck",
                    "object id": t.track_id,
                    "2d bounding box visible": {"Camera_0000": list(t.bbox_xyxy)},
                }
                for t in fdata.tracks
            ]
        fallback_gt = tmp_path / "data" / "Warehouse_020" / "ground_truth.json"
        fallback_gt.parent.mkdir(parents=True, exist_ok=True)
        fallback_gt.write_text(json.dumps(gt_payload), encoding="utf-8")

        sweep = BenchmarkSweepConfig(
            name="unit_synthetic_sweep",
            description="Synthetic CPU sweep verifying headless mode, GT fallback, and reports.",
            headless=True,
            warmup_frames=5,
            max_frames=30,
            skip_missing_scenes=True,
            sort_by="hota",
            scenes=[
                BenchmarkSceneSpec(
                    name="Warehouse_021_Synthetic",
                    base_config="configs/synthetic_demo.yaml",
                    source="warehouse_mixed_demo",
                    camera_id="Camera_0000",
                    # Primary GT intentionally missing -> must resolve fallback_ground_truth!
                    ground_truth="Warehouse_021/ground_truth.json",
                    fallback_ground_truth="Warehouse_020/ground_truth.json",
                ),
                BenchmarkSceneSpec(
                    name="Missing_Scene",
                    base_config="configs/synthetic_demo.yaml",
                    videos_dir="Does_Not_Exist/videos",
                ),
            ],
            experiments=[
                BenchmarkExperimentSpec(
                    name="iou_c25_b30",
                    imgsz=640,
                    conf_threshold=0.25,
                    tracker_type=TrackerType.IOU,
                    use_reid=False,
                    track_buffer=30,
                    track_high_thresh=0.30,
                    new_track_thresh=0.35,
                ),
                BenchmarkExperimentSpec(
                    name="mock_c15_b45",
                    imgsz=1280,
                    conf_threshold=0.15,
                    tracker_type=TrackerType.MOCK,
                    use_reid=False,
                    track_buffer=45,
                ),
            ],
        )

        out_dir = tmp_path / "bench_out"
        result = BenchmarkRunner(
            sweep,
            data_root=tmp_path / "data",
            repo_root=REPO_ROOT,
            output_dir=out_dir,
            device="cpu",
        ).run()

        assert result.json_path.is_file()
        assert result.csv_path.is_file()
        assert result.markdown_path.is_file()

        # Verify JSON structure & headless enforcement (no annotated MP4 written!)
        payload = json.loads(result.json_path.read_text(encoding="utf-8"))
        assert payload["succeeded_runs"] == 2
        assert payload["skipped_runs"] == 1
        assert payload["failed_runs"] == 0
        assert not list(out_dir.rglob("*.mp4"))

        ok_rows = [r for r in payload["results"] if r["status"] == "ok"]
        assert len(ok_rows) == 2
        assert ok_rows[0]["rank"] == 1
        assert ok_rows[0]["hota"] == pytest.approx(1.0)
        assert ok_rows[0]["idf1"] == pytest.approx(1.0)
        assert ok_rows[0]["idsw"] == 0
        assert ok_rows[0]["steady_avg_fps"] > 0.0
        assert ok_rows[0]["steady_mean_frame_latency_ms"] >= 0.0
        assert "person" in ok_rows[0]["per_class"]
        assert ok_rows[0]["per_class"]["person"]["hota"] == pytest.approx(1.0)

        # Verify CSV rows match total runs and expose tracker threshold columns
        with result.csv_path.open("r", encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        assert len(csv_rows) == 3
        assert "track_high_thresh" in csv_rows[0]
        assert "new_track_thresh" in csv_rows[0]

        # Verify Markdown report includes main and per-class comparative tables
        md_text = result.markdown_path.read_text(encoding="utf-8")
        for col in (
            "Hi/New",
            "HOTA",
            "DetA",
            "AssA",
            "IDF1",
            "MOTA",
            "IDSW",
            "Precision",
            "Recall",
            "Steady FPS",
            "Steady Mean Latency (ms)",
            "## Per-Class MOT Breakdown",
        ):
            assert col in md_text
        assert "person" in md_text
        assert "iou_c25_b30" in md_text
        assert "mock_c15_b45" in md_text
        assert "Missing_Scene" in md_text
