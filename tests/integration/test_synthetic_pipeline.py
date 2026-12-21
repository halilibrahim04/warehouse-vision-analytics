"""End-to-end GPU-free synthetic smoke tests for pipeline, reporting, and CLI entrypoints."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from src.cli.run import run_app
from typer.testing import CliRunner

from warehouse_vision.cli import app
from warehouse_vision.config.loader import load_config
from warehouse_vision.contracts.models import EventType, ZoneEvent
from warehouse_vision.pipeline.runner import PipelineRunner, apply_runtime_overrides

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_CONFIG = REPO_ROOT / "configs" / "synthetic_demo.yaml"


def _assert_expected_synthetic_outputs(out_dir: Path) -> None:
    jsonl_path = out_dir / "events.jsonl"
    csv_path = out_dir / "events.csv"
    summary_path = out_dir / "summary.json"
    mot_path = out_dir / "tracks_mot.txt"

    assert jsonl_path.is_file()
    assert csv_path.is_file()
    assert summary_path.is_file()
    assert mot_path.is_file()

    jsonl_lines = [
        line for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    parsed_events = [ZoneEvent.model_validate_json(line) for line in jsonl_lines]
    assert len(parsed_events) > 0
    # Forklift must be filtered out of every person-only zone/line.
    assert all(evt.class_name == "person" for evt in parsed_events)

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(parsed_events)

    mot_lines = [line for line in mot_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(mot_lines) > 100
    assert len(mot_lines[0].split(",")) == 10

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["camera_id"] == "cam_synthetic_01"
    assert summary["frames_processed"] == 150
    assert summary["total_events"] == len(parsed_events)
    assert summary["avg_fps"] > 0.0
    assert summary["latency_ms"]["p95_ms"] >= 0.0

    safety = summary["zones"]["safety_forklift_lane"]
    assert safety["entries"] == 2
    assert safety["exits"] == 2
    assert safety["violations"] == 2
    assert safety["sessions_count"] == 2
    assert safety["grace_recoveries_total"] == 1

    dock = summary["zones"]["loading_dock_dwell"]
    assert dock["entries"] == 1
    assert dock["exits"] == 1
    assert dock["dwell_threshold_hits"] == 1

    gate = summary["zones"]["main_aisle_gate"]
    assert gate["line_in"] == 1
    assert gate["line_out"] == 1
    assert gate["net_count"] == 0


class TestSyntheticEndToEndPipeline:
    def test_pipeline_runner_synthetic_iou_full_flow(self, tmp_path: Path) -> None:
        cfg = apply_runtime_overrides(load_config(SYNTHETIC_CONFIG), output_dir=tmp_path)
        result = PipelineRunner(cfg).run()

        assert result.output_dir == tmp_path
        _assert_expected_synthetic_outputs(tmp_path)

        # Verify distinct session IDs for re-entry after genuine exit.
        safety_sessions = [
            rec for rec in result.dwell_records if rec.zone_id == "safety_forklift_lane"
        ]
        assert len(safety_sessions) == 2
        assert safety_sessions[0].session_id != safety_sessions[1].session_id
        assert safety_sessions[0].grace_recovery_count == 1
        assert any(e.event_type == EventType.SAFETY_VIOLATION for e in result.events)

    def test_warehouse_vision_cli_run_and_synthetic_check(self, tmp_path: Path) -> None:
        runner = CliRunner()

        out_run = tmp_path / "cli_run"
        res_run = runner.invoke(
            app,
            [
                "run",
                "--config",
                str(SYNTHETIC_CONFIG),
                "--source",
                "warehouse_mixed_demo",
                "--device",
                "cpu",
                "--out",
                str(out_run),
            ],
        )
        assert res_run.exit_code == 0, res_run.output
        _assert_expected_synthetic_outputs(out_run)

        out_smoke = tmp_path / "cli_smoke"
        res_smoke = runner.invoke(
            app,
            ["synthetic-check", "--config", str(SYNTHETIC_CONFIG), "--out", str(out_smoke)],
        )
        assert res_smoke.exit_code == 0, res_smoke.output
        assert "Synthetic check OK" in res_smoke.stdout
        _assert_expected_synthetic_outputs(out_smoke)

    def test_src_cli_run_compatibility_contract_and_subprocess(self, tmp_path: Path) -> None:
        # 1) Direct Typer CliRunner verification with Colab flags including --ground-truth
        out_dir = tmp_path / "src_cli_direct"
        fake_gt = tmp_path / "ground_truth.json"
        fake_gt.write_text("{}", encoding="utf-8")

        runner = CliRunner()
        direct = runner.invoke(
            run_app,
            [
                "--config",
                str(SYNTHETIC_CONFIG),
                "--source",
                "warehouse_mixed_demo",
                "--device",
                "cpu",
                "--out",
                str(out_dir),
                "--ground-truth",
                str(fake_gt),
                "--save-video",
            ],
        )
        assert direct.exit_code == 0, direct.output
        _assert_expected_synthetic_outputs(out_dir)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["ground_truth_path"] == str(fake_gt)

        # 2) Subprocess execution matching Colab notebook invocation (`python -m src.cli.run ...`)
        out_sub = tmp_path / "src_cli_subprocess"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.cli.run",
                "--config",
                str(SYNTHETIC_CONFIG),
                "--source",
                "warehouse_mixed_demo",
                "--device",
                "cpu",
                "--out",
                str(out_sub),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        _assert_expected_synthetic_outputs(out_sub)

        # 3) Subprocess execution of `python -m warehouse_vision.cli run ...`
        out_pkg = tmp_path / "pkg_cli_subprocess"
        proc_pkg = subprocess.run(
            [
                sys.executable,
                "-m",
                "warehouse_vision.cli",
                "run",
                "--config",
                str(SYNTHETIC_CONFIG),
                "--source",
                "warehouse_mixed_demo",
                "--device",
                "cpu",
                "--out",
                str(out_pkg),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_pkg.returncode == 0, proc_pkg.stderr + proc_pkg.stdout
        _assert_expected_synthetic_outputs(out_pkg)

    def test_cli_rejects_invalid_yaml_gracefully(self, tmp_path: Path) -> None:
        bad_cfg = tmp_path / "bad.yaml"
        bad_cfg.write_text(
            "camera_id: cam_bad\nsource:\n  source_type: synthetic\n  uri: demo\n"
            "zones:\n  - zone_id: bad\n    name: Bad\n    zone_type: dwell_zone\n"
            "    polygon: [[0.1, 0.1], [0.2, 0.2]]\n",
            encoding="utf-8",
        )
        runner = CliRunner()
        assert runner.invoke(app, ["run", "--config", str(bad_cfg)]).exit_code == 1
        assert runner.invoke(run_app, ["--config", str(bad_cfg)]).exit_code == 1
