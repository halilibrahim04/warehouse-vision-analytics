"""Unit tests for tqdm-throttled Colab subprocess log streaming."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from warehouse_vision.training.log_stream import (
    ProgressLogFilter,
    filter_log_lines,
    is_progress_complete,
    is_progress_line,
    stream_subprocess_output,
    strip_ansi,
)


class TestProgressLineClassification:
    def test_detects_classic_and_ultralytics_unicode_progress_bars(self) -> None:
        assert is_progress_line(
            "      1/50      4.21G      1.23      2.34:  12%|█▏        | 40/338 [00:15<01:52]"
        )
        assert is_progress_line(
            "      1/50      4.21G      1.23      2.34: 100%|██████████| 338/338 [02:05<00:00]"
        )
        assert is_progress_line(
            "\x1b[K      1/50      4.21G: 45% ━━━━━─────── 152/338 2.6it/s 1:00<1:12"
        )
        assert is_progress_line(
            "                 Class     Images: 100% ━━━━━━━━━━━━ 20/20 8.5it/s 2.3s"
        )

        # Validation tables, per-class AP50, warnings, errors, and Drive paths are NOT progress.
        assert not is_progress_line(
            "              all    200   1234    0.856    0.791    0.842    0.615"
        )
        assert not is_progress_line(
            "     pallet_truck    200    214    0.827    0.763    0.811    0.585"
        )
        assert not is_progress_line("UserWarning: Training split has 0 instances for pallet_truck")
        assert not is_progress_line("RuntimeError: CUDA out of memory")
        assert not is_progress_line("Drive yedekleme tamamlandı: /content/drive/MyDrive/models")

    def test_detects_100_percent_completion_with_ansi(self) -> None:
        assert is_progress_complete("1/50: \x1b[1m100%\x1b[0m ━━━━━━━━━━━━ 338/338")
        assert is_progress_complete("train: Caching images: 100%|██████████| 900/900")
        assert not is_progress_complete("1/50: 99% ━━━━━━━━━━━─ 337/338")
        assert not is_progress_complete("1/50: 10% ━─────────── 34/338")
        assert strip_ansi("\x1b[34mhello\x1b[0m") == "hello"


class TestProgressLogFilter:
    def test_suppresses_high_volume_tqdm_burst_and_keeps_100_percent_and_metrics(self) -> None:
        fake_time = [0.0]
        log_filter = ProgressLogFilter(
            progress_interval_sec=60.0,
            clock=lambda: fake_time[0],
        )

        emitted: list[str] = []
        startup = "Ultralytics 8.3.0 | imgsz=960 batch=0.80 cache=disk\n"
        out = log_filter.filter_line(startup)
        assert out == startup
        emitted.append(out)

        # Simulate 337 intermediate tqdm batches across 25 seconds (< 60s interval).
        for step in range(1, 338):
            fake_time[0] = step * (25.0 / 338.0)
            pct = int(step * 99 / 337)
            line = f"      1/50      4.2G      1.20: {pct:3d}% ━━━━──────── {step}/338 13.5it/s\n"
            res = log_filter.filter_line(line)
            assert res is None

        # Final 100% line passes immediately; duplicate 100% close refresh is suppressed.
        fake_time[0] = 25.1
        done_line = "      1/50      4.2G      1.20: 100% ━━━━━━━━━━━━ 338/338 13.5it/s\n"
        assert log_filter.filter_line(done_line) == done_line
        assert log_filter.filter_line(done_line) is None

        # Blank noise inside tqdm block is suppressed; validation rows pass intact.
        assert log_filter.filter_line("   \n") is None
        val_lines = [
            "            Class   Images  Instances    Box(P        R    mAP50  mAP50-95)\n",
            "              all      200       1200    0.860    0.790    0.840      0.610\n",
            "           person      200        700    0.900    0.840    0.890      0.660\n",
            "         forklift      200        250    0.840    0.770    0.820      0.590\n",
            "     pallet_truck      200        250    0.840    0.760    0.810      0.580\n",
            "WARNING: sample warning line\n",
        ]
        for line in val_lines:
            res = log_filter.filter_line(line)
            assert res == line
            emitted.append(res)

        assert log_filter.suppressed_lines == 337 + 1 + 1
        assert log_filter.emitted_lines == 1 + 1 + len(val_lines)

    def test_emits_periodic_heartbeat_when_interval_elapses(self) -> None:
        timestamps = iter([0.0, 20.0, 59.9, 60.0, 90.0, 120.5, 135.0])
        raw_lines = [
            "1/50:  1%|▏         | 3/338\n",
            "1/50: 15%|█▌        | 50/338\n",
            "1/50: 44%|████▍     | 148/338\n",
            "1/50: 45%|████▌     | 152/338\n",
            "1/50: 70%|███████   | 236/338\n",
            "1/50: 90%|█████████ | 304/338\n",
            "1/50: 100%|██████████| 338/338\n",
        ]

        emitted = filter_log_lines(
            raw_lines,
            progress_interval_sec=60.0,
            clock=lambda: next(timestamps),
        )
        assert emitted == [
            "1/50: 45%|████▌     | 152/338\n",
            "1/50: 90%|█████████ | 304/338\n",
            "1/50: 100%|██████████| 338/338\n",
        ]

    def test_rejects_negative_interval(self) -> None:
        with pytest.raises(ValueError, match="progress_interval_sec"):
            ProgressLogFilter(progress_interval_sec=-1.0)


class TestStreamSubprocessOutput:
    def test_streams_filtered_stdout_and_writes_clean_disk_log(self, tmp_path: Path) -> None:
        script = (
            "import sys\n"
            "print('START training config', flush=True)\n"
            "for i in range(1, 100):\n"
            "    sys.stdout.write(f'\\r1/50: {i:3d}% ━━━━──── {i}/100 10.0it/s')\n"
            "    sys.stdout.flush()\n"
            "sys.stdout.write('\\r1/50: 100% ━━━━━━━━ 100/100 10.0it/s\\n')\n"
            "print('pallet_truck  200  214  0.83  0.76  0.81  0.58', flush=True)\n"
            "print('WARNING: low disk space', file=sys.stderr, flush=True)\n"
        )
        stdout_buf = io.StringIO()
        log_file = tmp_path / "logs" / "train.log"

        result = stream_subprocess_output(
            [sys.executable, "-c", script],
            log_path=log_file,
            progress_interval_sec=60.0,
            output_stream=stdout_buf,
        )

        assert result.returncode == 0
        assert result.suppressed_lines >= 98
        assert log_file.is_file()

        streamed_text = stdout_buf.getvalue()
        disk_text = log_file.read_text(encoding="utf-8")
        assert streamed_text == disk_text

        assert "START training config" in disk_text
        assert "1/50: 100% ━━━━━━━━ 100/100 10.0it/s" in disk_text
        assert "pallet_truck  200  214  0.83  0.76  0.81  0.58" in disk_text
        assert "WARNING: low disk space" in disk_text
        assert "50/100" not in disk_text
        assert "99/100" not in disk_text

    def test_preserves_nonzero_exit_code_and_error_lines(self, tmp_path: Path) -> None:
        script = (
            "import sys\n"
            "print('1/50: 10% ━─── 10/100', flush=True)\n"
            "print('ERROR: simulated failure', file=sys.stderr, flush=True)\n"
            "sys.exit(2)\n"
        )
        stdout_buf = io.StringIO()
        log_file = tmp_path / "fail.log"

        result = stream_subprocess_output(
            [sys.executable, "-c", script],
            log_path=log_file,
            progress_interval_sec=60.0,
            output_stream=stdout_buf,
        )
        assert result.returncode == 2
        assert "ERROR: simulated failure" in stdout_buf.getvalue()
        assert "ERROR: simulated failure" in log_file.read_text(encoding="utf-8")
