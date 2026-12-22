"""Filtered live subprocess log streaming for Colab training without tqdm browser freezes."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_COMPLETE_PERCENT_RE = re.compile(r"(?<!\d)100%")
_BLOCK_BAR_RE = re.compile(r"[█▏▎▍▌▋▊▉]")


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI escape sequences from terminal output."""
    return _ANSI_ESCAPE_RE.sub("", text)


def is_progress_line(line: str) -> bool:
    """Return True when a line represents a tqdm or Ultralytics progress bar update."""
    clean = strip_ansi(line)
    if "%|" in clean or "──" in clean or "━━" in clean:
        return True
    return "%" in clean and bool(_BLOCK_BAR_RE.search(clean))


def is_progress_complete(line: str) -> bool:
    """Return True when a progress bar line reports 100% completion."""
    clean = strip_ansi(line)
    return bool(_COMPLETE_PERCENT_RE.search(clean))


@dataclass(frozen=True)
class StreamResult:
    """Outcome and line counters returned by `stream_subprocess_output`."""

    returncode: int
    emitted_lines: int
    suppressed_lines: int
    log_path: Path


class ProgressLogFilter:
    """Throttle intermediate tqdm progress updates while passing all meaningful log lines."""

    def __init__(
        self,
        *,
        progress_interval_sec: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if progress_interval_sec < 0.0:
            raise ValueError(f"progress_interval_sec must be >= 0.0, got {progress_interval_sec}")
        self.progress_interval_sec = float(progress_interval_sec)
        self._clock = clock
        self._last_progress_emit_time: float | None = None
        self._last_emitted_progress_line: str | None = None
        self._in_progress_block = False
        self.emitted_lines = 0
        self.suppressed_lines = 0

    def filter_line(self, raw_line: str) -> str | None:
        """Return a cleaned newline-terminated line to emit, or `None` to suppress it."""
        clean = strip_ansi(raw_line).rstrip("\r\n")

        if not clean.strip():
            if self._in_progress_block:
                self.suppressed_lines += 1
                return None
            self.emitted_lines += 1
            return "\n"

        if is_progress_line(clean):
            self._in_progress_block = True
            now = self._clock()

            if is_progress_complete(clean):
                if clean == self._last_emitted_progress_line:
                    self.suppressed_lines += 1
                    return None
                self._last_progress_emit_time = now
                self._last_emitted_progress_line = clean
                self.emitted_lines += 1
                return f"{clean}\n"

            if self._last_progress_emit_time is None:
                self._last_progress_emit_time = now
                if self.progress_interval_sec == 0.0:
                    self._last_emitted_progress_line = clean
                    self.emitted_lines += 1
                    return f"{clean}\n"
                self.suppressed_lines += 1
                return None

            if (now - self._last_progress_emit_time) >= self.progress_interval_sec:
                self._last_progress_emit_time = now
                self._last_emitted_progress_line = clean
                self.emitted_lines += 1
                return f"{clean}\n"

            self.suppressed_lines += 1
            return None

        self._in_progress_block = False
        self._last_emitted_progress_line = None
        self.emitted_lines += 1
        return f"{clean}\n"


def filter_log_lines(
    lines: Iterable[str],
    *,
    progress_interval_sec: float = 60.0,
    clock: Callable[[], float] = time.monotonic,
) -> list[str]:
    """Filter an iterable of raw log lines and return cleaned emitted lines."""
    log_filter = ProgressLogFilter(
        progress_interval_sec=progress_interval_sec,
        clock=clock,
    )
    emitted: list[str] = []
    for raw_line in lines:
        out_line = log_filter.filter_line(raw_line)
        if out_line is not None:
            emitted.append(out_line)
    return emitted


def stream_subprocess_output(
    cmd: Sequence[str],
    *,
    log_path: str | Path,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    progress_interval_sec: float = 60.0,
    output_stream: TextIO | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> StreamResult:
    """Run a subprocess with `PYTHONUNBUFFERED=1` and stream filtered lines to stdout and log."""
    resolved_log_path = Path(log_path)
    resolved_log_path.parent.mkdir(parents=True, exist_ok=True)

    merged_env = dict(os.environ if env is None else env)
    merged_env["PYTHONUNBUFFERED"] = "1"
    merged_env.setdefault("PYTHONIOENCODING", "utf-8")

    out_stream = sys.stdout if output_stream is None else output_stream
    log_filter = ProgressLogFilter(
        progress_interval_sec=progress_interval_sec,
        clock=clock,
    )

    with resolved_log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            filtered = log_filter.filter_line(raw_line)
            if filtered is not None:
                out_stream.write(filtered)
                out_stream.flush()
                log_handle.write(filtered)
                log_handle.flush()
        returncode = proc.wait()

    return StreamResult(
        returncode=returncode,
        emitted_lines=log_filter.emitted_lines,
        suppressed_lines=log_filter.suppressed_lines,
        log_path=resolved_log_path,
    )
