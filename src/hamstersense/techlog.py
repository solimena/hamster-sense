"""Keep third-party noise (pip, torch, TensorFlow, CUDA, tqdm, warnings) out of the consumer interface while retaining it in a technical log.

``quiet(log_path)`` redirects Python stdout/stderr, the ``logging`` root and ``warnings`` into a log file, and (best effort) the OS-level file
descriptors 1 and 2, which C libraries write to directly. The log file is kept next to the app root and is shown only in the expert section.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

MAX_LOG_BYTES = 2_000_000


@contextlib.contextmanager
def quiet(log_path: Path | str, title: str = ""):
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a", encoding="utf-8", errors="replace", buffering=1)
    f.write(f"\n===== {datetime.now(timezone.utc).isoformat(timespec='seconds')} {title} =====\n")
    handler = logging.StreamHandler(f)
    root = logging.getLogger()
    root.addHandler(handler)
    saved_fds: list[tuple[int, int]] = []
    try:
        for fd in (1, 2):
            try:
                saved_fds.append((fd, os.dup(fd)))
                os.dup2(f.fileno(), fd)
            except OSError:
                pass
        with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f), warnings.catch_warnings():
            warnings.simplefilter("default")
            warnings.showwarning = lambda m, c, fn, ln, file=None, line=None: f.write(f"{c.__name__}: {m} ({fn}:{ln})\n")
            yield path
    finally:
        for fd, dup in saved_fds:
            try:
                sys.stdout.flush() if fd == 1 else sys.stderr.flush()
            except Exception:  # noqa: BLE001
                pass
            os.dup2(dup, fd)
            os.close(dup)
        root.removeHandler(handler)
        f.close()


def read_log(log_path: Path | str, tail_bytes: int = 20000) -> str:
    p = Path(log_path)
    if not p.is_file():
        return ""
    data = p.read_bytes()
    return data[-tail_bytes:].decode("utf-8", errors="replace")
