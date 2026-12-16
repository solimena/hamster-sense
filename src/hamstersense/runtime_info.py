"""Hardware and timing facts about the machine that ran an analysis. Measured or read from the OS; never estimated."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys


def _meminfo_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 2)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _nvidia_smi() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        if out.returncode != 0 or not out.stdout.strip():
            return None
        name, driver, mem = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"name": name, "driver": driver, "memory": mem}
    except Exception:  # noqa: BLE001
        return None


def hardware_info(device_requested: str | None = None) -> dict:
    """What the analysis ran on. ``torch`` is only READ if the process already loaded it (a real analysis always has); it is never imported here, so a
    demo or stand-in run, a report or an export never pays for it."""
    info: dict = {"device_requested": device_requested, "platform": platform.platform(), "cpu_count": os.cpu_count(), "ram_gb": _meminfo_gb(),
                  "nvidia_smi": _nvidia_smi(), "torch": None, "cuda_available": None, "cuda_device": None}  # fmt: skip
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            raise ImportError("torch is not loaded in this process")
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if info["cuda_available"]:
            info["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 - torch absent or broken: recorded as unknown, not guessed
        pass
    return info


def throughput(n_frames: int, width: int, height: int, inference_s: float, total_s: float) -> dict:
    """Frames per second and megapixels per second, from measured wall-clock seconds only."""
    def rate(x, s):
        return round(x / s, 3) if s and s > 0 else None

    return {"frames": n_frames, "inference_frames_per_s": rate(n_frames, inference_s), "inference_megapixels_per_s": rate(n_frames * width * height / 1e6, inference_s),
            "end_to_end_frames_per_s": rate(n_frames, total_s),
            "note": "wall-clock; inference time includes model loading and any first-use weight download"}  # fmt: skip
