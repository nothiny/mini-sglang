"""Reproducible experiment metadata and JSON result helpers."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import torch


def _command(args: list[str]) -> str | None:
    try:
        return subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _version(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "unknown"))


def _sha256_files(paths: Iterable[Path]) -> str | None:
    digest = hashlib.sha256()
    found = False
    for path in paths:
        if not path.exists():
            continue
        found = True
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest() if found else None


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or (_command(["uname", "-m"]) or "unknown")


def _memory_info() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
                values[f"{key.lower()}_bytes"] = int(value.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return values


def collect_environment(model: str | None = None) -> dict[str, Any]:
    """Collect immutable context needed to interpret one benchmark result."""

    commit = _command(["git", "rev-parse", "HEAD"])
    status = _command(["git", "status", "--porcelain"])
    gpu: dict[str, Any] = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu.update(
            {
                "name": props.name,
                "count": torch.cuda.device_count(),
                "total_memory_bytes": props.total_memory,
                "compute_capability": list(torch.cuda.get_device_capability(0)),
                "driver": _command(
                    [
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    ]
                ),
            }
        )

    model_info: dict[str, Any] | None = None
    if model:
        path = Path(model).expanduser().resolve()
        model_info = {"requested": model, "resolved": str(path), "exists": path.exists()}
        if path.is_dir():
            files = sorted(path.glob("*.safetensors"))
            model_info.update(
                {
                    "weight_files": len(files),
                    "weight_bytes": sum(item.stat().st_size for item in files),
                    "metadata_sha256": _sha256_files(
                        [path / "config.json", path / "model.safetensors.index.json"]
                    ),
                }
            )

    return {
        "timestamp_unix": time.time(),
        "command": sys.argv,
        "cwd": os.getcwd(),
        "git_commit": commit,
        "git_dirty": bool(status),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "memory": _memory_info(),
        "filesystem": {
            "path": os.getcwd(),
            "stat": _command(["findmnt", "-T", os.getcwd(), "-n", "-o", "SOURCE,FSTYPE"]),
            "available_bytes": os.statvfs(os.getcwd()).f_bavail
            * os.statvfs(os.getcwd()).f_frsize,
        },
        "gpu": gpu,
        "versions": {
            name: _version(name)
            for name in ("torch", "transformers", "flashinfer", "triton", "sgl_kernel")
        },
        "torch_cuda": torch.version.cuda,
        "model": model_info,
    }


def process_peak_rss_bytes() -> int:
    """Return this process' peak RSS (Linux reports ru_maxrss in KiB)."""

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value * 1024 if sys.platform.startswith("linux") else value)


def percentile(samples: Iterable[float], quantile: float) -> float | None:
    values = sorted(samples)
    if not values:
        return None
    index = round((len(values) - 1) * quantile)
    return values[index]


def write_json_result(path: str | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
