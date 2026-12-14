"""Run manifests shared by all result files."""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _git(args: list[str]) -> str:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def build_manifest(config: dict[str, Any], seeds: list[int], wall_seconds: float,
                   device: str = "cpu", data_sha256: str = "") -> dict[str, Any]:
    """Git SHA, dirty flag, host, device, library versions, threads, seeds, config hash."""
    cfg_json = json.dumps(config, sort_keys=True)
    return {
        "git_sha": _git(["rev-parse", "--short", "HEAD"]),
        "dirty": bool(_git(["status", "--porcelain"])),
        "host": socket.gethostname(),
        "device": device,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "config": config,
        "config_sha256": hashlib.sha256(cfg_json.encode()).hexdigest(),
        "data_sha256": data_sha256,
        "seeds": seeds,
        "wall_seconds": round(wall_seconds, 3),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_result(path: str | Path, manifest: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Write {manifest, metrics} as JSON; verify_claims.py reads this shape."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"manifest": manifest, "metrics": metrics}, indent=2))
