"""Bind a verified Gemini floor measurement to this runner, PC2 and calibration."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

from .gemini335 import transport


STAMP = "gemini_ground_pass.json"
VISION = "gemini_vision_pass.json"
BOARD = Path("/etc/machine-id")


def invalidate(logs):
    for name in (STAMP, VISION):
        (logs / name).unlink(missing_ok=True)


def config_id(config, calib, net_if):
    h = hashlib.sha256()
    for value in (BOARD.read_bytes().strip(), net_if.encode(), transport().encode(),
                  Path(config).read_bytes(), b"local:" + calib.read_bytes() if calib.is_file() else b"nominal"):
        if not value:
            raise ValueError("Missing board or camera configuration")
        h.update(len(value).to_bytes(8, "big"))
        h.update(value)
    for name in ("ground_gate.py", "deploy_g1_onboard.py", "depth_box_perception.py",
                 "kinematics_np.py", "gemini335.py", "gemini_shm.py"):
        h.update(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).digest())
    return h.hexdigest()


def within_limits(result):
    if not isinstance(result, dict) or result.get("valid") is not True:
        return False
    tilt, height = result.get("tilt_error_deg"), result.get("height_error_m")
    return (type(tilt) in (int, float) and type(height) in (int, float)
            and 0 <= tilt < 1.0 and abs(height) < 0.015)


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def record(logs, identity, result, run):
    if (result.get("camera") != "gemini335" or not within_limits(result)
            or result.get("written_local_calib") or not identity):
        raise RuntimeError("Gemini ground check did not pass")
    stamp = dict(passed=True, config=identity, run=run, checked_at=time.time(), camera="gemini335",
                 valid=True, tilt_error_deg=result["tilt_error_deg"], height_error_m=result["height_error_m"])
    atomic_write(logs / STAMP, json.dumps(stamp, indent=2, allow_nan=False))


def require(logs, config, calib, net_if):
    message = "STOP: run bash run_real.sh ground on this PC2 with the current Gemini calibration"
    try:
        stamp = json.loads((logs / STAMP).read_text(encoding="utf-8"))
        if (not within_limits(stamp) or stamp.get("passed") is not True or stamp.get("camera") != "gemini335"
                or not isinstance(stamp.get("run"), str) or not stamp["run"]
                or type(stamp.get("checked_at")) not in (int, float)
                or not math.isfinite(stamp["checked_at"]) or stamp["checked_at"] <= 0
                or stamp.get("config") != config_id(config, calib, net_if)):
            raise SystemExit(message)
    except (ValueError, OSError, OverflowError) as exc:
        raise SystemExit(message) from exc
