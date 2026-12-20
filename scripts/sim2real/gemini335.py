"""Read-only Gemini 335 client for the existing PC2 g1_onboard_server."""
from __future__ import annotations

import base64
import http.client
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import gemini_shm
else:  # Standalone probe on PC2
    import gemini_shm


def _get(path):
    conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=0.25)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Gemini service HTTP {response.status}")
        return json.loads(response.read(4 * 1024 * 1024))
    finally:
        conn.close()


def _decode(encoded):
    buf = np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Gemini image decoding failed")
    return img


def transport():
    mode = os.environ.get("FUSION_GEMINI_TRANSPORT", "auto")
    if mode not in ("auto", "shm", "http"):
        raise ValueError("FUSION_GEMINI_TRANSPORT must be auto, shm or http")
    if mode == "auto":
        if os.name == "posix" and gemini_shm.default_path().exists():
            return "shm"
        return "http"
    return mode


class GeminiStream:
    """Keep the service's rectified color grid. Subsample both images identically."""

    def __init__(self, mode=None, path=None):
        self.mode = mode or transport()
        self.box = None
        if self.mode == "shm":
            self.box = gemini_shm.Mailbox(path)
        elif self.mode != "http":
            raise ValueError("Unknown Gemini transport")
        self.previous = None
        self.K = None
        self.skew_ms = None
        self.last_health = -1.0
        self.offset = None

    def close(self):
        if self.box is not None:
            self.box.close()

    def read(self, color=True):
        start = time.monotonic()
        if self.box is not None:
            frame = self.box.read(self.previous, color)
            if frame is None:
                return None
            stamp, captured, K, depth, rgb = frame
            return self._finish(stamp, K, depth, rgb, captured)
        if start - self.last_health >= 0.5:
            health = _get("/health")["cameras"]
            age = health["ages_sec"]["head_depth"]
            if (not health["head_rgb_ready"] or not health["head_depth_ready"]
                    or age is None or not 0 <= age < 0.15):
                raise RuntimeError("Gemini sensor stale or not ready")
            self.last_health = start
        payload = _get("/cameras/snapshot")
        return self.decode(payload, start, color)

    def decode(self, d, start, color=True):
        if (d.get("ok") is not True or d.get("head_source") != "gemini335"
                or d.get("head_depth_unit") != "mm"
                or d.get("head_depth_aligned_to") != "rectified_color"):
            raise ValueError("Expected Gemini 335 depth in mm aligned to rectified color")
        stamp = tuple(d[k] for k in ("head_seq", "head_rgb_timestamp_us", "head_depth_timestamp_us"))
        depth = _decode(d["ego_depth_png_b64"])
        if depth.shape != (480, 848) or depth.dtype != np.uint16 or not depth.any():
            raise ValueError("Expected nonempty 848x480 uint16 Gemini depth")
        rgb = None
        if color:
            bgr = _decode(d["ego_view_jpg_b64"])
            if bgr.shape != (480, 848, 3) or bgr.dtype != np.uint8:
                raise ValueError("Unexpected Gemini RGB profile")
            rgb = np.ascontiguousarray(bgr[::2, ::2, ::-1])
        return self._finish(stamp, d["head_K"], depth[::2, ::2], rgb, start)

    def _finish(self, stamp, K, depth, rgb, start):
        if any(type(v) is not int or v < 0 for v in stamp):
            raise ValueError("Invalid Gemini timestamps")
        if self.previous is not None:
            if stamp == self.previous:
                return None
            if any(a <= b for a, b in zip(stamp, self.previous)):
                raise ValueError("Gemini sequence or timestamp regression")
        self.skew_ms = abs(stamp[1] - stamp[2]) / 1000
        if self.skew_ms > 20:
            raise ValueError("Gemini RGB-D skew exceeds 20 ms")
        K = np.asarray(K, dtype=float)
        if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
                or not 0 < K[0, 2] < 848 or not 0 < K[1, 2] < 480
                or not np.allclose(K[2], [0, 0, 1]) or K[0, 1] or K[1, 0]
                or (self.K is not None and not np.allclose(K, self.K))):
            raise ValueError("Invalid or changed Gemini intrinsics")
        if not depth.any():
            raise ValueError("Empty Gemini depth")
        # Map device time to a conservative host time, never later than request start.
        device_sec = min(stamp[1:]) / 1e6
        delta = start - device_sec
        self.offset = delta if self.offset is None else min(self.offset, delta)
        captured = device_sec + self.offset
        if time.monotonic() - captured >= 0.20:
            raise RuntimeError("Gemini snapshot delayed")
        self.previous, self.K = stamp, K
        return depth.astype(np.float32) * 0.001, rgb, captured


def probe(out: Path, frames=120):
    """No DDS imports or writes. Save only head images, never wrist frames."""
    stream = GeminiStream()
    try:
        return _probe(stream, out, frames)
    finally:
        stream.close()


def _probe(stream, out, frames):
    start = time.monotonic()
    times, skews, valid, costs = [], [], [], []
    while len(times) < frames:
        if time.monotonic() - start > 15:
            raise RuntimeError("Insufficient fresh Gemini frames")
        t0 = time.monotonic()
        pair = stream.read()
        if pair is None:
            time.sleep(0.002)
            continue
        dep, rgb, _ = pair
        times.append(time.monotonic())
        costs.append((times[-1] - t0) * 1e3)
        skews.append(stream.skew_ms)
        valid.append(float(np.mean(dep > 0)))
    gaps = np.diff(times)
    rate = 1.0 / gaps.mean()
    for name, img in (("gemini_rgb.jpg", rgb[:, :, ::-1]),
                      ("gemini_depth_mm.png", np.rint(dep * 1000).astype(np.uint16))):
        if not cv2.imwrite(str(out / name), img):
            raise OSError(name)
    return dict(passed=bool(rate >= 15 and gaps.max() < 0.2 and min(valid) >= 0.1),
                transport=stream.mode, read_median_ms=float(np.median(costs)),
                read_p99_ms=float(np.percentile(costs, 99)),
                frames=frames, delivered_fps=float(rate), max_gap_ms=float(gaps.max()*1000),
                p99_gap_ms=float(np.percentile(gaps, 99)*1000), max_skew_ms=max(skews),
                mean_valid_fraction=float(np.mean(valid)), min_valid_fraction=min(valid),
                native_K=stream.K.tolist(), native_size=[848, 480], output_size=[424, 240],
                median_valid_depth_m=float(np.median(dep[dep > 0])))


if __name__ == "__main__":
    print(json.dumps(probe(Path.cwd()), indent=2))
