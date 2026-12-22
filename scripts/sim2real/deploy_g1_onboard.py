"""G1 deployment controller.

The startup blend keeps the grounded Tracker active. Autonomous planning requires
fresh perception, a confirmed initial box and a timely first plan. The TX worker
latches faults and attempts damping. A successful SDK write is not a device ACK.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import os
import select
from itertools import count
import signal
import socket
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np
import yaml

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real import ground_gate  # noqa: E402
from scripts.sim2real.depth_box_perception import (  # noqa: E402
    BoxDetectionResult,
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
    calibrate_d435_from_ground_plane,
)
from scripts.sim2real.fastlio_udp_bridge import unpack_lio_udp_packet  # noqa: E402
from scripts.sim2real.generator_numpy_runtime import (  # noqa: E402
    GENERATOR_TRT_ENGINES,
    NumpyDDIMGeneratorRuntime,
    TensorRT85EngineWrapper,
    load_onnxruntime_tracker_fn,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    G1NumpyKinematics,
    OnboardKinematicsState,
    build_d435_optical_to_torso,
    build_gemini_optical_to_torso,
    T_TORSO_GEMINI_LINK,
    T_TORSO_D435_LINK,
    build_joint_permutation,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
)
from scripts.sim2real.policy_runtime import (  # noqa: E402
    AsyncPlanner,
    PolicyRuntime,
    RuntimeConfig,
    RuntimeObservation,
)
from scripts.sim2real.pose_fusion_fsm import (  # noqa: E402
    BoxPoseFusionFSM,
    canonicalize_c4_quat_continuity,
)
from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard, compute_damping_kd_sdk  # noqa: E402
from scripts.sim2real.yoloe_pickup import CartonMasks  # noqa: E402


DEFAULT_CONFIG_YAML = _FUSION_ROOT / "sim2real" / "configs" / "g1edu_u2_v6_onboard.yaml"
LOCAL_CALIB_OVERRIDE_YAML = _FUSION_ROOT / "sim2real" / "configs" / "local_calib_override.yaml"


def load_onboard_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load `g1edu_u2_v6_onboard.yaml` as the single source of truth for onboard deployment."""
    p = Path(config_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Onboard YAML config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root (expected mapping) in: {p}")
    return data


def compute_gravity_in_wlio(
    proj_grav_pelvis: np.ndarray,
    kin_st: OnboardKinematicsState,
    lio_mapper: Mid360WorldMapper,
    T_wlio_mid_init: np.ndarray,
) -> np.ndarray:
    """Transform measured gravity `(proj_grav * 9.81)` from `pelvis` -> `torso` -> `mid_raw` -> `W_lio`."""
    g_pelvis = np.asarray(proj_grav_pelvis, dtype=np.float64).reshape(3) * 9.81
    g_torso = kin_st.torso_rot_pelvis.T @ g_pelvis
    g_mid_raw = lio_mapper.T_mid_raw_torso[:3, :3] @ g_torso
    return np.asarray(T_wlio_mid_init, dtype=np.float64)[:3, :3] @ g_mid_raw


def synchronize_target_quat_c4(
    raw_target_quat_w: np.ndarray,
    T_W_torso_init: np.ndarray,
    canon_box_quat_b_init: np.ndarray,
) -> np.ndarray:
    """Align world `target_quat_w` into the exact same C4 Z-symmetry branch as the canonicalized initial box pose."""
    R_w_box_canon = np.asarray(T_W_torso_init, dtype=np.float64)[:3, :3] @ quat_to_rotmat_np(canon_box_quat_b_init)
    box_quat_w_canon = rotmat_to_quat_np(R_w_box_canon)
    return canonicalize_c4_quat_continuity(np.asarray(raw_target_quat_w, dtype=np.float64), box_quat_w_canon)


def valid_start_box(det: BoxDetectionResult | None, kin: OnboardKinematicsState, spec: dict) -> bool:
    if det is None or not det.valid or not 0.40 <= det.confidence <= 1.0:
        return False
    x, y, z = kin.R_g_torso @ det.obj_pos_b
    limits = spec.get("safe_initial_workspace", {})
    xmin, xmax = limits.get("x_range_m", [0.35, 1.40])
    ymin, ymax = limits.get("y_range_m", [-0.50, 0.50])
    return bool(
        xmin <= x <= xmax and ymin <= y <= ymax
        and abs(z - kin.z_floor_in_g_torso - spec.get("rest_center_z_m", 0.14)) <= 0.08
        and np.isfinite(det.obj_ori_6d).all() and np.isfinite(det.obj_quat_b).all()
    )


def read_new_lio(sock: socket.socket, last_stamp: float) -> tuple[float, np.ndarray] | None:
    """Bound work per tick. Only a strictly newer source timestamp refreshes the local heartbeat."""
    latest = None
    for _ in range(64):
        try:
            raw, _ = sock.recvfrom(256)
        except BlockingIOError:
            break
        packet = unpack_lio_udp_packet(raw)
        if packet is not None and packet[0] > last_stamp:
            latest = packet
            last_stamp = packet[0]
    return latest


def drain_lio_socket(sock: socket.socket) -> float:
    """Discard queued UDP datagrams so startup never accepts stale preflight backlog."""
    last_stamp = -math.inf
    for _ in range(4096):
        try:
            raw, _ = sock.recvfrom(256)
        except BlockingIOError:
            break
        packet = unpack_lio_udp_packet(raw)
        if packet is not None and packet[0] > last_stamp:
            last_stamp = packet[0]
    return last_stamp


def wait_for_initial_lio_packet(
    lio_sock: socket.socket,
    timeout_sec: float = 3.0,
    *,
    drain_queued: bool = True,
) -> tuple[float, np.ndarray]:
    """Block during `PREFLIGHT_WAIT` until a fresh live `FAST-LIO2` UDP pose packet arrives."""
    min_stamp = drain_lio_socket(lio_sock) if drain_queued else -math.inf
    deadline = time.monotonic() + max(0.02, float(timeout_sec))
    while time.monotonic() < deadline:
        latest = read_new_lio(lio_sock, min_stamp)
        if latest is not None:
            return latest
        time.sleep(0.01)
    raise TimeoutError(
        f"PREFLIGHT BLOCK: No fresh `FAST-LIO2` UDP packet received within {timeout_sec:.1f}s! "
        "Launch `FAST-LIO2` + `fastlio_udp_bridge.py` (with `ROS_DOMAIN_ID=42`) before starting Level 4."
    )


# -----------------------------------------------------------------------------
# Asynchronous D435i Native Depth + Pure-Depth 3D Box Perception Thread (30Hz)
# -----------------------------------------------------------------------------

class RealSenseDepthThread:
    """Non-blocking 30Hz native depth capture AND background `DepthBoxEstimator.detect()` worker."""

    def __init__(
        self,
        width: int = 424,
        height: int = 240,
        fps: int = 30,
        fovy_deg: float = 58.0,
        box_estimator: DepthBoxEstimator | None = None,
        carton_masks: CartonMasks | Path | None = None,
        pickup_xy: np.ndarray | None = None,
        box_spec: dict | None = None,
        startup_frame_timeout_ms: int = 2500,
        steady_frame_timeout_ms: int = 200,
        ready_wait_timeout_sec: float = 4.0,
        rgb_warmup_frames: int = 45,
        drop_color_after_acquire: bool = True,
        acquisition_enabled: bool = True,
        allow_reacquire: bool = False,
        reacquire_loss_frames: int = 6,
        calib_file: Path | None = None,
        calib_xyz_m: Sequence[float] = (0.0, 0.0, 0.0),
        gemini_mode: bool = False,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.startup_frame_timeout_ms = max(200, int(startup_frame_timeout_ms))
        self.steady_frame_timeout_ms = max(50, int(steady_frame_timeout_ms))
        self.ready_wait_timeout_sec = max(0.2, float(ready_wait_timeout_sec))
        self.rgb_warmup_frames = max(0, int(rgb_warmup_frames))
        self.drop_color_after_acquire = bool(drop_color_after_acquire)
        self.allow_reacquire = bool(allow_reacquire)
        self.reacquire_loss_frames = max(1, int(reacquire_loss_frames))
        self.calib_file = None if calib_file is None else Path(calib_file)
        self.calib_xyz_m = tuple(float(v) for v in calib_xyz_m)
        self.gemini_mode = bool(gemini_mode)
        self.intr = DepthIntrinsics.from_fovy(self.width, self.height, fovy_deg=float(fovy_deg))
        self.lens_offset_in_link = (0.0, 0.0, 0.0)
        self.box_estimator = box_estimator
        self.carton_masks = carton_masks
        self.pickup_xy = pickup_xy
        self.box_spec = box_spec or {}
        self._focus: BoxDetectionResult | None = None
        self._agree = 0
        self._loss_streak = 0
        self._acquired = threading.Event()
        self._acquisition_enabled = threading.Event()
        if acquisition_enabled:
            self._acquisition_enabled.set()
        self._reacquire_blocked = threading.Event()
        self._reacquire_seq: int = 0
        self._ground_req_seq: int = 0
        self._ground_req: tuple[int, bool] | None = None
        self._ground_resp: tuple[int, dict[str, Any]] | None = None
        self._pending_calib_verify: dict[str, Any] | None = None
        self._rgb_warmup_done: int = 0
        self.color_stream_dropped: bool = False
        self._lock = threading.Lock()
        self._latest_kin: OnboardKinematicsState | None = None
        self._latest_prev_pos_b: np.ndarray | None = None
        self._latest_depth_m: np.ndarray | None = None
        self._latest_det: BoxDetectionResult | None = None
        self._latest_det_ms: float = 0.0
        self.error = ""
        self._raw_depth_frames: int = 0
        self._sync_missing_color: int = 0
        self._sync_domain_mismatch: int = 0
        self._sync_time_skew: int = 0
        self._last_domains: tuple[str, str] = ("", "")
        self._latest_seq: int = 0
        self.last_capture_sec = -math.inf
        self._frame_ready = threading.Event()
        self._worker_done = threading.Event()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def enable_acquisition(self) -> None:
        """Allow YOLOE carton acquisition once the robot is grounded and stationary."""
        self._acquisition_enabled.set()

    def set_reacquire_blocked(self, blocked: bool) -> None:
        """Suppress automatic YOLOE re-acquisition while hands clamp/carry the box in the near-chest blind zone."""
        if blocked:
            self._reacquire_blocked.set()
        else:
            self._reacquire_blocked.clear()

    def _reset_acquisition_state(self) -> None:
        self._focus = None
        self._agree = 0
        self._loss_streak = 0
        self._acquired.clear()

    def request_reacquire(self) -> None:
        """Force the perception worker back into full-frame YOLOE acquisition (e.g. after box relocation or resume)."""
        with self._lock:
            self._reacquire_seq += 1
            self._reset_acquisition_state()

    def request_ground_check(self, write_calib: bool = False) -> int:
        """Submit a non-blocking online floor-extrinsic verification (and optional 3-frame recalibration)."""
        with self._lock:
            self._ground_req_seq += 1
            req_id = self._ground_req_seq
            self._ground_req = (req_id, bool(write_calib))
            self._ground_resp = None
            self._pending_calib_verify = None
            return req_id

    def poll_ground_check(self) -> tuple[int, dict[str, Any]] | None:
        """Non-blocking poll of the latest online ground calibration/check result."""
        with self._lock:
            return self._ground_resp

    def _step_online_ground_check(self, dep_m: np.ndarray, kin_snap: OnboardKinematicsState) -> None:
        with self._lock:
            req = self._ground_req
            pending = self._pending_calib_verify
        if req is None and pending is None:
            return
        if self.box_estimator is None:
            return
        nominal_link = T_TORSO_GEMINI_LINK if self.gemini_mode else T_TORSO_D435_LINK
        build_pose = build_gemini_optical_to_torso if self.gemini_mode else build_d435_optical_to_torso
        camera_name = "gemini335" if self.gemini_mode else "d435i_depth"

        if pending is not None:
            rep_v = calibrate_d435_from_ground_plane(
                dep_m, self.intr, kin_snap, pending["candidate"], nominal_link=nominal_link
            )
            rep_dict = dict(vars(rep_v), camera=camera_name)
            if not ground_gate.within_limits(rep_dict):
                fail_out = dict(pending["out_dict"])
                fail_out["valid"] = False
                fail_out["recalib_failed"] = True
                fail_out["verification_error"] = {
                    "tilt_error_deg": rep_v.tilt_error_deg,
                    "height_error_m": rep_v.height_error_m,
                }
                with self._lock:
                    self._pending_calib_verify = None
                    self._ground_resp = (pending["req_id"], fail_out)
                return
            pending["checks"].append(
                {
                    "tilt_error_deg": float(rep_v.tilt_error_deg),
                    "height_error_m": float(rep_v.height_error_m),
                }
            )
            if len(pending["checks"]) < 3:
                return
            self.box_estimator.T_torso_opt = pending["candidate"]
            written_path = ""
            if self.calib_file is not None:
                self.calib_file.parent.mkdir(parents=True, exist_ok=True)
                ov_payload = {
                    "calib_delta_rpy_deg": [float(v) for v in pending["recommended"]],
                    "calib_delta_xyz_m": [float(v) for v in self.calib_xyz_m],
                }
                ground_gate.atomic_write(self.calib_file, yaml.safe_dump(ov_payload, sort_keys=False))
                written_path = str(self.calib_file)
            final_out = dict(rep_dict)
            final_out["recommended_calib_delta_rpy_deg"] = [float(v) for v in pending["recommended"]]
            final_out["verification"] = list(pending["checks"])
            final_out["recalibrated"] = True
            if written_path:
                final_out["written_local_calib"] = written_path
            with self._lock:
                self._pending_calib_verify = None
                self._ground_resp = (pending["req_id"], final_out)
            return

        assert req is not None
        req_id, write_calib = req
        with self._lock:
            self._ground_req = None
        rep = calibrate_d435_from_ground_plane(
            dep_m, self.intr, kin_snap, self.box_estimator.T_torso_opt, nominal_link=nominal_link
        )
        out_dict = dict(vars(rep), camera=camera_name)
        out_dict["recommended_calib_delta_rpy_deg"] = list(rep.recommended_calib_delta_rpy_deg)
        if write_calib and rep.valid:
            candidate = build_pose(
                calib_rpy_rad=tuple(math.radians(float(v)) for v in rep.recommended_calib_delta_rpy_deg),
                calib_xyz_m=self.calib_xyz_m,
            )
            with self._lock:
                self._pending_calib_verify = {
                    "req_id": req_id,
                    "candidate": candidate,
                    "recommended": list(rep.recommended_calib_delta_rpy_deg),
                    "checks": [],
                    "out_dict": out_dict,
                }
            return
        with self._lock:
            self._ground_resp = (req_id, out_dict)

    def update_kinematics(
        self,
        kin: OnboardKinematicsState,
        prev_obj_pos_b: np.ndarray | None = None,
    ) -> None:
        """Atomically publish the latest 50Hz kinematic snapshot to the background 30Hz perception worker."""
        prev_copy = None if prev_obj_pos_b is None else np.asarray(prev_obj_pos_b, dtype=np.float64).copy()
        with self._lock:
            self._latest_kin = kin
            self._latest_prev_pos_b = prev_copy

    def _acquire(
        self, dep_m: np.ndarray, rgb: np.ndarray, kin: OnboardKinematicsState,
    ) -> BoxDetectionResult | None:
        """Confirm one stationary, grounded carton on three independent RGB-D pairs."""
        if rgb is None or rgb.shape != (*dep_m.shape, 3):
            raise ValueError("Expected RGB aligned to the native depth grid")
        candidates = []
        for mask in self.carton_masks(rgb):
            if mask.shape != dep_m.shape:
                raise ValueError("RGB-D mask must match native depth")
            det = self.box_estimator.detect(np.where(mask, dep_m, 0.0), self.intr, kin)
            if not valid_start_box(det, kin, self.box_spec):
                continue
            xy = (kin.R_g_torso @ det.obj_pos_b)[:2]
            if self.pickup_xy is None or np.linalg.norm(xy - self.pickup_xy) <= 0.10:
                candidates.append(det)
        if len(candidates) != 1:
            self._agree = 0
            return None
        det = candidates[0]
        if not self._agree or np.linalg.norm(det.obj_pos_b - self._focus.obj_pos_b) > 0.03:
            self._focus = det
            self._agree = 0
        self._agree += 1
        return det if self._agree >= 3 else None

    def process_frame_once(
        self, dep_m: np.ndarray, rgb: np.ndarray | None = None, capture_sec: float | None = None,
    ) -> BoxDetectionResult | None:
        """Compute a detection, preserving receipt time rather than completion time."""
        if capture_sec is None:
            capture_sec = time.monotonic()
        with self._lock:
            kin_snap = self._latest_kin
            prev_pos_snap = self._latest_prev_pos_b

        det: BoxDetectionResult | None = None
        det_ms = 0.0
        if self.box_estimator is not None and kin_snap is not None:
            self._step_online_ground_check(dep_m, kin_snap)
            t0 = time.perf_counter()
            if self.carton_masks is not None and not self._acquired.is_set():
                if self._acquisition_enabled.is_set() and rgb is not None:
                    det = self._acquire(dep_m, rgb, kin_snap)
            elif self._focus is not None:
                det = self.box_estimator.track(dep_m, self.intr, kin_snap, self._focus, prev_pos_snap)
                if det.valid and det.confidence >= 0.35:
                    self._focus = det
                    self._loss_streak = 0
                elif self.allow_reacquire and not self._reacquire_blocked.is_set():
                    self._loss_streak += 1
                    if self._loss_streak >= self.reacquire_loss_frames:
                        self._reset_acquisition_state()
            else:
                det = self.box_estimator.detect(dep_m, self.intr, kin_snap, prev_obj_pos_b=prev_pos_snap)
            if det is not None:
                det.capture_sec = capture_sec
            det_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self._latest_depth_m = dep_m
            self._latest_det = det
            self._latest_det_ms = det_ms
            self.last_capture_sec = capture_sec
            self._latest_seq += 1
            if self.carton_masks is not None and det is not None and det.valid and not self._acquired.is_set():
                self._acquired.set()
            self._frame_ready.set()
        return det

    def start(self) -> None:
        import pyrealsense2 as rs  # type: ignore

        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        if self.carton_masks is not None:
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, self.fps)
            align = rs.align(rs.stream.depth)
        prof = pipe.start(cfg)
        d_sensor = prof.get_device().first_depth_sensor()
        depth_scale = float(d_sensor.get_depth_scale())

        d_stream = prof.get_stream(rs.stream.depth).as_video_stream_profile()
        rs_intr = d_stream.get_intrinsics()
        self.intr = DepthIntrinsics(
            width=int(rs_intr.width),
            height=int(rs_intr.height),
            fx=float(rs_intr.fx),
            fy=float(rs_intr.fy),
            cx=float(rs_intr.ppx),
            cy=float(rs_intr.ppy),
        )

        def _loop() -> None:
            nonlocal depth_scale
            last_depth = last_color = -1
            has_raw_frame = False
            color_active = self.carton_masks is not None
            warmup_left = self.rgb_warmup_frames if color_active else 0
            try:
                while not self._stop_evt.is_set():
                    wait_ms = self.steady_frame_timeout_ms if has_raw_frame else self.startup_frame_timeout_ms
                    frames = pipe.wait_for_frames(timeout_ms=wait_ms)
                    received = time.monotonic()
                    d_frame = frames.get_depth_frame()
                    if not d_frame:
                        continue
                    has_raw_frame = True
                    self._raw_depth_frames += 1
                    rgb = None
                    if color_active:
                        if d_frame.get_frame_number() <= last_depth:
                            continue
                        last_depth = d_frame.get_frame_number()
                        if not self._acquired.is_set():
                            color = frames.get_color_frame()
                            if not color or color.get_frame_number() <= last_color:
                                self._sync_missing_color += 1
                                continue
                            d_dom = d_frame.get_frame_timestamp_domain()
                            c_dom = color.get_frame_timestamp_domain()
                            if c_dom != d_dom:
                                self._sync_domain_mismatch += 1
                                self._last_domains = (str(d_dom), str(c_dom))
                                continue
                            if not abs(color.get_timestamp() - d_frame.get_timestamp()) <= 500.0 / self.fps:
                                self._sync_time_skew += 1
                                continue
                            last_color = color.get_frame_number()
                            if warmup_left > 0:
                                warmup_left -= 1
                                self._rgb_warmup_done += 1
                                with self._lock:
                                    self.last_capture_sec = received
                                    self._frame_ready.set()
                                continue
                            if not self._acquisition_enabled.is_set():
                                with self._lock:
                                    self.last_capture_sec = received
                                    self._frame_ready.set()
                                continue
                            aligned = align.process(frames).get_color_frame()
                            rgb = np.asanyarray(aligned.get_data())
                    dep_m = np.asanyarray(d_frame.get_data()).astype(np.float32) * depth_scale
                    self.process_frame_once(dep_m, rgb, received)
                    if color_active and self.drop_color_after_acquire and self._acquired.is_set():
                        # Drop the 640x480 RGB stream once carton acquisition completes so runtime
                        # depth tracking never stalls on Color sync/USB bandwidth.
                        pipe.stop()
                        cfg_depth = rs.config()
                        cfg_depth.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
                        prof_d = pipe.start(cfg_depth)
                        d_sensor = prof_d.get_device().first_depth_sensor()
                        depth_scale = float(d_sensor.get_depth_scale())
                        color_active = False
                        self.color_stream_dropped = True
                        has_raw_frame = False
                        last_depth = -1
            except Exception as exc:
                detail = str(exc).strip()
                self.error = (
                    f"camera_worker({type(exc).__name__}: {detail})"
                    if detail
                    else f"camera_worker({type(exc).__name__})"
                )
            finally:
                try:
                    pipe.stop()
                finally:
                    self._worker_done.set()

        self._start_worker(_loop, "d435_box_perception")

    def _start_worker(self, loop, name):
        self._worker_done.clear()
        self._thread = threading.Thread(target=loop, name=name, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + self.ready_wait_timeout_sec
        while not self._frame_ready.is_set():
            if self._worker_done.is_set() or self.error or time.monotonic() >= deadline:
                break
            self._frame_ready.wait(timeout=0.05)
        if not self._frame_ready.is_set():
            self.stop()
            if self.error:
                raise RuntimeError(self.error)
            if self._sync_domain_mismatch > 0:
                d_dom, c_dom = self._last_domains
                raise RuntimeError(
                    f"Camera RGB-D timestamp domain mismatch (depth={d_dom}, color={c_dom}, "
                    f"rejected={self._sync_domain_mismatch}/{self._raw_depth_frames}); "
                    "stop /dev/video* occupiers (e.g. videohub_pc4) and reconnect D435i"
                )
            if self._raw_depth_frames > 0:
                raise RuntimeError(
                    f"Camera delivered {self._raw_depth_frames} depth frames without valid synced RGB "
                    f"(missing_color={self._sync_missing_color}, time_skew={self._sync_time_skew})"
                )
            raise RuntimeError("Camera did not deliver a frame")

    def wait_for_carton(self, sdk, kin_engine: G1NumpyKinematics, timeout: float = 10.0) -> None:
        """Only called with LowState, before any motion takeover."""
        deadline = time.monotonic() + timeout
        while not self._acquired.wait(0.02):
            if self.error or time.monotonic() >= deadline:
                raise RuntimeError(self.error or "No unique, stable YOLOE carton in pickup area")
            _, q, _, quat, _ = sdk.read_state()
            self.update_kinematics(kin_engine.compute_state(q, pelvis_quat_wxyz=quat))

    def measure_tracking(self, sdk, kin_engine, frames=40):
        """Read-only post-acquisition timing with live kinematics, excluding YOLO."""
        start = time.monotonic()
        last = self.read_latest_detection()[0]
        compute, fractions, ages = [], [], []
        while len(compute) < frames:
            if self.error or time.monotonic() - start > 6:
                raise RuntimeError(self.error or "Timed out sampling Gemini tracking")
            rx, q, _, quat, _ = sdk.read_state()
            if sdk.fault_reason or time.monotonic() - rx > sdk.lowstate_timeout_sec:
                raise RuntimeError(sdk.fault_reason or "LowState expired during tracking")
            self.update_kinematics(kin_engine.compute_state(q, pelvis_quat_wxyz=quat))
            seq, det, ms = self.read_latest_detection()
            if seq != last:
                if seq != last + 1:
                    raise RuntimeError("Skipped a tracking sample during the read-only test")
                if det is None or not det.valid:
                    raise RuntimeError("Carton lost during read-only tracking test")
                last = seq
                compute.append(ms)
                fractions.append(det.roi_fraction)
                ages.append((time.monotonic() - det.capture_sec) * 1000.0)
            time.sleep(0.005)
        elapsed = time.monotonic() - start
        return dict(tracking_p99_ms=float(np.percentile(compute, 99)),
                    tracking_median_ms=float(np.median(compute)), tracking_frames=frames,
                    tracking_fps=frames / elapsed, tracking_age_p99_ms=float(np.percentile(ages, 99)),
                    roi_hits=sum(value < 1.0 for value in fractions),
                    mean_search_fraction=float(np.mean(fractions)))

    def require_carton(self, kin: OnboardKinematicsState, timeout: float) -> dict:
        _, det, _ = self.read_latest_detection()
        now = time.monotonic()
        if (not self._acquired.is_set() or camera_fault(self, now, timeout)
                or not valid_start_box(det, kin, self.box_spec) or det.capture_sec is None
                or not 0 <= now - det.capture_sec < timeout):
            raise RuntimeError("YOLOE pickup lost during depth confirmation")
        xyz = kin.R_g_torso @ det.obj_pos_b
        if self.pickup_xy is not None and np.linalg.norm(xyz[:2] - self.pickup_xy) > 0.10:
            raise RuntimeError("Confirmed carton left pickup area")
        xyz[2] -= kin.z_floor_in_g_torso
        print(f"[YOLOE] Confirmed pickup (forward, left, above floor) m: {xyz.round(3).tolist()}")
        axis = kin.R_g_torso @ quat_to_rotmat_np(det.obj_quat_b)[:, 0]
        yaw = math.degrees(math.atan2(axis[1], axis[0]))
        return {"center_m": xyz.tolist(), "long_axis_deg": (yaw + 90) % 180 - 90,
                "geometry_score": float(det.confidence), "frame_age_ms": (now - det.capture_sec) * 1000}

    def read_latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._latest_seq, (None if self._latest_depth_m is None else self._latest_depth_m.copy())

    def read_latest_detection(self) -> tuple[int, BoxDetectionResult | None, float]:
        """Non-blocking `< 0.01 ms` read of latest background `BoxDetectionResult` for the 50Hz control loop."""
        with self._lock:
            return self._latest_seq, self._latest_det, self._latest_det_ms

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class GeminiDepthThread(RealSenseDepthThread):
    """Shared frames stay in the reader. Only poses and detections cross processes."""

    def _consume(self, stream):
        acquiring = self.carton_masks is not None and not self._acquired.is_set()
        t0 = time.monotonic()
        pair = stream.read(color=acquiring)
        if pair is None:
            return False
        self.fetch_ms = (time.monotonic() - t0) * 1e3
        dep, rgb, captured = pair
        if not self._raw_depth_frames:
            k = stream.K / 2
            self.intr = DepthIntrinsics(424, 240, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        self._raw_depth_frames += 1
        with self._lock:
            has_ground_work = (self._ground_req is not None) or (self._pending_calib_verify is not None)
        if acquiring and (self._rgb_warmup_done < self.rgb_warmup_frames
                          or not self._acquisition_enabled.is_set()):
            self._rgb_warmup_done += 1
            self.last_capture_sec = captured
            if has_ground_work:
                with self._lock:
                    kin_snap = self._latest_kin
                if kin_snap is not None:
                    self._step_online_ground_check(dep, kin_snap)
        else:
            self.process_frame_once(dep, rgb, captured)
        return True

    def start(self):
        from scripts.sim2real.gemini335 import GeminiStream, transport
        if (self.width, self.height) != (424, 240):
            raise ValueError("Gemini requires the 424x240 output grid")
        mode = transport()
        print(f"[Gemini] transport={mode}")
        if self.box_estimator is not None:
            self._start_detection(mode)
            return

        # Ground calibration needs the raw map, but no detector or CUDA context.
        stream = GeminiStream(mode)
        def loop():
            try:
                while not self._stop_evt.is_set():
                    if not self._consume(stream):
                        self._stop_evt.wait(0.002)
            except Exception as exc:
                self.error = f"gemini_worker({type(exc).__name__}: {exc})"
            finally:
                stream.close()
                self._worker_done.set()

        self._start_worker(loop, "gemini335_ground")

    def _start_detection(self, mode):
        # Spawn instead of forking DDS/CUDA threads. Never send a GPU model or
        # block the control loop on IPC. LowState and control stay in this process.
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        config = dict(
            box_estimator=self.box_estimator,
            carton_masks=self.carton_masks,
            pickup_xy=self.pickup_xy,
            box_spec=self.box_spec,
            rgb_warmup_frames=self.rgb_warmup_frames,
            acquisition_enabled=self._acquisition_enabled.is_set(),
            allow_reacquire=self.allow_reacquire,
            reacquire_loss_frames=self.reacquire_loss_frames,
            calib_file=self.calib_file,
            calib_xyz_m=self.calib_xyz_m,
            gemini_mode=True,
        )
        proc = ctx.Process(target=_gemini_detect, args=(child, mode, config),
                           name="gemini335_detect", daemon=True)
        proc.start()
        child.close()
        self._process = proc
        self.ready_wait_timeout_sec = 20.0

        def relay():
            last_kin, enabled, last_blocked = None, False, False
            last_reacq_seq, last_greq_seq = 0, 0
            try:
                while not self._stop_evt.is_set():
                    with self._lock:
                        kin, hint = self._latest_kin, self._latest_prev_pos_b
                        reacq_seq = self._reacquire_seq
                        greq = self._ground_req
                        greq_seq = self._ground_req_seq
                    acquire = self._acquisition_enabled.is_set()
                    blocked = self._reacquire_blocked.is_set()
                    send_greq = greq if (greq is not None and greq_seq != last_greq_seq) else None
                    if (
                        kin is not last_kin
                        or acquire != enabled
                        or blocked != last_blocked
                        or reacq_seq != last_reacq_seq
                        or send_greq is not None
                    ):
                        parent.send((kin, hint, acquire, blocked, reacq_seq, send_greq))
                        last_kin, enabled, last_blocked = kin, acquire, blocked
                        last_reacq_seq = reacq_seq
                        if send_greq is not None:
                            last_greq_seq = greq_seq
                    if not parent.poll(0.004):
                        continue
                    packet = parent.recv()
                    if isinstance(packet, str):
                        raise RuntimeError(packet)
                    captured, seq, det, ms, locked, fetch_ms, gresp = packet
                    with self._lock:
                        self.last_capture_sec = captured
                        self._latest_seq, self._latest_det = seq, det
                        self._latest_det_ms = ms
                        self.fetch_ms = fetch_ms
                        if locked:
                            self._acquired.set()
                        elif self.allow_reacquire:
                            self._acquired.clear()
                        if gresp is not None:
                            self._ground_resp = gresp
                        self._frame_ready.set()
            except Exception as exc:
                if not self._stop_evt.is_set():
                    self.error = f"gemini_worker({type(exc).__name__}: {exc})"
            finally:
                parent.close()
                self._worker_done.set()

        self._start_worker(relay, "gemini335_results")

    def stop(self):
        super().stop()
        proc = getattr(self, "_process", None)
        if proc is not None:
            proc.join(timeout=1.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
            self._process = None


def _gemini_detect(conn, mode, config):
    from scripts.sim2real.gemini335 import GeminiStream
    stream = None
    try:
        if isinstance(config["carton_masks"], Path):
            config["carton_masks"] = CartonMasks(config["carton_masks"])
        worker = GeminiDepthThread(**config)
        stream = GeminiStream(mode)
        last_reacq_seq = 0
        last_sent_gresp_id = 0
        while True:
            while conn.poll():
                kin, hint, acquire, blocked, reacq_seq, greq = conn.recv()
                worker.update_kinematics(kin, hint)
                if acquire:
                    worker.enable_acquisition()
                worker.set_reacquire_blocked(blocked)
                if reacq_seq != last_reacq_seq:
                    last_reacq_seq = reacq_seq
                    worker.request_reacquire()
                if greq is not None:
                    req_id, write_calib = greq
                    with worker._lock:
                        worker._ground_req_seq = req_id
                        worker._ground_req = (req_id, bool(write_calib))
                        worker._ground_resp = None
                        worker._pending_calib_verify = None
            if not worker._consume(stream):
                time.sleep(0.002)
                continue
            gresp = worker.poll_ground_check()
            emit_gresp = None
            if gresp is not None and gresp[0] != last_sent_gresp_id:
                last_sent_gresp_id = gresp[0]
                emit_gresp = gresp
            conn.send((worker.last_capture_sec, worker._latest_seq, worker._latest_det,
                       worker._latest_det_ms, worker._acquired.is_set(), worker.fetch_ms, emit_gresp))
    except (BrokenPipeError, EOFError, ConnectionResetError):
        pass
    except Exception as exc:
        conn.send(f"{type(exc).__name__}: {exc}")
    finally:
        if stream is not None:
            stream.close()
        conn.close()


RealSenseBoxPerceptionThread = RealSenseDepthThread


def camera_fault(camera: RealSenseDepthThread, now: float, timeout: float) -> str:
    """A live camera may lose sight of the box in FK mode. A dead camera must never be ignored."""
    if camera.error:
        return camera.error
    age = now - camera.last_capture_sec
    return "camera_timeout" if not math.isfinite(age) or age >= timeout else ""


# -----------------------------------------------------------------------------
# Unitree SDK2 29-DoF Bridge (250Hz TX Watchdog + `mode_machine` + 0.5s Damping)
# -----------------------------------------------------------------------------

def probe_motion_switcher_readonly() -> str:
    """Read-only `MotionSwitcherClient.CheckMode()` diagnostic. Never calls `ReleaseMode()`."""
    try:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient  # type: ignore

        msc = MotionSwitcherClient()
        msc.SetTimeout(1.5)
        msc.Init()
        code, data = msc.CheckMode()
        if code == 0 and isinstance(data, dict) and isinstance(data.get("name"), str):
            return data["name"] or "idle"
        return f"check_failed(code={code})"
    except Exception as exc:
        return f"unavailable({type(exc).__name__})"


REMOTE_HEAD_0 = 0x55
REMOTE_HEAD_1 = 0x51
REMOTE_MASK_L2_B = 0x0220  # Unitree wireless_remote bitmask: L2 (0x0020) | B (0x0200)


class _SignalInterrupt(KeyboardInterrupt):
    """Raised on SIGTERM / SIGHUP so controller runs full damping hold and black-box logging."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _TerminalKeyReader:
    """Non-blocking single-key reader on Linux TTY (`o` E-Stop, `Enter`/`]` confirm ground). Disabled for dry runs."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = bool(enabled)
        self._fd: int | None = None
        self._old_attrs: Any = None

    def __enter__(self) -> "_TerminalKeyReader":
        if not self._enabled:
            return self
        try:
            if not sys.stdin.isatty():
                raise RuntimeError("Interactive terminal required")
            import termios
            import tty

            fd = sys.stdin.fileno()
            self._old_attrs = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            self._fd = fd
        except Exception:
            self._fd = None
            self._old_attrs = None
            raise RuntimeError("Cannot initialize operator terminal")
        return self

    def poll_key(self) -> str | None:
        if self._fd is None:
            return None
        ready, _, _ = select.select([self._fd], [], [], 0.0)
        if not ready:
            return None
        data = os.read(self._fd, 4096)
        if not data:
            raise RuntimeError("Operator terminal disconnected")
        if b"o" in data.lower():
            return "o"
        # Ignore pasted/batched confirmations. Require two distinct key events.
        return data.decode("ascii", errors="replace") if len(data) == 1 else "invalid"

    def __exit__(self, *_exc: Any) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
        self._fd = None
        self._old_attrs = None


def decode_wireless_remote_keys(raw: Any) -> tuple[bool, int]:
    """Decode 40-byte Unitree `wireless_remote` into `(valid_frame, key_mask)`.

    Returns `(False, 0)` when absent or all-zero (remote off), `(True, keys)` for header `0x55 0x51`,
    and `(False, -1)` for a non-zero malformed header.
    """
    if raw is None:
        return False, 0
    try:
        if len(raw) != 40:
            return False, -1
        b0, b1 = int(raw[0]) & 0xFF, int(raw[1]) & 0xFF
        if b0 == REMOTE_HEAD_0 and b1 == REMOTE_HEAD_1:
            return True, (int(raw[2]) & 0xFF) | ((int(raw[3]) & 0xFF) << 8)
        if b0 == 0 and b1 == 0:
            return False, 0
        return False, -1
    except (TypeError, ValueError, IndexError):
        return False, -1


def validate_lowstate_meta(
    mode_machine: int,
    mode_pr: int,
    motor_states: Sequence[int],
    *,
    expected_mode_machine: int | None = 5,
    expected_mode_pr: int | None = 0,
) -> None:
    """Validate hardware identity (`mode_machine`), parallel mode (`mode_pr`), and 29 joint fault flags."""
    if expected_mode_machine is not None and int(mode_machine) != int(expected_mode_machine):
        raise ValueError(f"unexpected_mode_machine({int(mode_machine)})")
    if expected_mode_pr is not None and int(mode_pr) != int(expected_mode_pr):
        raise ValueError(f"unexpected_mode_pr({int(mode_pr)})")
    if len(motor_states) < 29:
        raise ValueError("invalid_motor_states")
    for idx in range(29):
        st = int(motor_states[idx])
        if st != 0:
            raise ValueError(f"motor_fault(j{idx}=0x{st & 0xFFFFFFFF:08x})")


def require_idle_controller(msc: Any, release: bool, on_released: Any = None) -> None:
    """Fail closed if motion ownership cannot be positively confirmed."""
    def active() -> bool:
        code, data = msc.CheckMode()
        if code != 0 or not isinstance(data, dict) or not isinstance(data.get("name"), str):
            raise RuntimeError("Cannot verify MotionSwitcher state")
        return data["name"] != ""

    if not active():
        if on_released is not None:
            on_released()
        return
    if not release or msc.ReleaseMode()[0] != 0:
        raise RuntimeError("Native motion controller not released")
    if on_released is not None:
        on_released()
    for idx in range(20):
        if not active():
            return
        if idx < 19:
            time.sleep(0.005)
    raise RuntimeError("Native motion controller still active after release")


def validate_lowstate(q: np.ndarray, qd: np.ndarray, quat: np.ndarray, gyro: np.ndarray) -> None:
    if q.shape != (29,) or qd.shape != (29,):
        raise ValueError("invalid_joints")
    if not all(np.isfinite(x).all() for x in (q, qd, quat, gyro)):
        raise ValueError("nonfinite_lowstate")
    if quat.shape != (4,) or gyro.shape != (3,) or not 0.9 <= np.linalg.norm(quat) <= 1.1:
        raise ValueError("invalid_imu")


class UnitreeG1LowLevelBridge:
    """LowState subscription, controller handoff and a single hardware TX worker."""

    def __init__(
        self,
        network_interface: str = "eth0",
        dry_run: bool = False,
        default_q_sdk: np.ndarray | None = None,
        kd_nominal_sdk: np.ndarray | None = None,
        damping_kd_scale: float = 1.25,
        damping_kd_sdk: np.ndarray | None = None,
        tx_hz: float = 250.0,
        cmd_watchdog_timeout_sec: float = 0.050,
        expected_mode_machine: int | None = 5,
        expected_mode_pr: int | None = 0,
        max_consecutive_crc_errors: int = 3,
        lowstate_timeout_sec: float = 0.040,
    ) -> None:
        self.network_interface = network_interface
        self.dry_run = bool(dry_run)
        self.tx_hz = max(50.0, float(tx_hz))
        self.cmd_watchdog_timeout_sec = max(0.015, float(cmd_watchdog_timeout_sec))
        self._damping_kd_scale = float(damping_kd_scale)
        self.expected_mode_machine = None if expected_mode_machine is None else int(expected_mode_machine)
        self.expected_mode_pr = None if expected_mode_pr is None else int(expected_mode_pr)
        self._max_consec_crc_errors = max(1, int(max_consecutive_crc_errors))

        self._lock = threading.Lock()
        self._tx_hw_lock = threading.Lock()
        self._ingest_lock = threading.Lock()  # Lock order: TX hardware -> ingest -> state.
        self._q_sdk = (
            np.zeros(29, dtype=np.float64)
            if default_q_sdk is None
            else np.asarray(default_q_sdk, dtype=np.float64).reshape(29).copy()
        )
        self._qd_sdk = np.zeros(29, dtype=np.float64)
        self._quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._gyro = np.zeros(3, dtype=np.float64)
        self._mode_machine: int = 5 if self.dry_run else 0
        self._last_rx_sec = time.monotonic()
        self._last_rx_tick: int | None = None
        self._latest_raw_msg: Any = None
        self._latest_raw_rx_sec: float = 0.0
        self._raw_rx_seq: int = 0
        self._ingested_rx_seq: int = 0
        self.lowstate_timeout_sec = float(lowstate_timeout_sec)
        if not math.isfinite(self.lowstate_timeout_sec) or self.lowstate_timeout_sec <= 0:
            raise ValueError("Invalid LowState timeout")
        self._remote_valid = False
        self._validated_keys = None
        self._remote_keys: int = 0
        self._remote_header_bad: bool = False
        self.crc_error_count: int = 0
        self._consec_crc_errors: int = 0
        self.stale_tick_count: int = 0

        self._kd_nominal_sdk = (
            np.full(29, 2.0, dtype=np.float64)
            if kd_nominal_sdk is None
            else np.asarray(kd_nominal_sdk, dtype=np.float64).reshape(29).copy()
        )
        self._damping_kd_sdk = (
            compute_damping_kd_sdk(self._kd_nominal_sdk, damping_kd_scale=self._damping_kd_scale)
            if damping_kd_sdk is None
            else np.asarray(damping_kd_sdk, dtype=np.float64).reshape(29).copy()
        )
        self._cmd_q = self._q_sdk.copy()
        self._cmd_kp = np.zeros(29, dtype=np.float64)
        self._cmd_kd = self._damping_kd_sdk.copy()
        self._last_cmd_refresh_sec: float = 0.0
        self._lowstate_connected = False
        self._publisher_ready = False
        self._lowcmd_active = False
        self._cmd_armed = False
        self._damping_latched = False
        self._watchdog_tripped = False
        self.fault_reason = ""
        self.write_failures = 0
        self.last_success_sec = 0.0
        self._first_command_sec = 0.0
        if (not np.isfinite(self._kd_nominal_sdk).all() or not np.isfinite(self._damping_kd_sdk).all() or
                np.any(self._damping_kd_sdk <= 0) or
                not np.isfinite([tx_hz, cmd_watchdog_timeout_sec, self._damping_kd_scale]).all()):
            raise ValueError("Invalid damping metadata")

        self.tx_packet_count: int = 0
        self.damping_packet_count: int = 0
        self.last_tx_mode_machine: int = 0
        self.last_tx_kp_sdk: np.ndarray = np.zeros(29, dtype=np.float64)
        self.last_tx_kd_sdk: np.ndarray = np.zeros(29, dtype=np.float64)

        self._sub: Any = None
        self._sub_polling: bool = False
        self._sdk_pub: Any = None
        self._sdk_cmd: Any = None
        self._crc_fn: Any = None
        self._lowstate_crc_fn: Any = None
        self._tx_stop_evt = threading.Event()
        self._tx_thread: threading.Thread | None = None

    def _latch_fault(self, reason: str) -> None:
        with self._lock:
            self.fault_reason = self.fault_reason or reason
            self._damping_latched = True

    def _on_raw_lowstate(self, msg: Any, now: float | None = None) -> None:
        """Latch remote faults on receipt. Actual actuation also depends on TX and DDS."""
        rx_now = time.monotonic() if now is None else float(now)
        valid_rem, keys = decode_wireless_remote_keys(getattr(msg, "wireless_remote", None))
        with self._lock:
            self._latest_raw_msg = msg
            self._latest_raw_rx_sec = rx_now
            self._raw_rx_seq += 1
            self._remote_valid = valid_rem
            if valid_rem:
                self._remote_keys = keys
                self._remote_header_bad = False
                if (keys & REMOTE_MASK_L2_B) == REMOTE_MASK_L2_B:
                    self.fault_reason = self.fault_reason or "remote_estop_l2_b"
                    self._damping_latched = True
            else:
                self._remote_header_bad = keys == -1
                if self._cmd_armed:
                    self.fault_reason = self.fault_reason or "remote_invalid"
                    self._damping_latched = True

    def _ingest_latest_msg(self) -> bool:
        """Serialize validation of the latest staged LowState across control and TX."""
        with self._ingest_lock:
            from scripts.sim2real.kinematics_np import quat_normalize_np

            if self._sub_polling and self._sub is not None:
                polled = self._sub.Read(0.005)
                if polled is not None:
                    self._on_raw_lowstate(polled)

            with self._lock:
                msg = self._latest_raw_msg
                rx_now = self._latest_raw_rx_sec
                seq = self._raw_rx_seq
                if msg is None or seq == self._ingested_rx_seq:
                    return False

            # 1. CRC32 integrity verification on the consumed sample (avoids 1kHz Python pack overhead / GIL contention).
            if self._lowstate_crc_fn is not None and hasattr(msg, "crc"):
                try:
                    calc_crc = int(self._lowstate_crc_fn(msg)) & 0xFFFFFFFF
                    msg_crc = int(msg.crc) & 0xFFFFFFFF
                    crc_ok = calc_crc == msg_crc
                except Exception:
                    crc_ok = False
                if not crc_ok:
                    with self._lock:
                        self._ingested_rx_seq = seq
                        self.crc_error_count += 1
                        self._consec_crc_errors += 1
                        if self._consec_crc_errors >= self._max_consec_crc_errors:
                            self.fault_reason = self.fault_reason or "lowstate_crc_error"
                            self._damping_latched = True
                    return False
                with self._lock:
                    self._consec_crc_errors = 0

            # 2. Strictly advancing 1ms `tick` freshness guard (rejects replayed/frozen PC1 frames).
            tick_val: int | None = None
            if hasattr(msg, "tick"):
                try:
                    tick_val = int(msg.tick) & 0xFFFFFFFF
                except (TypeError, ValueError, OverflowError):
                    self._latch_fault("invalid_lowstate_tick")
                    with self._lock:
                        self._ingested_rx_seq = seq
                    return False
                with self._lock:
                    prev_tick = self._last_rx_tick
                if prev_tick is not None:
                    delta = (tick_val - prev_tick) & 0xFFFFFFFF
                    if delta == 0 or delta >= 0x80000000:
                        with self._lock:
                            self._ingested_rx_seq = seq
                            self.stale_tick_count += 1
                        return False

            # 3. Extract and validate 29 joints, IMU, hardware mode metadata, and per-motor fault flags.
            try:
                q = np.array([msg.motor_state[i].q for i in range(29)], dtype=np.float64)
                qd = np.array([msg.motor_state[i].dq for i in range(29)], dtype=np.float64)
                motor_states = [int(msg.motor_state[i].motorstate) for i in range(29)]
                raw_quat = np.asarray(msg.imu_state.quaternion, dtype=np.float64)
                gyro = np.asarray(msg.imu_state.gyroscope, dtype=np.float64).copy()
                mode_m = int(msg.mode_machine)
                mode_pr = int(msg.mode_pr)
                validate_lowstate(q, qd, raw_quat, gyro)
                validate_lowstate_meta(
                    mode_m,
                    mode_pr,
                    motor_states,
                    expected_mode_machine=self.expected_mode_machine,
                    expected_mode_pr=self.expected_mode_pr,
                )
            except (IndexError, TypeError, AttributeError, ValueError, OverflowError) as exc:
                detail = str(exc).strip()
                self._latch_fault(detail or "invalid_lowstate")
                with self._lock:
                    self._ingested_rx_seq = seq
                return False  # Keep the last finite sample for damping.

            valid, keys = decode_wireless_remote_keys(getattr(msg, "wireless_remote", None))
            quat = quat_normalize_np(raw_quat)
            with self._lock:
                self._validated_keys = keys if valid else None
                self._q_sdk = q
                self._qd_sdk = qd
                self._quat_wxyz = quat
                self._gyro = gyro
                self._mode_machine = mode_m
                self._last_rx_tick = tick_val
                self._last_rx_sec = rx_now
                self._ingested_rx_seq = seq
            return True

    def connect_lowstate(self) -> None:
        """Subscribe to `rt/lowstate` without touching `MotionSwitcher` or publishing `rt/lowcmd`."""
        if self._lowstate_connected:
            return
        if self.dry_run:
            with self._lock:
                self._last_rx_sec = time.monotonic()
                self._lowstate_connected = True
            return

        from cyclonedds.qos import Policy, Qos  # type: ignore
        from unitree_sdk2py.core.channel import ChannelFactory, ChannelFactoryInitialize  # type: ignore
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # type: ignore
        from unitree_sdk2py.utils.crc import CRC  # type: ignore

        ChannelFactoryInitialize(0, self.network_interface)
        self._lowstate_crc_fn = CRC().Crc
        # Poll KeepLast(1) on demand (50Hz) instead of registering a 500Hz Python callback
        # that deserializes LowState_ twice across two threads and starves the Python GIL.
        ch = ChannelFactory().CreateChannel("rt/lowstate", LowState_)
        ch.SetReader(Qos(Policy.History.KeepLast(1)), None, 0)
        self._sub = ch
        self._sub_polling = True
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < 2.0:
            self._ingest_latest_msg()
            with self._lock:
                if self.fault_reason:
                    raise RuntimeError(self.fault_reason)
                if self._last_rx_sec > t_wait:
                    self._lowstate_connected = True
                    return
            time.sleep(0.01)
        raise TimeoutError(f"No valid `rt/lowstate` received on '{self.network_interface}' within 2.0 s.")

    def _check_input_locked(self, now: float, *, idle: bool) -> int:
        if self.fault_reason:
            raise RuntimeError(self.fault_reason)
        if not self._remote_valid or self._validated_keys is None:
            raise RuntimeError("remote_invalid")
        if not 0 <= now - self._last_rx_sec <= self.lowstate_timeout_sec:
            raise RuntimeError("lowstate_expired")
        if idle and (self._remote_keys or self._validated_keys):
            raise RuntimeError("remote_pressed")
        return self._validated_keys

    def check_input(self, *, idle: bool = True) -> int:
        self._ingest_latest_msg()
        with self._lock:
            return self._check_input_locked(time.monotonic(), idle=idle)

    def _mark_lowcmd_active(self) -> None:
        self._lowcmd_active = True

    def activate_lowcmd(
        self,
        release_motion_switcher: bool = False,
        *,
        initial_hold_kp_sdk: np.ndarray | None = None,
        initial_hold_kd_sdk: np.ndarray | None = None,
    ) -> None:
        """Initialize `rt/lowcmd` publisher BEFORE releasing `MotionSwitcher`, eliminating any unprotected handoff gap."""
        if self._lowcmd_active:
            return
        if not self._lowstate_connected:
            self.connect_lowstate()

        if not self.dry_run:
            self._ingest_latest_msg()
        if self.fault_reason:
            raise RuntimeError(self.fault_reason)
        if not self.dry_run:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient  # type: ignore
            from unitree_sdk2py.core.channel import ChannelPublisher  # type: ignore
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_  # type: ignore
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_  # type: ignore
            from unitree_sdk2py.utils.crc import CRC  # type: ignore

            # Prepare CRC, message buffer and DDS publisher FIRST (zero packets sent yet).
            # If publisher initialization fails, native MotionSwitcher ownership remains untouched!
            self._crc_fn = CRC().Crc
            self._sdk_cmd = unitree_hg_msg_dds__LowCmd_()
            self._sdk_cmd.mode_pr = 0
            self._sdk_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self._sdk_pub.Init()
            self._publisher_ready = True

            msc = MotionSwitcherClient()
            msc.SetTimeout(3.0)
            msc.Init()
            self.check_input()
            require_idle_controller(msc, release_motion_switcher, on_released=self._mark_lowcmd_active)
            # CheckMode/ReleaseMode can block. Never arm with the pre-RPC snapshot.
            deadline = time.monotonic() + self.lowstate_timeout_sec
            while not self._ingest_latest_msg():
                if self.fault_reason or time.monotonic() >= deadline:
                    raise RuntimeError(self.fault_reason or "no_fresh_lowstate_after_handoff")
                time.sleep(0.001)
            with self._lock:
                self._check_input_locked(time.monotonic(), idle=True)
        else:
            self._publisher_ready = True

        self._lowcmd_active = True
        if initial_hold_kp_sdk is not None or initial_hold_kd_sdk is not None:
            # Arm immediate posture/damping hold right after release so there is zero gap before the 50Hz loop ticks.
            with self._lock:
                if not self.dry_run:
                    self._check_input_locked(time.monotonic(), idle=True)
                self._cmd_q = self._q_sdk.copy()
                self._cmd_kp = (
                    np.zeros(29, dtype=np.float64)
                    if initial_hold_kp_sdk is None
                    else np.asarray(initial_hold_kp_sdk, dtype=np.float64).reshape(29).copy()
                )
                self._cmd_kd = (
                    self._damping_kd_sdk.copy()
                    if initial_hold_kd_sdk is None
                    else np.asarray(initial_hold_kd_sdk, dtype=np.float64).reshape(29).copy()
                )
                now_arm = time.monotonic()
                self._last_cmd_refresh_sec = now_arm
                self._first_command_sec = now_arm
                self._cmd_armed = True
            self._write_lowcmd_once()

        self._tx_stop_evt.clear()
        tx_dt = 1.0 / self.tx_hz

        def _tx_loop() -> None:
            while not self._tx_stop_evt.is_set():
                t0 = time.monotonic()
                try:
                    self._write_lowcmd_once()
                except Exception as exc:
                    self._latch_fault(f"tx_exception({type(exc).__name__})")
                rem = tx_dt - (time.monotonic() - t0)
                if rem > 0.0:
                    self._tx_stop_evt.wait(rem)

        self._tx_thread = threading.Thread(target=_tx_loop, name="g1_lowcmd_250hz_tx", daemon=True)
        self._tx_thread.start()

    def start(self, release_motion_switcher: bool = False, read_only: bool = False) -> None:
        self.connect_lowstate()
        if not read_only:
            self.activate_lowcmd(release_motion_switcher=release_motion_switcher)

    def _write_lowcmd_once(self) -> None:
        with self._tx_hw_lock:
            if not self.dry_run:
                with self._lock:
                    need_refresh = (
                        self._cmd_armed and not self._damping_latched
                        and (self._sub_polling or self._raw_rx_seq != self._ingested_rx_seq)
                        and time.monotonic() - self._last_rx_sec > 0.5 * self.lowstate_timeout_sec
                    )
                if need_refresh:
                    self._ingest_latest_msg()
            with self._lock:
                if not self._cmd_armed:
                    return
                now = time.monotonic()
                if not self.dry_run and not self._damping_latched:
                    try:
                        self._check_input_locked(now, idle=self.tx_packet_count == 0)
                    except RuntimeError as exc:
                        self.fault_reason = self.fault_reason or str(exc)
                        self._damping_latched = True
                is_stale = (now - self._last_cmd_refresh_sec) > self.cmd_watchdog_timeout_sec
                if self._damping_latched or is_stale:
                    if is_stale and not self._damping_latched:
                        self._watchdog_tripped = True
                        self._damping_latched = True
                        self.fault_reason = self.fault_reason or "command_watchdog"
                    q_out = np.where(np.isfinite(self._q_sdk), self._q_sdk, 0.0)
                    kp_out = np.zeros(29, dtype=np.float64)
                    kd_out = self._damping_kd_sdk.copy()
                    is_damping_pkt = True
                else:
                    q_out = self._cmd_q.copy()
                    kp_out = self._cmd_kp.copy()
                    kd_out = self._cmd_kd.copy()
                    is_damping_pkt = bool(np.all(kp_out == 0.0))

                mode_machine = int(self._mode_machine)
                if self.dry_run:
                    if is_damping_pkt:
                        self._qd_sdk = self._qd_sdk * 0.85
                    else:
                        alpha = min(0.35, 10.0 / self.tx_hz)
                        self._qd_sdk = (q_out - self._q_sdk) * 10.0
                        self._q_sdk = self._q_sdk + alpha * (q_out - self._q_sdk)

            if not all(np.isfinite(v).all() for v in (q_out, kp_out, kd_out)):
                self._latch_fault("nonfinite_tx")
                return
            if not self.dry_run:
                cmd = self._sdk_cmd
                cmd.mode_machine = mode_machine
                cmd.mode_pr = 0
                for i in range(29):
                    m = cmd.motor_cmd[i]
                    m.mode = 1
                    m.q = float(q_out[i])
                    m.dq = 0.0
                    m.kp = float(kp_out[i])
                    m.kd = float(kd_out[i])
                    m.tau = 0.0
                cmd.crc = self._crc_fn(cmd)
                if not self._sdk_pub.Write(cmd):
                    self.write_failures += 1
                    self._latch_fault("dds_write_failed")
                    return

            with self._lock:
                self.last_success_sec = time.monotonic()
                self.tx_packet_count += 1
                self.damping_packet_count += int(is_damping_pkt)
                self.last_tx_mode_machine = mode_machine
                self.last_tx_kp_sdk = kp_out.copy()
                self.last_tx_kd_sdk = kd_out.copy()

    def read_state(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.dry_run:
            self._ingest_latest_msg()
        with self._lock:
            if self.dry_run:
                self._last_rx_sec = time.monotonic()
            return (
                self._last_rx_sec,
                self._q_sdk.copy(),
                self._qd_sdk.copy(),
                self._quat_wxyz.copy(),
                self._gyro.copy(),
            )

    @property
    def remote_keys(self) -> int:
        with self._lock:
            return int(self._remote_keys)

    @property
    def remote_header_bad(self) -> bool:
        with self._lock:
            return bool(self._remote_header_bad)

    @property
    def mode_machine(self) -> int:
        with self._lock:
            return int(self._mode_machine)

    def send_command(self, q_sdk: np.ndarray, kp_sdk: np.ndarray, kd_sdk: np.ndarray) -> None:
        with self._lock:
            if not all(np.isfinite(x).all() for x in (q_sdk, kp_sdk, kd_sdk)):
                self._damping_latched = True
                self.fault_reason = self.fault_reason or "invalid_command"
            if (self._cmd_armed and not self._damping_latched and
                    time.monotonic() - self._last_cmd_refresh_sec > self.cmd_watchdog_timeout_sec):
                self._watchdog_tripped = self._damping_latched = True
                self.fault_reason = self.fault_reason or "command_watchdog"
            self._cmd_q = np.asarray(q_sdk, dtype=np.float64).reshape(29).copy()
            self._cmd_kp = np.asarray(kp_sdk, dtype=np.float64).reshape(29).copy()
            self._cmd_kd = np.asarray(kd_sdk, dtype=np.float64).reshape(29).copy()
            self._last_cmd_refresh_sec = time.monotonic()
            if not self._cmd_armed:
                self._first_command_sec = self._last_cmd_refresh_sec
            self._cmd_armed = True
        # Hardware writes have a single owner. Do not block the control loop on DDS.
        if self.dry_run or self._tx_thread is None:
            self._write_lowcmd_once()
        elif not self._tx_thread.is_alive():
            self._latch_fault("tx_thread_stopped")
        elif time.monotonic() - (self.last_success_sec or self._first_command_sec) > self.cmd_watchdog_timeout_sec:
            self._latch_fault("tx_stalled")

    def enter_damping_and_hold(self, duration_sec: float = 0.5) -> int:
        """Attempt a damping hold. Return the number of writes accepted locally."""
        with self._lock:
            self._damping_latched = True
        self._tx_stop_evt.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=0.5)
            if self._tx_thread.is_alive():
                self._latch_fault("tx_blocked_during_shutdown")
                return 0
            self._tx_thread = None

        if not self._lowcmd_active or (not self.dry_run and self._sdk_pub is None):
            return 0

        with self._lock:
            self._damping_latched = True
            self._cmd_armed = True

        n_frames = max(1, int(round(max(0.0, float(duration_sec)) * self.tx_hz)))
        tx_dt = 1.0 / self.tx_hz
        start_damping_cnt = self.damping_packet_count
        for idx in range(n_frames):
            try:
                self._write_lowcmd_once()
            except Exception as exc:
                self._latch_fault(f"damping_tx_exception({type(exc).__name__})")
            if idx + 1 < n_frames and duration_sec > 0.0:
                time.sleep(tx_dt)
        return self.damping_packet_count - start_damping_cnt

    def stop(self) -> None:
        self._tx_stop_evt.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=0.5)
            self._tx_thread = None
        if self._sub is not None:
            try:
                if hasattr(self._sub, "CloseReader"):
                    self._sub.CloseReader()
                elif hasattr(self._sub, "Close"):
                    self._sub.Close()
            except Exception:
                pass
            self._sub = None
            self._sub_polling = False

    def hold_damping_until_enter(self) -> int:
        """Keep sending pure damping (kp=0, kd>=floor) in debug mode until operator presses Enter."""
        if self.dry_run or not self._lowcmd_active or not sys.stdin.isatty():
            return 0
        with self._lock:
            self._damping_latched = True
            self._cmd_armed = True
        tx_dt = 1.0 / self.tx_hz
        start_cnt = self.damping_packet_count
        print(
            "\n[G1 Onboard] 已进入调试纯阻尼保持模式（kp=0 持续阻尼，不切回原厂）。"
            "确认机器人已挂稳/放妥后，按 [Enter]（或 Ctrl+C）停止阻尼并退出...",
            flush=True,
        )
        fd = sys.stdin.fileno()
        try:
            import termios
            termios.tcflush(fd, termios.TCIFLUSH)
        except Exception:
            pass
        try:
            while True:
                t0 = time.monotonic()
                try:
                    self._write_lowcmd_once()
                except Exception:
                    pass
                rem = max(0.001, tx_dt - (time.monotonic() - t0))
                ready, _, _ = select.select([fd], [], [], rem)
                if ready:
                    data = os.read(fd, 4096)
                    if not data or b"\n" in data or b"\r" in data:
                        break
        except KeyboardInterrupt:
            pass
        return self.damping_packet_count - start_cnt


# -----------------------------------------------------------------------------
# Model Loader Supporting Exported ONNX/TRT8.5 Bundle OR Local PyTorch Fallback
# -----------------------------------------------------------------------------

def _load_onnxruntime_generator_fns(enc_onnx: Path, den_onnx: Path):
    import onnxruntime as ort  # type: ignore

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    enc_sess = ort.InferenceSession(str(enc_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    den_sess = ort.InferenceSession(str(den_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    def _encode(nobs_flat: np.ndarray) -> np.ndarray:
        return enc_sess.run(["cond"], {"nobs_flat": np.asarray(nobs_flat, dtype=np.float32)})[0]

    def _denoise(sample: np.ndarray, timestep: np.ndarray, cond: np.ndarray) -> np.ndarray:
        return den_sess.run(
            ["eps_pred"],
            {
                "sample": np.asarray(sample, dtype=np.float32),
                "timestep": np.asarray(timestep, dtype=np.int64),
                "cond": np.asarray(cond, dtype=np.float32),
            },
        )[0]

    return _encode, _denoise


def build_inference_backends(
    export_dir: Path,
    tracker_ckpt: str | None,
    generator_ckpt: str | None,
    enable_generator: bool,
    soft_limit_factor: float = 0.90,
):
    meta_path = export_dir / "tracker_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not math.isclose(float(meta.get("soft_limit_factor", 0.90)), soft_limit_factor):
            raise ValueError("Configured soft limits differ from the exported tracker metadata")
    elif tracker_ckpt is not None:
        from scripts.sim2sim.policy_runner import load_tracker_checkpoint
        from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

        b = load_tracker_checkpoint(tracker_ckpt, device="cpu")
        ap = build_g1_actuator_params(b.joint_names, soft_limit_factor=float(soft_limit_factor), device="cpu")
        meta = {
            "joint_names": b.joint_names,
            "default_joint_pos": b.default_joint_pos.tolist(),
            "action_scale": b.action_scale.tolist(),
            "kp": b.stiffness.tolist(),
            "kd": b.damping.tolist(),
            "effort_limit": b.effort_limit.tolist(),
            "soft_lower": ap.soft_lower.tolist(),
            "soft_upper": ap.soft_upper.tolist(),
        }
    else:
        raise FileNotFoundError(f"Missing `{meta_path}` and no `--tracker_ckpt` specified.")

    trk_onnx = export_dir / "tracker_510d.onnx"
    trk_jit = export_dir / "tracker_510d.jit.pt"
    if trk_onnx.is_file():
        try:
            tracker_fn = load_onnxruntime_tracker_fn(trk_onnx, num_threads=1)
        except ImportError:
            tracker_fn = None
    else:
        tracker_fn = None

    if tracker_fn is None and trk_jit.is_file() and tracker_ckpt is None:
        import torch

        jit_trk = torch.jit.load(str(trk_jit), map_location="cpu").eval()
        tracker_fn = lambda obs_510: jit_trk(torch.as_tensor(obs_510, dtype=torch.float32).view(1, -1)).detach().cpu().numpy()[0]

    if tracker_fn is None:
        import torch
        from scripts.sim2sim.policy_runner import load_tracker_checkpoint

        ckpt_src = tracker_ckpt or meta.get("ckpt_source")
        trk_b = load_tracker_checkpoint(ckpt_src, device="cpu")
        tracker_fn = lambda obs_510: trk_b.policy.act_inference(torch.from_numpy(obs_510)).detach().cpu().numpy()[0]

    gen_fn = None
    supports_stand = False
    if enable_generator:
        norm_npz = export_dir / "generator_norm_cfg.npz"
        enc_eng, den_eng = (export_dir / name for name in GENERATOR_TRT_ENGINES)
        enc_onnx = export_dir / "generator_obs_encoder.onnx"
        den_onnx = export_dir / "generator_denoiser_step.onnx"
        enc_jit = export_dir / "generator_obs_encoder.jit.pt"
        den_jit = export_dir / "generator_denoiser_step.jit.pt"
        if norm_npz.is_file() and enc_eng.is_file() and den_eng.is_file():
            trt_enc = TensorRT85EngineWrapper(enc_eng)
            trt_den = TensorRT85EngineWrapper(den_eng)
            np_gen = NumpyDDIMGeneratorRuntime(
                norm_npz,
                encode_fn=lambda x: trt_enc.run({"nobs_flat": x})["cond"],
                denoise_step_fn=lambda s, t, c: trt_den.run({"sample": s, "timestep": t, "cond": c})["eps_pred"],
            )
            supports_stand = np_gen.supports_stand_start
            gen_fn = lambda buf, sd: np_gen.predict(buf, seed=sd)
        elif norm_npz.is_file() and enc_onnx.is_file() and den_onnx.is_file():
            try:
                ort_enc, ort_den = _load_onnxruntime_generator_fns(enc_onnx, den_onnx)
                np_gen = NumpyDDIMGeneratorRuntime(norm_npz, encode_fn=ort_enc, denoise_step_fn=ort_den)
                supports_stand = np_gen.supports_stand_start
                gen_fn = lambda buf, sd: np_gen.predict(buf, seed=sd)
            except ImportError:
                gen_fn = None

        if gen_fn is None and norm_npz.is_file() and enc_jit.is_file() and den_jit.is_file() and generator_ckpt is None:
            import torch

            jit_enc = torch.jit.load(str(enc_jit), map_location="cpu").eval()
            jit_den = torch.jit.load(str(den_jit), map_location="cpu").eval()
            np_gen = NumpyDDIMGeneratorRuntime(
                norm_npz,
                encode_fn=lambda x: jit_enc(torch.as_tensor(x, dtype=torch.float32)).detach().cpu().numpy(),
                denoise_step_fn=lambda s, t, c: jit_den(
                    torch.as_tensor(s, dtype=torch.float32),
                    torch.as_tensor(t, dtype=torch.long),
                    torch.as_tensor(c, dtype=torch.float32),
                ).detach().cpu().numpy(),
            )
            supports_stand = np_gen.supports_stand_start
            gen_fn = lambda buf, sd: np_gen.predict(buf, seed=sd)

        if gen_fn is None:
            if generator_ckpt is not None:
                import torch
                from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper

                gw = GeneratorWrapper.load(generator_ckpt, device="cpu")
                supports_stand = bool(getattr(gw.cfg, "supports_stand_start", False))

                def _pt_gen(buf: dict[str, np.ndarray], sd: int | None) -> np.ndarray:
                    if sd is not None:
                        torch.manual_seed(int(sd))
                    g_obs = GeneratorObs(**{k: torch.from_numpy(v) for k, v in buf.items()})
                    return gw.predict(g_obs).detach().cpu().numpy()

                gen_fn = _pt_gen
            else:
                raise FileNotFoundError(
                    "Autonomous Level 4 requires TRT 8.5 `.engine` (or `.onnx` + onnxruntime) in `--export_dir` or `--generator_ckpt`."
                )

    # Warm up before DDS handoff and reject invalid inference outputs.
    dummy_510 = np.zeros((1, 510), dtype=np.float32)
    for _ in range(2):
        action = tracker_fn(dummy_510)
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Invalid tracker warmup output")
    if gen_fn is not None:
        dummy_gen_buf = {
            "obj_pos_b": np.zeros((1, 1, 3), dtype=np.float32),
            "obj_ori_b": np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "joint_pos": np.zeros((1, 1, 29), dtype=np.float32),
            "project_gravity": np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32),
            "target_obj_pos_b": np.zeros((1, 1, 3), dtype=np.float32),
            "target_obj_ori_b": np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "last_command": np.zeros((1, 1, 36), dtype=np.float32),
        }

        def warmup_generator() -> float:
            t0 = time.perf_counter()
            result = gen_fn(dummy_gen_buf, 0)
            if result.shape != (1, 36, 36) or not np.isfinite(result).all():
                raise ValueError("Invalid generator warmup output")
            return time.perf_counter() - t0

        for _ in range(2):
            warmup_generator()
        gen_fn.worker_warmup = warmup_generator

    return meta, tracker_fn, gen_fn, supports_stand


# -----------------------------------------------------------------------------
# Main 50Hz Real-Time Lifecycle Controller
# -----------------------------------------------------------------------------

def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unitree G1_edu_u2 ROS-Free 50Hz Onboard Controller (v6.0).")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_YAML), help="Path to `g1edu_u2_v6_onboard.yaml`.")
    p.add_argument("--level", choices=["1_hanging", "2_stand", "3_stand_vision", "4_autonomous", "5_session"], default="2_stand")
    p.add_argument("--export_dir", type=str, default=None, help="Override `release_baseline.export_dir` from YAML.")
    p.add_argument("--tracker_ckpt", type=str, default=None, help="Optional fallback `.pt` when running dry-run without ONNX.")
    p.add_argument("--generator_ckpt", type=str, default=None, help="Optional fallback `.ckpt` when running dry-run without TRT.")
    p.add_argument("--net_if", type=str, default=None, help="Override `hardware.eth_interface` (`eth0`).")
    p.add_argument("--release_motion_switcher", action="store_true", help="Explicitly release Unitree native motion controller.")
    p.add_argument("--target_pos_w", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    p.add_argument("--move_xy", type=float, nargs=2, default=None, metavar=("DX", "DY"),
                   help="Relative world XY displacement from detected box center for `5_session` (default 0.90 0.0).")
    p.add_argument("--target_yaw_deg", type=float, default=0.0)
    p.add_argument("--yoloe", help="Frozen single-class YOLOE-11s-seg .onnx or .engine for preflight pickup")
    p.add_argument("--pickup_xy", type=float, nargs=2, metavar=("X", "Y"),
                   help="Optional pickup center in initial gravity-aligned torso frame (m), radius 0.10 m")
    p.add_argument("--check_box", action="store_true", help="Read-only YOLOE and depth check, no LowCmd")
    p.add_argument("--calib_d435_rpy_deg", type=float, nargs=3, default=None)
    p.add_argument("--calib_d435_xyz_m", type=float, nargs=3, default=None)
    p.add_argument("--lio_udp_port", type=int, default=None)
    p.add_argument("--startup_ramp_sec", type=float, default=None, help="Override `safety.startup_ramp_sec` (`2.5s`).")
    p.add_argument("--damping_hold_sec", type=float, default=None, help="Override `safety.damping_hold_sec` (`1.0s`).")
    p.add_argument("--no_wait_ground", action="store_true",
                   help="Skip suspended pre-ground hold & Enter confirmation (auto-enabled in --dry_run and 1_hanging).")
    p.add_argument("--no_auto_damping", action="store_true",
                   help="Never auto-drop to damping on step count or task completion; stay holding until [o] or L2+B.")
    p.add_argument("--box_settle_sec", type=float, default=1.5,
                   help="Seconds a detected box must remain stationary before auto-starting carry in `5_session`.")
    p.add_argument("--max_steps", type=int, default=1500, help="Max 50Hz control steps (`1500 = 30s`).")
    p.add_argument("--log_out", type=str, default=str(_FUSION_ROOT / "sim2real" / "logs" / "onboard_run.npz"))
    p.add_argument("--check_ground_calib", action="store_true", help="Run zero-tool ground RANSAC vs FK extrinsic check & exit.")
    p.add_argument("--write_local_calib", action="store_true",
                   help="Save recommended RPY in the selected camera calibration file.")
    p.add_argument("--dry_run", action="store_true", help="Run offline loop verification without physical hardware.")
    return p.parse_args(argv)


def _resolve_repo_path(raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (_FUSION_ROOT / p)


def _verify_ground_candidate(cam, sdk, kin_engine, seq, candidate, timeout):
    """Re-measure the proposed Gemini correction on three independent frames."""
    checks = []
    deadline = time.monotonic() + 3.0
    while len(checks) < 3:
        now = time.monotonic()
        if now >= deadline or camera_fault(cam, now, timeout):
            raise RuntimeError("No fresh depth for Gemini calibration verification")
        new_seq, dep = cam.read_latest()
        if new_seq <= seq or dep is None:
            time.sleep(0.005)
            continue
        seq = new_seq
        rx, q, _, quat, _ = sdk.read_state()
        if sdk.fault_reason or not 0 <= time.monotonic() - rx <= sdk.lowstate_timeout_sec:
            raise RuntimeError("Invalid LowState during Gemini calibration verification")
        kin = kin_engine.compute_state(q, pelvis_quat_wxyz=quat)
        rep = calibrate_d435_from_ground_plane(
            dep, cam.intr, kin, candidate, nominal_link=T_TORSO_GEMINI_LINK)
        if not ground_gate.within_limits(vars(rep)):
            raise RuntimeError("Gemini correction failed remeasurement. Calibration unchanged.")
        checks.append(dict(seq=seq, tilt_error_deg=rep.tilt_error_deg, height_error_m=rep.height_error_m))
    return checks


def main(argv=None) -> dict | None:
    args = _parse_args(argv)
    cfg_yaml = load_onboard_yaml_config(args.config)

    rel_cfg = cfg_yaml.get("release_baseline", {})
    hw_cfg = cfg_yaml.get("hardware", {})
    box_cfg = cfg_yaml.get("box_spec", {})
    sens_cfg = cfg_yaml.get("sensors", {})
    camera_name = sens_cfg.get("camera", "d435i_depth")
    if camera_name not in ("gemini335", "d435i_depth"):
        raise ValueError("Unknown RGB-D camera")
    gemini = camera_name == "gemini335"
    camera_cfg = sens_cfg.get(camera_name, {})
    lio_cfg = sens_cfg.get("mid360_fastlio2", {})
    fsm_cfg = cfg_yaml.get("fusion_fsm", {})
    rt_yaml = cfg_yaml.get("runtime", {})
    safe_yaml = cfg_yaml.get("safety", {})

    export_dir = _resolve_repo_path(args.export_dir or rel_cfg.get("export_dir", "sim2real/exports/v6.0_onboard"))
    net_if = str(args.net_if if args.net_if is not None else hw_cfg.get("eth_interface", "eth0"))
    local_override: dict[str, Any] = {}
    calib_file = (LOCAL_CALIB_OVERRIDE_YAML.with_name("gemini335_calib.yaml")
                  if gemini else LOCAL_CALIB_OVERRIDE_YAML)
    if gemini and not args.dry_run:
        logs = _FUSION_ROOT / "sim2real/logs/real"
        if args.check_ground_calib:
            ground_gate.invalidate(logs)
            if args.check_box:
                raise ValueError("Run ground and vision separately")
        elif args.check_box or args.level in ("3_stand_vision", "4_autonomous"):
            if args.calib_d435_rpy_deg is not None or args.calib_d435_xyz_m is not None:
                raise ValueError("Use the verified Gemini calibration file instead of command-line overrides")
            ground_gate.require(logs, Path(args.config), calib_file, net_if)
    if calib_file.is_file():
        loaded_ov = yaml.safe_load(calib_file.read_text(encoding="utf-8"))
        if isinstance(loaded_ov, dict):
            local_override = loaded_ov
    calib_rpy_deg = (
        args.calib_d435_rpy_deg
        if args.calib_d435_rpy_deg is not None
        else local_override.get("calib_delta_rpy_deg", camera_cfg.get("calib_delta_rpy_deg", [0.0, 0.0, 0.0]))
    )
    calib_xyz_m = (
        args.calib_d435_xyz_m
        if args.calib_d435_xyz_m is not None
        else local_override.get("calib_delta_xyz_m", camera_cfg.get("calib_delta_xyz_m", [0.0, 0.0, 0.0]))
    )
    lio_udp_host = str(lio_cfg.get("udp_host", "127.0.0.1"))
    lio_udp_port = int(args.lio_udp_port if args.lio_udp_port is not None else lio_cfg.get("udp_port", 28510))
    lio_startup_timeout_sec = float(lio_cfg.get("startup_timeout_sec", 3.0))
    lio_watchdog_timeout_sec = float(lio_cfg.get("watchdog_timeout_sec", 0.50))

    startup_ramp_sec = float(
        args.startup_ramp_sec if args.startup_ramp_sec is not None else safe_yaml.get("startup_ramp_sec", 2.5)
    )
    damping_hold_sec = float(
        args.damping_hold_sec if args.damping_hold_sec is not None else safe_yaml.get("damping_hold_sec", 1.00)
    )
    expected_mode_machine = hw_cfg.get("expected_mode_machine", 5)
    expected_mode_pr = hw_cfg.get("expected_mode_pr", 0)
    rgb_warmup_frames = int(camera_cfg.get("rgb_warmup_frames", 45))
    soft_limit_factor = float(safe_yaml.get("soft_joint_limit_factor", 0.90))
    tracker_hz = float(rt_yaml.get("tracker_hz", 50.0))
    control_dt = 1.0 / max(10.0, tracker_hz)

    is_session = args.level == "5_session"
    if args.move_xy is not None and args.target_pos_w is not None:
        raise ValueError("Specify either --move_xy or --target_pos_w, not both")
    if is_session and args.move_xy is None and args.target_pos_w is None:
        move_xy: tuple[float, float] | None = (0.90, 0.0)
    elif args.move_xy is not None:
        move_xy = (float(args.move_xy[0]), float(args.move_xy[1]))
    else:
        move_xy = None
    if move_xy is not None and not np.isfinite(move_xy).all():
        raise ValueError("Nonfinite --move_xy displacement")
    if args.target_pos_w is None:
        args.target_pos_w = [1.25, 0.0, float(box_cfg.get("rest_center_z_m", 0.14))]

    enable_gen = args.level in ("4_autonomous", "5_session")
    enable_cam = (args.level in ("3_stand_vision", "4_autonomous", "5_session") or args.check_ground_calib) and (not args.dry_run)
    is_grounded_mode = args.level != "1_hanging"
    wait_ground = is_grounded_mode and (not args.dry_run) and (not args.no_wait_ground)
    no_auto_damping = (not args.dry_run) and (bool(args.no_auto_damping) or is_session)

    if not args.yoloe and (args.pickup_xy is not None or args.check_box):
        raise ValueError("--pickup_xy and --check_box require --yoloe")
    if args.yoloe and (args.dry_run or args.check_ground_calib or not (enable_cam or args.check_box)):
        raise ValueError("Use --yoloe with --check_box or a live vision level")
    pickup_xy = None if args.pickup_xy is None else np.asarray(args.pickup_xy)
    if pickup_xy is not None and not np.isfinite(pickup_xy).all():
        raise ValueError("Nonfinite pickup center")
    masks = _resolve_repo_path(args.yoloe) if args.yoloe else None
    if masks is not None and not gemini:
        masks = CartonMasks(masks)
    box_dims = tuple(float(v) for v in box_cfg.get("dimensions_xyz_m", [0.34, 0.30, 0.28]))
    kin_engine = G1NumpyKinematics(box_center_from_palm_mid=box_cfg.get(
        "box_center_from_palm_mid_m", [0.1054, 0.0, 0.0962]))
    build_pose = build_gemini_optical_to_torso if gemini else build_d435_optical_to_torso
    T_torso_opt = build_pose(
        calib_rpy_rad=tuple(math.radians(float(v)) for v in calib_rpy_deg),
        calib_xyz_m=tuple(float(v) for v in calib_xyz_m),
    )
    box_estimator = DepthBoxEstimator(box_dims_xyz=box_dims, T_torso_from_opt=T_torso_opt)

    def make_camera(
        *,
        drop_color_after_acquire: bool = True,
        acquisition_enabled: bool = True,
        allow_reacquire: bool = False,
    ) -> RealSenseDepthThread:
        camera_type = GeminiDepthThread if gemini else RealSenseDepthThread
        return camera_type(
            width=int(camera_cfg.get("width", 424)),
            height=int(camera_cfg.get("height", 240)),
            fps=int(camera_cfg.get("fps", 30)),
            fovy_deg=float(camera_cfg.get("native_fov_deg", [87.0, 58.0])[1]),
            box_estimator=None if args.check_ground_calib else box_estimator,
            carton_masks=masks, pickup_xy=pickup_xy, box_spec=box_cfg,
            rgb_warmup_frames=rgb_warmup_frames,
            drop_color_after_acquire=drop_color_after_acquire,
            acquisition_enabled=acquisition_enabled,
            allow_reacquire=allow_reacquire,
            calib_file=calib_file,
            calib_xyz_m=tuple(float(v) for v in calib_xyz_m),
            gemini_mode=gemini,
        )

    # Both checks use LowState only, without loading policies or activating LowCmd.
    if args.check_ground_calib or args.check_box:
        sdk_ro = UnitreeG1LowLevelBridge(
            net_if,
            dry_run=args.dry_run,
            expected_mode_machine=expected_mode_machine,
            expected_mode_pr=expected_mode_pr,
            lowstate_timeout_sec=float(safe_yaml.get("lowstate_timeout_ms", 40.0)) / 1000,
        )
        cam_ro = make_camera(drop_color_after_acquire=False, acquisition_enabled=True)
        try:
            sdk_ro.start(release_motion_switcher=False, read_only=True)
            cam_ro.start()
            if args.check_box:
                cam_ro.wait_for_carton(sdk_ro, kin_engine)
            if gemini and args.check_box:
                tracking = cam_ro.measure_tracking(sdk_ro, kin_engine)
            else:
                time.sleep(0.4)
            # CheckMode may block. Read both pose and depth after the diagnostic.
            ms_mode = "dry_run" if args.dry_run else probe_motion_switcher_readonly()
            rx_sec, q_sdk, _, quat_p, _ = sdk_ro.read_state()
            if gemini and args.check_ground_calib and sdk_ro.fault_reason:
                raise RuntimeError(sdk_ro.fault_reason)
            kin0 = kin_engine.compute_state(q_sdk, pelvis_quat_wxyz=quat_p)
            if not 0 <= time.monotonic() - rx_sec <= float(safe_yaml.get("lowstate_timeout_ms", 40.0)) / 1000:
                raise RuntimeError("LowState expired during sensor check")
            timeout = int(fsm_cfg.get("max_vision_dropout_steps", 20)) * control_dt
            active_rpy = [float(v) for v in calib_rpy_deg]
            if args.check_box:
                box_info = cam_ro.require_carton(kin0, timeout)
                if gemini:
                    box_info.update(tracking)
                box_info["camera"] = camera_name
                box_info["motion_switcher_mode"] = ms_mode
                box_info["active_calib_delta_rpy_deg"] = active_rpy
                return box_info
            error = camera_fault(cam_ro, time.monotonic(), timeout)
            if error:
                raise RuntimeError(error)
            ground_seq, dep = cam_ro.read_latest()
            if dep is None:
                raise RuntimeError("No depth frame received from selected camera.")
            rep = calibrate_d435_from_ground_plane(
                dep, cam_ro.intr, kin0, T_torso_opt,
                nominal_link=T_TORSO_GEMINI_LINK if gemini else T_TORSO_D435_LINK,
            )
            out_dict = dict(rep.__dict__, camera=camera_name)
            out_dict["recommended_calib_delta_rpy_deg"] = list(rep.recommended_calib_delta_rpy_deg)
            out_dict["active_calib_delta_rpy_deg"] = active_rpy
            out_dict["motion_switcher_mode"] = ms_mode
            if args.write_local_calib and rep.valid:
                if gemini:
                    if args.dry_run:
                        raise RuntimeError("Cannot write Gemini calibration from a dry run")
                    candidate = build_pose(
                        calib_rpy_rad=np.radians(rep.recommended_calib_delta_rpy_deg),
                        calib_xyz_m=tuple(calib_xyz_m),
                    )
                    # Never replace a board override based on just the fitting frame.
                    out_dict["verification"] = _verify_ground_candidate(
                        cam_ro, sdk_ro, kin_engine, ground_seq, candidate, timeout)
                calib_file.parent.mkdir(parents=True, exist_ok=True)
                ov_payload = {
                    "calib_delta_rpy_deg": list(rep.recommended_calib_delta_rpy_deg),
                    "calib_delta_xyz_m": [float(v) for v in calib_xyz_m],
                }
                ground_gate.atomic_write(calib_file, yaml.safe_dump(ov_payload, sort_keys=False))
                out_dict["written_local_calib"] = str(calib_file)
                if gemini:
                    print("Candidate saved. Run ground again without --write_local_calib for acceptance.")
                    return out_dict
            print(json.dumps(out_dict, indent=2))
            if not ground_gate.within_limits(out_dict):
                raise RuntimeError("Ground calibration outside project limits")
            return out_dict
        finally:
            cam_ro.stop()
            sdk_ro.stop()
    meta, tracker_fn, gen_fn, supports_stand = build_inference_backends(
        export_dir,
        args.tracker_ckpt,
        args.generator_ckpt,
        enable_generator=enable_gen,
        soft_limit_factor=soft_limit_factor,
    )

    pol_names = list(meta["joint_names"])
    pol_to_sdk = build_joint_permutation(pol_names, G1_29DOF_SDK_JOINT_NAMES)
    sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, pol_names)
    def_q_pol = np.asarray(meta["default_joint_pos"], dtype=np.float64)
    scale_pol = np.asarray(meta["action_scale"], dtype=np.float64)
    if scale_pol.shape != (29,) or not np.isfinite(scale_pol).all():
        raise ValueError("Invalid tracker action scales")
    def_q_sdk = def_q_pol[pol_to_sdk]
    kp_sdk = np.asarray(meta["kp"], dtype=np.float64)[pol_to_sdk]
    kd_sdk = np.asarray(meta["kd"], dtype=np.float64)[pol_to_sdk]
    arm_gain_scale = float(rt_yaml.get("arm_gain_scale", 1.0))
    standup_kd_scale = float(rt_yaml.get("standup_kd_scale", 1.0))
    lo_sdk = np.asarray(meta["soft_lower"], dtype=np.float64)[pol_to_sdk]
    hi_sdk = np.asarray(meta["soft_upper"], dtype=np.float64)[pol_to_sdk]

    box_rest_z = float(box_cfg.get("rest_center_z_m", 0.14))
    grasp_x_offset_m = float(box_cfg.get("grasp_x_offset_m", 0.0))
    fk_span_pair = fsm_cfg.get("fk_palm_span_range_m", [0.21, 0.42])

    def _step_grasp_bias_m(cur_m: float, active_vision: bool) -> float:
        want_m = grasp_x_offset_m if (grasp_x_offset_m != 0.0 and active_vision) else 0.0
        delta = want_m - cur_m
        if abs(delta) <= 0.015:
            return want_m
        return cur_m + (0.015 if delta > 0.0 else -0.015)

    def _step_arm_scale(cur_s: float, active_carry: bool) -> float:
        want_s = arm_gain_scale if active_carry else 1.0
        delta = want_s - cur_s
        if abs(delta) <= 0.03:
            return want_s
        return cur_s + (0.03 if delta > 0.0 else -0.03)

    def _step_standup_kd(cur_k: float, active_damp: bool) -> float:
        want_k = standup_kd_scale if active_damp else 1.0
        delta = want_k - cur_k
        if abs(delta) <= 0.03:
            return want_k
        return cur_k + (0.03 if delta > 0.0 else -0.03)

    fusion_fsm = BoxPoseFusionFSM(
        box_rest_z_m=box_rest_z,
        fk_entry_dist_m=float(fsm_cfg.get("fk_entry_dist_m", 0.36)),
        fk_palm_span_range_m=(float(fk_span_pair[0]), float(fk_span_pair[1])),
        fk_entry_contact_thresh=float(fsm_cfg.get("fk_entry_contact_thresh", 0.50)),
        fk_exit_contact_thresh=float(fsm_cfg.get("fk_exit_contact_thresh", 0.25)),
        reacquire_vision_frames=int(fsm_cfg.get("reacquire_vision_frames", 3)),
        max_vision_dropout_steps=int(fsm_cfg.get("max_vision_dropout_steps", 20)),
        gen_ema_alpha=float(fsm_cfg.get("generator_obs_ema_alpha", 0.40)),
        control_dt=control_dt,
    )
    lio_mapper = Mid360WorldMapper(
        inverted_roll_pi=bool(lio_cfg.get("physical_upside_down_roll_pi", True))
    )

    gain_scale = 0.20 if args.level == "1_hanging" else 1.0
    safety_cfg = SafetyConfig(
        startup_ramp_sec=startup_ramp_sec,
        max_roll_deg=float(safe_yaml.get("max_roll_deg", 45.0)),
        min_pitch_deg=float(safe_yaml.get("min_pitch_deg", -35.0)),
        max_pitch_deg=float(safe_yaml.get("max_pitch_deg", 95.0)),
        min_pelvis_height_m=float(safe_yaml.get("min_pelvis_height_fk_m", 0.36)),
        lowstate_timeout_sec=float(safe_yaml.get("lowstate_timeout_ms", 40.0)) * 1.0e-3,
        max_joint_step_rad=float(safe_yaml.get("max_joint_step_rad", 0.95)),
        max_joint_vel_rads=float(safe_yaml.get("max_joint_vel_rads", 28.0)),
        damping_kd_scale=float(safe_yaml.get("damping_kd_scale", 1.25)),
        damping_kd_min_leg_waist=float(safe_yaml.get("damping_kd_min_leg_waist", 6.0)),
        damping_kd_min_arm=float(safe_yaml.get("damping_kd_min_arm", 3.0)),
        damping_kd_min_wrist=float(safe_yaml.get("damping_kd_min_wrist", 1.5)),
    )
    safety = SafetyGuard(
        safety_cfg,
        default_q_sdk=def_q_sdk,
        kp_sdk=kp_sdk,
        kd_sdk=kd_sdk,
        soft_lower_sdk=lo_sdk,
        soft_upper_sdk=hi_sdk,
        gain_scale=gain_scale,
    )

    rt_cfg = RuntimeConfig(
        control_dt=control_dt,
        generator_call_interval=int(rt_yaml.get("generator_interval_steps", 20)),
        supports_stand_start=supports_stand,
        cmd_lag_steps=int(rt_yaml.get("cmd_lag_steps", 5)),
        init_cmd_mode=str(rt_yaml.get("init_cmd_mode", "auto")),
        start_blend_steps=int(rt_yaml.get("start_blend_steps", 10)),
        crossfade_steps=int(rt_yaml.get("crossfade_steps", 4)),
        settle_latch_xy_thresh=float(rt_yaml.get("settle_latch_xy_thresh_m", 0.55)),
        settle_latch_pelvis_z_min=float(rt_yaml.get("settle_latch_pelvis_z_min_m", 0.58)),
        settle_latch_ankle_z_max=float(rt_yaml.get("settle_latch_ankle_z_max_m", 0.085)),
        rest_obj_z=box_rest_z,
    )
    runtime = PolicyRuntime(
        rt_cfg,
        policy_joint_names=pol_names,
        default_joint_pos_pol=def_q_pol,
        action_scale_pol=scale_pol,
        tracker_infer_fn=tracker_fn,
        generator_infer_fn=gen_fn if enable_gen else None,
    )

    sdk = UnitreeG1LowLevelBridge(
        net_if,
        dry_run=args.dry_run,
        default_q_sdk=def_q_sdk,
        kd_nominal_sdk=kd_sdk * gain_scale,
        damping_kd_scale=safety_cfg.damping_kd_scale,
        damping_kd_sdk=safety.damping_kd_sdk,
        lowstate_timeout_sec=safety_cfg.lowstate_timeout_sec,
        tx_hz=float(safe_yaml.get("lowcmd_tx_hz", 250.0)),
        cmd_watchdog_timeout_sec=float(safe_yaml.get("lowcmd_watchdog_timeout_ms", 50.0)) * 1.0e-3,
        expected_mode_machine=expected_mode_machine,
        expected_mode_pr=expected_mode_pr,
    )

    cam_thread: RealSenseDepthThread | None = None
    gen_pool: ThreadPoolExecutor | None = None
    lio_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if enable_gen and not args.dry_run:
        lio_sock.bind((lio_udp_host, lio_udp_port))
    lio_sock.setblocking(False)

    planner = None
    max_delay = int(rt_yaml.get("max_planner_delay_steps", 4))
    if args.max_steps < 1 or tracker_hz != 50 or runtime.gen_interval < 1:
        raise ValueError("The v6 controller requires 50 Hz and positive step counts")
    if not args.dry_run and (startup_ramp_sec <= 0 or damping_hold_sec <= 0):
        raise ValueError("A positive ramp and damping hold are required for hardware")
    if not args.dry_run and max_delay > 6:
        raise ValueError("Hardware planner deadline exceeds six control periods")
    if not 1 <= max_delay < runtime.act_buf_len - runtime.gen_interval:
        raise ValueError("Insufficient reserve for async Generator")
    if not np.isfinite([*args.target_pos_w, args.target_yaw_deg, tracker_hz, startup_ramp_sec,
                        damping_hold_sec, lio_watchdog_timeout_sec, lio_startup_timeout_sec,
                        args.box_settle_sec]).all() or args.box_settle_sec < 0.0:
        raise ValueError("Nonfinite target or timing")
    wait_support = not args.dry_run and (args.level in ("2_stand", "3_stand_vision") or no_auto_damping)
    support_confirmed = False
    support_armed = False
    fault = ""
    exit_reason = ""
    first_block_ready = False
    camera_streak = 0
    last_good_camera = -math.inf
    previous_action = None
    last_lio_stamp = -math.inf
    camera_timeout = fusion_fsm.max_vision_dropout_steps * control_dt
    session_state = "GROUND_VERIFY" if is_session else ""
    ground_verified = not is_session
    pause_events = 0
    reacquire_events = 0
    completed_cycles = 0
    logs: dict[str, list[Any]] = {
        "t": [],
        "loop_dt_ms": [],
        "q_sdk": [],
        "q_cmd": [],
        "obj_pos_b": [],
        "fsm_state": [],
        "safety_mode": [],
        "session_state": [],
        "contact_intent": [],
    }

    prev_sig_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGTERM", "SIGHUP"):
            sig_num = getattr(signal, sig_name, None)
            if sig_num is None:
                continue

            def _make_sig_handler(reason_tag: str):
                def _handler(_signum: int, _frame: Any) -> None:
                    raise _SignalInterrupt(reason_tag)
                return _handler

            try:
                prev_sig_handlers[sig_num] = signal.getsignal(sig_num)
                signal.signal(sig_num, _make_sig_handler(f"signal_{sig_name.lower()}"))
            except (ValueError, OSError):
                pass

    try:
        # =====================================================================
        # PHASE 1: `PREFLIGHT_WAIT` (BEFORE releasing Unitree MotionSwitcher!)
        # =====================================================================
        if enable_gen and gen_fn is not None:
            gen_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_gen")
            planner = AsyncPlanner(gen_pool, gen_fn, max_delay, control_dt)
            worker_warmup = getattr(gen_fn, "worker_warmup", None)
            if worker_warmup is not None:
                # Exercise the real worker thread, including the CUDA context, before DDS handoff.
                gen_pool.submit(worker_warmup).result(timeout=10.0)
                warmup_sec = gen_pool.submit(worker_warmup).result(timeout=10.0)
                print(f"[G1 Onboard] Generator worker warmup {warmup_sec * 1000:.1f} ms")
                if not args.dry_run and warmup_sec >= max_delay * control_dt:
                    raise RuntimeError("Generator missed its preflight deadline")
        sdk.connect_lowstate()
        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        if not args.dry_run:
            sdk.check_input()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

        if enable_cam:
            cam_thread = make_camera(
                drop_color_after_acquire=not is_session,
                acquisition_enabled=(not wait_ground) and (not is_session),
                allow_reacquire=is_session,
            )
            cam_thread.update_kinematics(kin_st, prev_obj_pos_b=None)
            cam_thread.start()
            if masks is not None and not wait_ground and not is_session:
                cam_thread.wait_for_carton(sdk, kin_engine)
                time.sleep(0.4)
            elif not wait_ground and not is_session:
                time.sleep(0.4)

        if enable_gen and (not args.dry_run):
            last_lio_stamp, T_wlio_mid_init = wait_for_initial_lio_packet(lio_sock, timeout_sec=lio_startup_timeout_sec)
        else:
            T_wlio_mid_init = np.eye(4, dtype=np.float64)
        T_wlio_mid_latest = T_wlio_mid_init.copy()

        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, lio_mapper, T_wlio_mid_init)
        lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_mid_init)
        T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_init)
        last_lio_rx_sec = time.monotonic()

        target_pos_w = np.asarray(args.target_pos_w, dtype=np.float64)
        yaw_r = math.radians(float(args.target_yaw_deg))
        raw_target_quat_w = np.array([math.cos(0.5 * yaw_r), 0.0, 0.0, math.sin(0.5 * yaw_r)], dtype=np.float64)
        target_quat_w = raw_target_quat_w.copy()

        if cam_thread is not None:
            camera_error = camera_fault(cam_thread, time.monotonic(), camera_timeout)
            if camera_error:
                raise RuntimeError(camera_error)
            if masks is not None and not wait_ground and not is_session:
                cam_thread.require_carton(kin_st, camera_timeout)
        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        if enable_gen and not args.dry_run and time.monotonic() - last_lio_rx_sec >= lio_watchdog_timeout_sec:
            raise RuntimeError("LIO expired before takeover")
        if time.monotonic() - rx_sec > safety_cfg.lowstate_timeout_sec:
            raise RuntimeError("LowState expired before takeover")
        validate_lowstate(q_sdk, qd_sdk, quat_p, gyro_p)
        if not args.dry_run:
            sdk.check_input()

        with _TerminalKeyReader(enabled=not args.dry_run) as key_reader:
            sdk.activate_lowcmd(
                release_motion_switcher=args.release_motion_switcher,
                initial_hold_kp_sdk=safety.kp_sdk,
                initial_hold_kd_sdk=safety.kd_sdk,
            )

            # =================================================================
            # PHASE 1.5 (`PRE_GROUND_HOLD`, default for live grounded levels):
            # Pull smoothly to `default_joint_pos` while suspended, then wait
            # for operator to lower feet onto the floor and press [Enter].
            # =================================================================
            aborted_in_pre_ground = False
            if wait_ground:
                rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
                safety.reset(q_sdk, time.monotonic())
                prompt_printed = False
                print(
                    f"[G1 Onboard] 进入悬空预备态（{startup_ramp_sec:.1f}s 插值至默认站姿，按 [o] 或遥控器 L2+B 立即阻尼退出）..."
                )
                while True:
                    t_tick = time.monotonic()
                    if getattr(sdk, "fault_reason", ""):
                        fault = sdk.fault_reason
                        aborted_in_pre_ground = True
                        break
                    ch = key_reader.poll_key()
                    if ch in ("o", "O"):
                        if is_session:
                            exit_reason = "operator_estop_key"
                        safety.trigger_estop("operator_estop_key")
                    packet = read_new_lio(lio_sock, last_lio_stamp) if enable_gen and not args.dry_run else None
                    if packet is not None:
                        last_lio_stamp, T_wlio_mid_latest = packet
                        last_lio_rx_sec = t_tick
                    elif enable_gen and not args.dry_run and not is_session and t_tick - last_lio_rx_sec >= lio_watchdog_timeout_sec:
                        safety.trigger_estop("lio_timeout")

                    rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
                    proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                    kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
                    if cam_thread is not None:
                        cam_thread.update_kinematics(kin_st, prev_obj_pos_b=None)
                        cam_err = camera_fault(cam_thread, t_tick, camera_timeout)
                        if cam_err:
                            safety.trigger_estop(cam_err)

                    safe_cmd = safety.filter_command(
                        now_sec=time.monotonic(),
                        last_lowstate_sec=rx_sec,
                        q_measured_sdk=q_sdk,
                        qd_measured_sdk=qd_sdk,
                        proj_grav_pelvis=proj_grav,
                        pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                        q_policy_target_sdk=def_q_sdk,
                        allow_ground_checks=False,
                    )
                    sdk.send_command(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
                    if safe_cmd.mode == "DAMPING_FAULT":
                        fault = fault or safe_cmd.fault_reason
                        print(f"[PRE_GROUND FAULT] Tripped pure damping: {safe_cmd.fault_reason}")
                        aborted_in_pre_ground = True
                        break
                    if safe_cmd.mode == "ACTIVE":
                        if not prompt_printed:
                            if is_session:
                                err_deg = float(np.degrees(np.max(np.abs(q_sdk - def_q_sdk))))
                                print(
                                    f"[PRE_HANGING OK] 悬空预检通过（29关节最大跟随偏差 {err_deg:.1f}°；无限保持不自动阻尼）。"
                                    "请缓慢下放双脚稳固触地后按 [Enter]（或 ]）无缝切入 50Hz 闭环站立与在线核验，"
                                    "按 [o] 或遥控器 L2+B 切阻尼..."
                                )
                            else:
                                print(
                                    "[G1 Onboard] 悬空预备就绪：已保持默认站姿。"
                                    "请缓慢下放吊绳至双脚稳固触地（吊绳微松），确认安全后按 [Enter]（或 ]）无缝切入 50Hz 闭环站立，"
                                    "按 [o] 或遥控器 L2+B 阻尼退出..."
                                )
                            prompt_printed = True
                        if ch in ("\r", "\n", "]"):
                            print("[G1 Onboard] 收到落地确认，正在无缝切入 50Hz 闭环控制...")
                            break
                    rem = control_dt - (time.monotonic() - t_tick)
                    if rem > 0.0:
                        time.sleep(rem)

                if not aborted_in_pre_ground and cam_thread is not None and not is_session:
                    cam_thread.enable_acquisition()

            rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0])
            kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
            t_ramp_start = time.monotonic()
            if not aborted_in_pre_ground:
                safety.reset(q_sdk, t_ramp_start)
            q_startup0_pol = q_sdk[sdk_to_pol].copy()

            # Grounded modes MUST keep 50Hz Tracker closed-loop balance active during 2.5s `STARTUP_RAMP`
            # (with Generator strictly frozen!) because ankle passive kp=28.5 is <25% of toppling stiffness M*g*h!
            if is_grounded_mode and not aborted_in_pre_ground:
                stand_box_pos_b = np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
                stand_init_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_startup0_pol,
                    qd_pol=qd_sdk[sdk_to_pol],
                    tracker_obj_pos_b=stand_box_pos_b,
                    tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                    gen_obj_pos_b=stand_box_pos_b,
                    gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    target_obj_pos_b=stand_box_pos_b,
                    target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=box_rest_z,
                    obj_speed_mps=0.0,
                    goal_dist_xy_m=0.0,
                )
                runtime.reset(stand_init_obs, initial_fixed_cmd_bfs=runtime.build_stand_cmd_bfs(q_startup0_pol))
                runtime.step_count = 0

            runtime_active = False
            fusion_initialized = False
            hold_safe_stand_no_box = False
            stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
            fixed_stand_bfs: np.ndarray | None = None if enable_gen else stand_bfs
            last_cam_seq = -1
            last_det: BoxDetectionResult | None = None
            ground_req_id = 0
            ground_warned_req = 0
            ground_ok = not is_session or args.dry_run or (cam_thread is None)
            settle_anchor_gt: np.ndarray | None = None
            box_settle_ticks = 0
            last_near_warn_sec = -math.inf
            preplan_mode = ""
            last_active_box_w: np.ndarray | None = None
            box_shift_streak = 0
            cur_grasp_bias_m = 0.0
            cur_arm_scale = 1.0
            cur_standup_kd = 1.0
            post_place_rising = False

            if not aborted_in_pre_ground:
                print(
                    f"[G1 Onboard] Started level='{args.level}' | mode_machine={sdk.mode_machine} | "
                    f"startup_ramp={startup_ramp_sec:.2f}s | dry_run={args.dry_run} | max_steps={args.max_steps} | "
                    f"no_auto_damping={no_auto_damping} | press [o] or remote L2+B for immediate damping"
                )

            # =================================================================
            # PHASE 2 (`STARTUP_RAMP`, PolicyRuntime frozen) -> PHASE 3 (`ACTIVE`)
            # =================================================================
            # Continue the very same Tracker loop during the support handoff.
            for step_idx in count():
                if aborted_in_pre_ground:
                    break
                if (not no_auto_damping) and step_idx >= args.max_steps and not wait_support:
                    break
                t_tick = time.monotonic()
                t_perf = time.perf_counter()

                ch = key_reader.poll_key()
                if ch in ("o", "O"):
                    exit_reason = "operator_estop_key"
                    safety.trigger_estop("operator_estop_key")
                    break
                if not is_session:
                    if step_idx == args.max_steps:
                        if no_auto_damping:
                            if is_grounded_mode and enable_gen and not runtime.is_latched:
                                runtime.trigger_safe_stand()
                            print(
                                f"[HOLD] 已达 {args.max_steps} 步，绝不自动切阻尼（保持当前悬空/50Hz闭环站立）。"
                                "确认吊架可靠承重后按 [o] 或遥控器 L2+B 切阻尼退场。"
                            )
                        else:
                            print("[WAIT_SUPPORT] 测试结束，仍在闭环站立。确认吊架可靠承重、双脚仍接地后按 y 再按 Enter 退场。急停 o / L2+B。")
                    elif step_idx > args.max_steps and not no_auto_damping:
                        if support_armed and ch in ("\r", "\n"):
                            support_confirmed = True
                            break
                        if ch is not None:
                            support_armed = ch == "y"

                # 1. Drain latest 10Hz FAST-LIO2 UDP packet (non-blocking)
                packet = read_new_lio(lio_sock, last_lio_stamp) if enable_gen and not args.dry_run else None
                if packet is not None:
                    last_lio_stamp, T_wlio_mid = packet
                    T_wlio_mid_latest = T_wlio_mid
                    T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid)
                    last_lio_rx_sec = t_tick
                elif args.dry_run and (step_idx % 5 == 0):
                    T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_init)
                    last_lio_rx_sec = t_tick

                if getattr(sdk, "fault_reason", ""):
                    fault = sdk.fault_reason
                    break
                # 2. Read 500Hz LowState + run 29-DoF NumPy FK (< 0.15 ms)
                rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
                if getattr(sdk, "fault_reason", ""):
                    fault = sdk.fault_reason
                    break
                proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

                # 3. Publish kinematics snapshot to background camera worker & read latest detection (< 0.02 ms)
                has_new_cam = False
                if cam_thread is not None:
                    prev_hint = (
                        fusion_fsm._last_pos_b
                        if (fusion_initialized and ((not is_session) or session_state == "CARRY_ACTIVE"))
                        else None
                    )
                    cam_thread.update_kinematics(kin_st, prev_obj_pos_b=prev_hint)
                    seq, det, _ = cam_thread.read_latest_detection()
                    if det is not None and seq != last_cam_seq:
                        last_cam_seq = seq
                        has_new_cam = True
                        last_det = det
                elif args.dry_run:
                    has_new_cam = True
                    if has_new_cam or last_det is None:
                        last_det = BoxDetectionResult(
                            valid=True,
                            obj_pos_b=np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64),
                            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                            confidence=0.95,
                            num_cluster_points=120,
                            mode="top_rect",
                            R_g_torso_at_capture=kin_st.R_g_torso.copy(),
                        )

                now_ramp_check = time.monotonic()
                camera_error = camera_fault(cam_thread, now_ramp_check, camera_timeout) if cam_thread is not None else ""
                if camera_error and not is_session:
                    # Record even a transient stream failure during ramp or Level 3.
                    fault = fault or camera_error
                if last_det is not None and last_det.capture_sec is not None:
                    if now_ramp_check - last_det.capture_sec >= camera_timeout:
                        last_det = None
                        has_new_cam = False
                if has_new_cam:
                    if not fusion_initialized:
                        camera_streak = camera_streak + 1 if valid_start_box(last_det, kin_st, box_cfg) else 0
                    if last_det is not None and last_det.valid and last_det.confidence >= 0.35:
                        last_good_camera = last_det.capture_sec if last_det.capture_sec is not None else now_ramp_check
                in_startup_ramp = (
                    (not safety.fault_latched)
                    and (safety._startup_t0 is not None)
                    and (safety_cfg.startup_ramp_sec > 1e-3)
                    and ((now_ramp_check - safety._startup_t0) < safety_cfg.startup_ramp_sec)
                )
                vision_stale = now_ramp_check - last_good_camera >= camera_timeout
                if vision_stale:
                    camera_streak = 0
                    if (
                        args.level == "3_stand_vision"
                        and masks is not None
                        and (not wait_ground or not in_startup_ramp)
                        and t_tick - t_ramp_start >= camera_timeout
                    ):
                        # Missing the box invalidates this test, but keep balancing until normal shutdown.
                        fault = fault or "vision_timeout"

                # Throughout `STARTUP_RAMP`: keep `Generator` STRICTLY FROZEN!
                # - Hanging: interpolate to default, then hold. A suspended G1 must not start balancing.
                # - Grounded (`2_stand..4_autonomous`): closed-loop 50Hz `Tracker` symmetric standing balance.
                if in_startup_ramp or not is_grounded_mode:
                    if is_grounded_mode:
                        assert safety._startup_t0 is not None
                        u_r = min(1.0, max(0.0, (now_ramp_check - safety._startup_t0) / max(1e-3, safety_cfg.startup_ramp_sec)))
                        s_r = 0.5 * (1.0 - math.cos(math.pi * u_r))
                        q_ref_ramp_pol = (1.0 - s_r) * q_startup0_pol + s_r * def_q_pol
                        ramp_stand_bfs = runtime.build_stand_cmd_bfs(q_ref_ramp_pol)
                        stand_box_b = (
                            last_det.obj_pos_b
                            if (last_det is not None and last_det.valid)
                            else np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
                        )
                        stand_ori_6d = (
                            last_det.obj_ori_6d
                            if (last_det is not None and last_det.valid)
                            else np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
                        )
                        ramp_obs = RuntimeObservation(
                            base_ang_vel=gyro_p,
                            project_gravity=proj_grav,
                            q_pol=q_sdk[sdk_to_pol],
                            qd_pol=qd_sdk[sdk_to_pol],
                            tracker_obj_pos_b=stand_box_b,
                            tracker_obj_ori_6d=stand_ori_6d,
                            gen_obj_pos_b=stand_box_b,
                            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                            target_obj_pos_b=stand_box_b,
                            target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                            pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                            max_ankle_z_m=kin_st.max_ankle_height_m,
                            obj_z_m=box_rest_z,
                            obj_speed_mps=0.0,
                            goal_dist_xy_m=0.0,
                        )
                        if previous_action is not None:
                            runtime.advance_after_step(ramp_obs, previous_action, override_next_cmd_bfs=ramp_stand_bfs)
                            runtime.step_count = 0
                        _, q_ramp_target_sdk, previous_action, _, _ = runtime.step(ramp_obs, override_cmd_bfs=ramp_stand_bfs)
                    else:
                        q_ramp_target_sdk = def_q_sdk

                    safe_cmd = safety.filter_command(
                        now_sec=time.monotonic(),
                        last_lowstate_sec=rx_sec,
                        q_measured_sdk=q_sdk,
                        qd_measured_sdk=qd_sdk,
                        proj_grav_pelvis=proj_grav,
                        pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                        q_policy_target_sdk=q_ramp_target_sdk,
                        allow_ground_checks=is_grounded_mode,
                    )
                    sdk.send_command(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
                    logged_pos_b = (
                        last_det.obj_pos_b.astype(np.float32)
                        if (last_det is not None and last_det.valid)
                        else np.zeros(3, dtype=np.float32)
                    )
                    logs["t"].append(float(t_tick))
                    logs["loop_dt_ms"].append(float((time.perf_counter() - t_perf) * 1000.0))
                    logs["q_sdk"].append(q_sdk.astype(np.float32))
                    logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
                    logs["obj_pos_b"].append(logged_pos_b)
                    holding = not is_grounded_mode and safe_cmd.mode == "ACTIVE"
                    logs["fsm_state"].append("HANGING_HOLD" if holding else "STARTUP_RAMP")
                    logs["safety_mode"].append(safe_cmd.mode)
                    logs["session_state"].append(session_state if is_session else "")
                    logs["contact_intent"].append(0.0)

                    if safe_cmd.mode == "DAMPING_FAULT":
                        print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                        break
                    rem = control_dt - (time.monotonic() - t_tick)
                    if rem > 0.0:
                        time.sleep(rem)
                    continue

                if is_session:
                    def _make_stand_obs() -> RuntimeObservation:
                        sb = (
                            last_det.obj_pos_b
                            if (last_det is not None and last_det.valid)
                            else np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
                        )
                        so = (
                            last_det.obj_ori_6d
                            if (last_det is not None and last_det.valid)
                            else np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
                        )
                        return RuntimeObservation(
                            base_ang_vel=gyro_p,
                            project_gravity=proj_grav,
                            q_pol=q_sdk[sdk_to_pol],
                            qd_pol=qd_sdk[sdk_to_pol],
                            tracker_obj_pos_b=sb,
                            tracker_obj_ori_6d=so,
                            gen_obj_pos_b=sb,
                            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                            target_obj_pos_b=sb,
                            target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                            pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                            max_ankle_z_m=kin_st.max_ankle_height_m,
                            obj_z_m=box_rest_z,
                            obj_speed_mps=0.0,
                            goal_dist_xy_m=0.0,
                        )

                    def _make_fused_obs(f_out) -> RuntimeObservation:
                        tp_b, tq_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)
                        bp_w = T_W_torso[:3, :3] @ f_out.tracker_obj_pos_b + T_W_torso[:3, 3]
                        fwd_bias_b = cur_grasp_bias_m * kin_st.R_g_torso[0]
                        return RuntimeObservation(
                            base_ang_vel=gyro_p,
                            project_gravity=proj_grav,
                            q_pol=q_sdk[sdk_to_pol],
                            qd_pol=qd_sdk[sdk_to_pol],
                            tracker_obj_pos_b=f_out.tracker_obj_pos_b + fwd_bias_b,
                            tracker_obj_ori_6d=f_out.tracker_obj_ori_6d,
                            gen_obj_pos_b=f_out.gen_obj_pos_b,
                            gen_obj_quat_b=f_out.gen_obj_quat_b,
                            target_obj_pos_b=tp_b,
                            target_obj_quat_b=tq_b,
                            pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                            max_ankle_z_m=kin_st.max_ankle_height_m,
                            obj_z_m=f_out.est_obj_z_above_floor_m,
                            obj_speed_mps=f_out.est_obj_speed_mps,
                            goal_dist_xy_m=float(np.linalg.norm(bp_w[:2] - target_pos_w[:2])),
                        )

                    step_obs: RuntimeObservation
                    step_override: np.ndarray | None = stand_bfs
                    step_fsm_label = session_state
                    step_pos_log = np.zeros(3, dtype=np.float32)

                    if session_state == "GROUND_VERIFY":
                        cur_grasp_bias_m = _step_grasp_bias_m(cur_grasp_bias_m, False)
                        step_obs = _make_stand_obs()
                        lio_ok = args.dry_run or (t_tick - last_lio_rx_sec < lio_watchdog_timeout_sec)
                        if not ground_ok and cam_thread is not None:
                            if ground_req_id == 0:
                                ground_req_id = cam_thread.request_ground_check(write_calib=False)
                            gresp = cam_thread.poll_ground_check()
                            if gresp is not None and gresp[0] == ground_req_id:
                                g_dict = gresp[1]
                                if ground_gate.within_limits(g_dict):
                                    ground_ok = True
                                    print(
                                        f"[GROUND_VERIFY OK] tilt={g_dict['tilt_error_deg']:.3f}deg "
                                        f"height_err={g_dict['height_error_m']*1000:.1f}mm"
                                    )
                                    if gemini and not args.dry_run and not g_dict.get("written_local_calib"):
                                        try:
                                            gid = ground_gate.config_id(Path(args.config), calib_file, net_if)
                                            ground_gate.record(_FUSION_ROOT / "sim2real/logs/real", gid, g_dict, "session_online")
                                        except Exception:
                                            pass
                                else:
                                    if ground_warned_req != ground_req_id:
                                        ground_warned_req = ground_req_id
                                        print(
                                            f"[GROUND_VERIFY] 地面外参超限 (valid={g_dict.get('valid')}, "
                                            f"tilt={g_dict.get('tilt_error_deg')}, height_err={g_dict.get('height_error_m')})，"
                                            "机器人保持 50Hz 稳站。按 [c] 原地稳站自动标定并复核 3 帧，按 [r] 重测，按 [o] 切阻尼。"
                                        )
                                    if ch in ("c", "C"):
                                        print("[GROUND_VERIFY] 正在原地稳站执行地面外参标定与 3 帧复核...")
                                        ground_req_id = cam_thread.request_ground_check(write_calib=True)
                                    elif ch in ("r", "R"):
                                        ground_req_id = cam_thread.request_ground_check(write_calib=False)
                        if ground_ok and lio_ok:
                            ground_verified = True
                            if cam_thread is not None:
                                cam_thread.enable_acquisition()
                            session_state = "SEARCH_AND_STAND"
                            step_fsm_label = session_state
                            print(
                                "[READY] 站立/地面/雷达全部验收通过！进入原地稳站等箱(SEARCH_AND_STAND)。"
                                "请先一次性放足 40~45 cm 弯腰吊绳松弛余量，再放入纸箱（静止 1.5s 免按键自动启动）。"
                                "控制：[p]/[Space] 暂停与恢复 | [o] 全局纯阻尼。"
                            )
                        if previous_action is not None:
                            runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=stand_bfs)
                            runtime.step_count = 0

                    elif session_state == "SEARCH_AND_STAND":
                        if cam_thread is not None:
                            cam_thread.set_reacquire_blocked(False)
                        if ch in ("p", "P", " "):
                            if planner is not None:
                                planner.cancel()
                            preplan_mode = ""
                            settle_anchor_gt = None
                            box_settle_ticks = 0
                            pause_events += 1
                            runtime.pause_to_stand(holding_box=False)
                            session_state = "PAUSED_STAND"
                            step_fsm_label = session_state
                            step_obs = _make_stand_obs()
                            step_override = None if runtime.is_paused else stand_bfs
                            print("[PAUSED · STAND] 已暂停自动搜箱，双脚稳站中。按 [p]/[Space] 恢复 | 按 [o] 切阻尼。")
                            if previous_action is not None:
                                runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=step_override, planner=None)
                        else:
                            if preplan_mode == "start" and fusion_initialized:
                                fused = fusion_fsm.update(
                                    vision_det=last_det,
                                    has_new_vision_frame=has_new_cam,
                                    kin=kin_st,
                                    contact_intent=0.0,
                                    T_W_torso=T_W_torso,
                                    settled=False,
                                )
                                cur_grasp_bias_m = grasp_x_offset_m if fused.state == "VISION_TRACK" else 0.0
                                step_obs = _make_fused_obs(fused)
                                step_pos_log = fused.tracker_obj_pos_b.astype(np.float32)
                                res = planner.poll(step_idx, runtime.act_buf_len) if planner is not None else None
                                if res is not None:
                                    runtime.activate_autonomous_from_stand(step_obs, precomputed_init_plan_bfs=res[1])
                                    first_block_ready = True
                                    preplan_mode = ""
                                    last_active_box_w = (
                                        T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                                    ).copy()
                                    box_shift_streak = 0
                                    post_place_rising = False
                                    session_state = "CARRY_ACTIVE"
                                    step_fsm_label = fused.state
                                    step_override = None
                                    print("[CARRY_ACTIVE] 箱子静止锁定完成，自动启动搬运！按 [p]/[Space] 随时暂停 | 按 [o] 全局纯阻尼。")
                                elif planner is not None and planner.error:
                                    print(f"[SEARCH_AND_STAND] 初始规划未就绪 ({planner.error})，保持稳站等待重试。")
                                    planner.cancel()
                                    preplan_mode = ""
                                    box_settle_ticks = 0
                                    settle_anchor_gt = None
                                    step_override = None if runtime.is_paused else stand_bfs
                                else:
                                    step_override = None if runtime.is_paused else stand_bfs
                                if previous_action is not None and session_state != "CARRY_ACTIVE":
                                    runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=step_override, planner=None)
                                    if not runtime.is_paused:
                                        runtime.step_count = 0
                            else:
                                cur_grasp_bias_m = _step_grasp_bias_m(cur_grasp_bias_m, False)
                                step_obs = _make_stand_obs()
                                if last_det is not None and last_det.valid:
                                    step_pos_log = last_det.obj_pos_b.astype(np.float32)
                                if (
                                    last_det is not None
                                    and (not vision_stale)
                                    and (not camera_error)
                                    and valid_start_box(last_det, kin_st, box_cfg)
                                ):
                                    p_gt = kin_st.R_g_torso @ last_det.obj_pos_b
                                    if settle_anchor_gt is None or float(np.linalg.norm(p_gt - settle_anchor_gt)) > 0.03:
                                        settle_anchor_gt = p_gt.copy()
                                        box_settle_ticks = 1
                                    else:
                                        box_settle_ticks += 1
                                    if box_settle_ticks * control_dt >= args.box_settle_sec:
                                        if not args.dry_run:
                                            g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, lio_mapper, T_wlio_mid_latest)
                                            lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_mid_latest)
                                            T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_latest)
                                        box_pos_w = T_W_torso[:3, :3] @ last_det.obj_pos_b + T_W_torso[:3, 3]
                                        if move_xy is not None:
                                            target_pos_w = np.array(
                                                [box_pos_w[0] + move_xy[0], box_pos_w[1] + move_xy[1], box_rest_z],
                                                dtype=np.float64,
                                            )
                                        gdist = float(np.linalg.norm(target_pos_w[:2] - box_pos_w[:2]))
                                        if gdist < 0.55:
                                            if t_tick - last_near_warn_sec >= 2.0:
                                                last_near_warn_sec = t_tick
                                                print(
                                                    f"[SEARCH_AND_STAND] 箱子距目标过近 ({gdist:.2f}m < 0.55m)，"
                                                    "拒绝启动并保持原地稳站，请调整箱位或目标。"
                                                )
                                        elif planner is not None and planner.can_request():
                                            ref_fwd_q = rotmat_to_quat_np(kin_st.R_g_torso.T)
                                            fusion_fsm.reset(
                                                init_pos_b=last_det.obj_pos_b,
                                                init_quat_b=last_det.obj_quat_b,
                                                ref_forward_quat_b=ref_fwd_q,
                                            )
                                            fusion_initialized = True
                                            target_quat_w = synchronize_target_quat_c4(
                                                raw_target_quat_w, T_W_torso, fusion_fsm._last_quat_b
                                            )
                                            fused_init = fusion_fsm.update(
                                                vision_det=last_det,
                                                has_new_vision_frame=True,
                                                kin=kin_st,
                                                contact_intent=0.0,
                                                T_W_torso=T_W_torso,
                                                settled=False,
                                            )
                                            cur_grasp_bias_m = grasp_x_offset_m if fused_init.state == "VISION_TRACK" else 0.0
                                            init_obs = _make_fused_obs(fused_init)
                                            seed_cmd = runtime.build_stand_cmd_bfs(init_obs.q_pol)
                                            if runtime._resolve_init_cmd_mode() != "zero_stand":
                                                seed_cmd = runtime.build_walk_guide_cmd_bfs(init_obs.q_pol, init_obs.gen_obj_pos_b)
                                            runtime._init_cmd_exec_hist(seed_cmd)
                                            runtime._fill_gen_obs_buffer(init_obs)
                                            planner.request(step_idx, runtime.gen_obs_buffer, runtime.default_seed)
                                            preplan_mode = "start"
                                else:
                                    settle_anchor_gt = None
                                    box_settle_ticks = 0
                                step_override = None if runtime.is_paused else stand_bfs
                                if previous_action is not None:
                                    runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=step_override, planner=None)
                                    if not runtime.is_paused:
                                        runtime.step_count = 0

                    elif session_state == "CARRY_ACTIVE":
                        fused = fusion_fsm.update(
                            vision_det=last_det,
                            has_new_vision_frame=has_new_cam,
                            kin=kin_st,
                            contact_intent=float(runtime.current_cmd_36_pol[35]),
                            T_W_torso=T_W_torso,
                            settled=runtime.is_latched and not runtime.is_safe_standing,
                        )
                        if (
                            (not post_place_rising)
                            and (not runtime.is_latched)
                            and runtime.has_lifted_box
                            and (runtime.max_obj_z > box_rest_z + 0.15)
                            and (fused.est_obj_z_above_floor_m < box_rest_z + 0.04)
                            and (float(runtime.current_cmd_36_pol[35]) < 0.25)
                        ):
                            _bpw_rel = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                            if float(np.linalg.norm(_bpw_rel[:2] - target_pos_w[:2])) < rt_cfg.settle_latch_xy_thresh:
                                post_place_rising = True
                        cur_grasp_bias_m = _step_grasp_bias_m(
                            cur_grasp_bias_m,
                            fused.state == "VISION_TRACK"
                            and (not post_place_rising)
                            and (not runtime.is_latched)
                            and (not runtime.is_safe_standing),
                        )
                        step_obs = _make_fused_obs(fused)
                        step_pos_log = fused.tracker_obj_pos_b.astype(np.float32)
                        step_fsm_label = fused.state
                        step_override = None
                        holding_now = (fused.state == "BLIND_FK_LOCK") or (
                            runtime.has_lifted_box and float(runtime.current_cmd_36_pol[35]) > 0.5
                        )
                        if cam_thread is not None:
                            cam_thread.set_reacquire_blocked(holding_now)

                        if ch in ("p", "P", " "):
                            if planner is not None:
                                planner.cancel()
                            runtime.pause_to_stand(holding_box=holding_now, q_hold_pol=runtime.current_cmd_36_pol[:29])
                            pause_events += 1
                            session_state = "PAUSED_STAND"
                            step_fsm_label = session_state
                            if holding_now:
                                print("[PAUSED · HOLDING BOX] 双手抱箱双脚稳站中！按 [p]/[Space] 恢复继续搬运 | 按 [o] 切阻尼。")
                            else:
                                print("[PAUSED · STAND] 空手双脚稳站暂停中！按 [p]/[Space] 恢复搜箱/搬运 | 按 [o] 切阻尼。")
                            if previous_action is not None:
                                runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=None, planner=None)
                        elif (not holding_now) and (vision_stale or fused.vision_lost_timeout or bool(camera_error)):
                            reacquire_events += 1
                            if planner is not None:
                                planner.cancel()
                            if cam_thread is not None:
                                cam_thread.request_reacquire()
                            runtime.pause_to_stand(holding_box=False)
                            settle_anchor_gt = None
                            box_settle_ticks = 0
                            preplan_mode = ""
                            last_active_box_w = None
                            box_shift_streak = 0
                            session_state = "SEARCH_AND_STAND"
                            step_fsm_label = session_state
                            print("[VISION REACQUIRE] 箱子移出视野，平滑退回原地双脚稳站并重启 YOLOE 搜箱...")
                            if previous_action is not None:
                                runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=None, planner=None)
                        else:
                            det_box_w = (
                                T_W_torso[:3, :3] @ last_det.obj_pos_b + T_W_torso[:3, 3]
                                if (last_det is not None and last_det.valid)
                                else None
                            )
                            grasp_closing = float(runtime.current_cmd_36_pol[35]) > 0.30
                            if (
                                (not holding_now)
                                and (not grasp_closing)
                                and has_new_cam
                                and det_box_w is not None
                                and last_active_box_w is not None
                            ):
                                shift_xy = float(np.linalg.norm(det_box_w[:2] - last_active_box_w[:2]))
                                if shift_xy > 0.20:
                                    box_shift_streak += 1
                                else:
                                    box_shift_streak = 0
                                    if shift_xy <= 0.05:
                                        last_active_box_w[:2] = 0.95 * last_active_box_w[:2] + 0.05 * det_box_w[:2]
                                        last_active_box_w[2] = det_box_w[2]
                            elif holding_now or grasp_closing:
                                box_shift_streak = 0

                            if box_shift_streak >= 3 and last_det is not None and last_det.valid:
                                box_shift_streak = 0
                                reacquire_events += 1
                                ref_fwd_q = rotmat_to_quat_np(kin_st.R_g_torso.T)
                                fusion_fsm.reset(
                                    init_pos_b=last_det.obj_pos_b,
                                    init_quat_b=last_det.obj_quat_b,
                                    ref_forward_quat_b=ref_fwd_q,
                                )
                                fused = fusion_fsm.update(
                                    vision_det=last_det,
                                    has_new_vision_frame=True,
                                    kin=kin_st,
                                    contact_intent=float(runtime.current_cmd_36_pol[35]),
                                    T_W_torso=T_W_torso,
                                    settled=False,
                                )
                                if move_xy is not None:
                                    new_box_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                                    target_pos_w = np.array(
                                        [new_box_w[0] + move_xy[0], new_box_w[1] + move_xy[1], box_rest_z],
                                        dtype=np.float64,
                                    )
                                target_quat_w = synchronize_target_quat_c4(
                                    raw_target_quat_w, T_W_torso, fusion_fsm._last_quat_b
                                )
                                step_obs = _make_fused_obs(fused)
                                step_pos_log = fused.tracker_obj_pos_b.astype(np.float32)
                                if planner is not None:
                                    planner.cancel()
                                runtime.gen_plan_step = runtime.step_count - runtime.gen_interval
                                last_active_box_w = (
                                    T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                                ).copy()
                                print("[VISION REACQUIRE] 检测到箱子在世界系移动 >20cm，已实时重锚目标并重新规划！")
                            elif (not holding_now) and det_box_w is not None and last_active_box_w is None:
                                last_active_box_w = det_box_w.copy()

                            lio_lost = (not args.dry_run) and (t_tick - last_lio_rx_sec >= lio_watchdog_timeout_sec)
                            if lio_lost:
                                if planner is not None:
                                    planner.cancel()
                                runtime.pause_to_stand(holding_box=holding_now, q_hold_pol=runtime.current_cmd_36_pol[:29])
                                session_state = "SAFE_STAND"
                                step_fsm_label = session_state
                                print("[SAFE_STAND] 雷达 LIO 超时，已平滑降级为 50Hz 双脚稳站（绝不自动切阻尼）。按 [p] 重试 | 按 [o] 切阻尼。")
                                if previous_action is not None:
                                    runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=None, planner=None)
                            else:
                                if previous_action is not None:
                                    runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=None, planner=planner)
                                if planner is not None and planner.error:
                                    soft_err = planner.error
                                    planner.cancel()
                                    runtime.pause_to_stand(holding_box=holding_now, q_hold_pol=runtime.current_cmd_36_pol[:29])
                                    session_state = "SAFE_STAND"
                                    step_fsm_label = session_state
                                    print(
                                        f"[SAFE_STAND] 规划软异常 ({soft_err})，已平滑降级为 50Hz 双脚稳站（绝不自动切阻尼）。"
                                        "按 [p] 重试 | 按 [o] 切阻尼。"
                                    )
                                elif runtime.is_latched and not runtime.is_safe_standing:
                                    completed_cycles += 1
                                    if planner is not None:
                                        planner.cancel()
                                    session_state = "SAFE_STAND"
                                    step_fsm_label = session_state
                                    print(
                                        f"[TASK DONE] 第 {completed_cycles} 轮搬箱完成！保持 50Hz 双脚稳站（绝不自动切阻尼）。"
                                        "按 [p]/[Space] 进入下一轮搜箱 | 拉紧吊架后按 [o] 切阻尼退场。"
                                    )

                    elif session_state == "PAUSED_STAND":
                        cur_grasp_bias_m = _step_grasp_bias_m(cur_grasp_bias_m, False)
                        holding_pause = bool(runtime.is_paused and runtime.pause_holding_box)
                        if cam_thread is not None:
                            cam_thread.set_reacquire_blocked(holding_pause)
                        if fusion_initialized:
                            fused = fusion_fsm.update(
                                vision_det=last_det,
                                has_new_vision_frame=has_new_cam,
                                kin=kin_st,
                                contact_intent=1.0 if holding_pause else 0.0,
                                T_W_torso=T_W_torso,
                                settled=False,
                            )
                            step_obs = _make_fused_obs(fused)
                            step_pos_log = fused.tracker_obj_pos_b.astype(np.float32)
                        else:
                            step_obs = _make_stand_obs()
                        step_override = None if runtime.is_paused else stand_bfs

                        if preplan_mode == "resume_hold":
                            res = planner.poll(step_idx, runtime.act_buf_len) if planner is not None else None
                            if res is not None:
                                runtime.resume_from_pause(step_obs, precomputed_init_plan_bfs=res[1])
                                preplan_mode = ""
                                session_state = "CARRY_ACTIVE"
                                step_fsm_label = fusion_fsm.state
                                step_override = None
                                print("[RESUMED · HOLDING BOX] 已从抱箱稳站恢复自主搬运！")
                            elif planner is not None and planner.error:
                                print(f"[PAUSED · HOLDING BOX] 恢复规划未就绪 ({planner.error})，继续抱箱稳站，可再按 [p] 重试。")
                                planner.cancel()
                                preplan_mode = ""
                        elif ch in ("p", "P", " "):
                            if holding_pause:
                                if planner is not None and planner.can_request():
                                    hold_cmd = runtime.current_cmd_36_bfs.copy()
                                    hold_cmd[29:35] = 0.0
                                    hold_cmd[35] = 1.0
                                    runtime._init_cmd_exec_hist(hold_cmd)
                                    runtime._fill_gen_obs_buffer(step_obs)
                                    planner.request(step_idx, runtime.gen_obs_buffer, runtime.default_seed)
                                    preplan_mode = "resume_hold"
                            else:
                                if planner is not None:
                                    planner.cancel()
                                preplan_mode = ""
                                settle_anchor_gt = None
                                box_settle_ticks = 0
                                last_active_box_w = None
                                box_shift_streak = 0
                                if cam_thread is not None:
                                    cam_thread.request_reacquire()
                                session_state = "SEARCH_AND_STAND"
                                step_fsm_label = session_state
                                print("[RESUMED] 已恢复原地稳站自动搜箱。")
                        if previous_action is not None and session_state == "PAUSED_STAND":
                            runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=step_override, planner=None)

                    else:  # SAFE_STAND
                        cur_grasp_bias_m = _step_grasp_bias_m(cur_grasp_bias_m, False)
                        if cam_thread is not None:
                            cam_thread.set_reacquire_blocked(False)
                        step_obs = _make_stand_obs()
                        step_override = None if (runtime.is_paused or runtime.is_latched) else stand_bfs
                        if ch in ("p", "P", " "):
                            if planner is not None:
                                planner.cancel()
                            preplan_mode = ""
                            settle_anchor_gt = None
                            box_settle_ticks = 0
                            last_active_box_w = None
                            box_shift_streak = 0
                            runtime.is_latched = False
                            runtime.is_safe_standing = False
                            runtime.is_paused = False
                            runtime.pause_holding_box = False
                            if cam_thread is not None:
                                cam_thread.request_reacquire()
                            session_state = "SEARCH_AND_STAND"
                            step_fsm_label = session_state
                            step_override = stand_bfs
                            print("[SEARCH_AND_STAND] 已重新进入原地稳站等箱。")
                        if previous_action is not None:
                            runtime.advance_after_step(step_obs, previous_action, override_next_cmd_bfs=step_override, planner=None)

                    _, q_target_sdk, previous_action, _, _ = runtime.step(step_obs, override_cmd_bfs=step_override)
                    safe_cmd = safety.filter_command(
                        now_sec=time.monotonic(),
                        last_lowstate_sec=rx_sec,
                        q_measured_sdk=q_sdk,
                        qd_measured_sdk=qd_sdk,
                        proj_grav_pelvis=proj_grav,
                        pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                        q_policy_target_sdk=q_target_sdk,
                        allow_ground_checks=True,
                    )
                    active_carry_arm = (
                        (
                            session_state == "CARRY_ACTIVE"
                            and (not post_place_rising)
                            and (not runtime.is_latched)
                            and (not runtime.is_safe_standing)
                        )
                        or (session_state == "PAUSED_STAND" and runtime.is_paused and runtime.pause_holding_box)
                    )
                    active_standup_damp = (
                        (session_state == "CARRY_ACTIVE" and post_place_rising and kin_st.pelvis_height_above_floor_m >= 0.54)
                        or (session_state == "SAFE_STAND" and runtime.is_latched and not runtime.is_safe_standing)
                    )
                    cur_arm_scale = _step_arm_scale(cur_arm_scale, active_carry_arm)
                    cur_standup_kd = _step_standup_kd(cur_standup_kd, active_standup_damp)
                    kp_tx = safe_cmd.kp_cmd_sdk.copy()
                    kd_tx = safe_cmd.kd_cmd_sdk.copy()
                    if safe_cmd.mode == "ACTIVE":
                        if cur_arm_scale != 1.0:
                            kp_tx[15:29] *= cur_arm_scale
                            kd_tx[15:29] *= cur_arm_scale
                        if cur_standup_kd != 1.0:
                            kd_tx[:15] *= cur_standup_kd
                    sdk.send_command(safe_cmd.q_cmd_sdk, kp_tx, kd_tx)
                    logs["t"].append(float(t_tick))
                    logs["loop_dt_ms"].append(float((time.perf_counter() - t_perf) * 1000.0))
                    logs["q_sdk"].append(q_sdk.astype(np.float32))
                    logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
                    logs["obj_pos_b"].append(step_pos_log)
                    logs["fsm_state"].append(step_fsm_label)
                    logs["safety_mode"].append(safe_cmd.mode)
                    logs["session_state"].append(session_state)
                    logs["contact_intent"].append(float(runtime.current_cmd_36_pol[35]))

                    if safe_cmd.mode == "DAMPING_FAULT":
                        print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                        break
                    rem = control_dt - (time.monotonic() - t_tick)
                    if rem > 0.0:
                        time.sleep(rem)
                    continue

                # Build one observation per tick. The just-read state and previous action
                # belong to the same history update, as in the post-physics simulator.
                if not fusion_initialized:
                    if enable_gen and wait_ground and not args.dry_run:
                        # Anchor world origin AFTER feet are grounded and balanced, not while suspended.
                        g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, lio_mapper, T_wlio_mid_latest)
                        lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_mid_latest)
                        T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_latest)
                    ref_fwd_q = rotmat_to_quat_np(kin_st.R_g_torso.T)
                    carton_missing = (
                        masks is not None and cam_thread is not None and not cam_thread._acquired.is_set()
                    )
                    if enable_gen and (
                        carton_missing
                        or camera_streak < fusion_fsm.reacquire_vision_frames
                        or vision_stale
                        or not valid_start_box(last_det, kin_st, box_cfg)
                    ):
                        hold_safe_stand_no_box = True
                        fault = fault or "initial_box_unconfirmed"
                        fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
                        print(
                            f"[G1 Onboard] Box not confirmed, autonomous start refused "
                            f"(missing={carton_missing}, streak={camera_streak}, stale={vision_stale}, "
                            f"det={None if last_det is None else (last_det.valid, round(last_det.confidence, 2), np.round(kin_st.R_g_torso @ last_det.obj_pos_b - np.array([0, 0, kin_st.z_floor_in_g_torso]), 3).tolist())})."
                        )
                    elif args.level == "3_stand_vision" and carton_missing:
                        fault = fault or "initial_box_unconfirmed"
                    confirmed = last_det is not None and last_det.valid and not hold_safe_stand_no_box
                    fusion_fsm.reset(
                        init_pos_b=last_det.obj_pos_b if confirmed else np.array(
                            [0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z]
                        ),
                        init_quat_b=last_det.obj_quat_b if confirmed else ref_fwd_q,
                        ref_forward_quat_b=ref_fwd_q,
                    )
                    if enable_gen:
                        target_quat_w = synchronize_target_quat_c4(raw_target_quat_w, T_W_torso, fusion_fsm._last_quat_b)
                    fusion_initialized = True

                fused = fusion_fsm.update(
                    vision_det=last_det,
                    has_new_vision_frame=has_new_cam,
                    kin=kin_st,
                    contact_intent=float(runtime.current_cmd_36_pol[35]),
                    T_W_torso=T_W_torso,
                    settled=runtime.is_latched and not runtime.is_safe_standing,
                )
                t_pos_b, t_quat_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)
                box_pos_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                if (
                    enable_gen
                    and runtime_active
                    and (not post_place_rising)
                    and (not runtime.is_latched)
                    and runtime.has_lifted_box
                    and (runtime.max_obj_z > box_rest_z + 0.15)
                    and (fused.est_obj_z_above_floor_m < box_rest_z + 0.04)
                    and (float(runtime.current_cmd_36_pol[35]) < 0.25)
                    and (float(np.linalg.norm(box_pos_w[:2] - target_pos_w[:2])) < rt_cfg.settle_latch_xy_thresh)
                ):
                    post_place_rising = True
                if not runtime_active:
                    cur_grasp_bias_m = grasp_x_offset_m if fused.state == "VISION_TRACK" else 0.0
                else:
                    cur_grasp_bias_m = _step_grasp_bias_m(
                        cur_grasp_bias_m,
                        fused.state == "VISION_TRACK"
                        and (not post_place_rising)
                        and (not runtime.is_latched)
                        and (not runtime.is_safe_standing),
                    )
                fwd_bias_b = cur_grasp_bias_m * kin_st.R_g_torso[0]
                rt_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_sdk[sdk_to_pol],
                    qd_pol=qd_sdk[sdk_to_pol],
                    tracker_obj_pos_b=fused.tracker_obj_pos_b + fwd_bias_b,
                    tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
                    gen_obj_pos_b=fused.gen_obj_pos_b,
                    gen_obj_quat_b=fused.gen_obj_quat_b,
                    target_obj_pos_b=t_pos_b,
                    target_obj_quat_b=t_quat_b,
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=fused.est_obj_z_above_floor_m,
                    obj_speed_mps=fused.est_obj_speed_mps,
                    goal_dist_xy_m=float(np.linalg.norm(box_pos_w[:2] - target_pos_w[:2])),
                )

                if enable_gen and not hold_safe_stand_no_box and not runtime.is_safe_standing:
                    reason = ""
                    if fault:
                        reason = fault
                    elif t_tick - last_lio_rx_sec >= lio_watchdog_timeout_sec:
                        reason = "lio_timeout"
                    elif fused.state != "BLIND_FK_LOCK" and (vision_stale or fused.vision_lost_timeout):
                        reason = "vision_timeout"
                    elif not runtime_active and not valid_start_box(last_det, kin_st, box_cfg):
                        reason = "box_lost_during_preplan"
                    if reason:
                        fault = fault or reason
                        if runtime_active:
                            runtime.trigger_safe_stand()
                        else:
                            hold_safe_stand_no_box = True
                            fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)

                if previous_action is not None:
                    if runtime_active:
                        runtime.advance_after_step(
                            rt_obs, previous_action, override_next_cmd_bfs=fixed_stand_bfs, planner=planner
                        )
                    else:
                        runtime.advance_after_step(
                            rt_obs, previous_action, override_next_cmd_bfs=runtime.build_stand_cmd_bfs(def_q_pol)
                        )
                        runtime.step_count = 0

                if not runtime_active:
                    if planner is not None and not hold_safe_stand_no_box:
                        if planner.pending is None:
                            seed_cmd = runtime.build_stand_cmd_bfs(rt_obs.q_pol)
                            if runtime._resolve_init_cmd_mode() != "zero_stand":
                                seed_cmd = runtime.build_walk_guide_cmd_bfs(rt_obs.q_pol, rt_obs.gen_obj_pos_b)
                            runtime._init_cmd_exec_hist(seed_cmd)
                            runtime._fill_gen_obs_buffer(rt_obs)
                            planner.request(step_idx, runtime.gen_obs_buffer, runtime.default_seed)
                        result = planner.poll(step_idx, runtime.act_buf_len)
                        if result is not None:
                            runtime.activate_autonomous_from_stand(rt_obs, precomputed_init_plan_bfs=result[1])
                            first_block_ready = True
                            runtime_active = True
                        elif planner.error:
                            hold_safe_stand_no_box = True
                            fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
                    else:
                        runtime_active = True
                if planner is not None and planner.error:
                    fault = fault or planner.error

                _, q_target_sdk, previous_action, _, _ = runtime.step(
                    rt_obs, override_cmd_bfs=fixed_stand_bfs if runtime_active else runtime.build_stand_cmd_bfs(def_q_pol)
                )
                safe_cmd = safety.filter_command(
                    now_sec=time.monotonic(),
                    last_lowstate_sec=rx_sec,
                    q_measured_sdk=q_sdk,
                    qd_measured_sdk=qd_sdk,
                    proj_grav_pelvis=proj_grav,
                    pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                    q_policy_target_sdk=q_target_sdk,
                    allow_ground_checks=is_grounded_mode,
                )
                active_carry_arm = (
                    enable_gen
                    and runtime_active
                    and (not post_place_rising)
                    and (not hold_safe_stand_no_box)
                    and (not runtime.is_latched)
                    and (not runtime.is_safe_standing)
                )
                active_standup_damp = (
                    enable_gen
                    and runtime_active
                    and (
                        (post_place_rising and kin_st.pelvis_height_above_floor_m >= 0.54)
                        or (runtime.is_latched and not runtime.is_safe_standing)
                    )
                )
                cur_arm_scale = _step_arm_scale(cur_arm_scale, active_carry_arm)
                cur_standup_kd = _step_standup_kd(cur_standup_kd, active_standup_damp)
                kp_tx = safe_cmd.kp_cmd_sdk.copy()
                kd_tx = safe_cmd.kd_cmd_sdk.copy()
                if safe_cmd.mode == "ACTIVE":
                    if cur_arm_scale != 1.0:
                        kp_tx[15:29] *= cur_arm_scale
                        kd_tx[15:29] *= cur_arm_scale
                    if cur_standup_kd != 1.0:
                        kd_tx[:15] *= cur_standup_kd
                sdk.send_command(safe_cmd.q_cmd_sdk, kp_tx, kd_tx)

                logs["t"].append(float(t_tick))
                logs["loop_dt_ms"].append(float((time.perf_counter() - t_perf) * 1000.0))
                logs["q_sdk"].append(q_sdk.astype(np.float32))
                logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
                logs["obj_pos_b"].append(fused.tracker_obj_pos_b.astype(np.float32))
                logs["fsm_state"].append(fused.state if runtime_active else "ACTIVE_PREPLAN")
                logs["safety_mode"].append(safe_cmd.mode)
                logs["session_state"].append("")
                logs["contact_intent"].append(float(runtime.current_cmd_36_pol[35]))

                if safe_cmd.mode == "DAMPING_FAULT":
                    print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                    break

                rem = control_dt - (time.monotonic() - t_tick)
                if rem > 0.0:
                    time.sleep(rem)
    except _SignalInterrupt as exc:
        fault = fault or exc.reason
        print(f"[G1 Onboard] Received {exc.reason} -> entering damping hold before exit.")
    except KeyboardInterrupt:
        fault = fault or "operator_interrupt"
        print("[G1 Onboard] Operator Ctrl+C -> entering damping hold before exit.")
    except Exception as exc:
        fault = fault or f"controller_exception({type(exc).__name__})"
        raise
    finally:
        for sig_num, old_h in prev_sig_handlers.items():
            try:
                signal.signal(sig_num, old_h)
            except (ValueError, OSError):
                pass
        # =====================================================================
        # PHASE 4: attempt the configured damping hold and record any write failures
        # =====================================================================
        damped_frames = sdk.enter_damping_and_hold(duration_sec=damping_hold_sec)
        sdk_fault = getattr(sdk, "fault_reason", "")
        safety_fault = safety.fault_reason
        if is_session and safety_fault == "operator_estop_key" and not sdk_fault and not fault:
            exit_reason = exit_reason or "operator_estop_key"
            fault = ""
        else:
            fault = sdk_fault or safety_fault or fault
            if not is_session:
                if enable_gen and not first_block_ready:
                    fault = fault or "no_autonomous_plan_executed"
                elif enable_gen and not args.dry_run and not runtime.is_latched:
                    fault = fault or "task_incomplete"
        if damped_frames > 0:
            print(f"[G1 Onboard] {damped_frames} pure-damping (kp=0) writes accepted locally (dry_run={args.dry_run}).")
        if not args.dry_run and isinstance(sdk, UnitreeG1LowLevelBridge) and getattr(sdk, "_lowcmd_active", False):
            sdk.hold_damping_until_enter()
        sdk.stop()
        if cam_thread is not None:
            cam_thread.stop()
        if gen_pool is not None:
            gen_pool.shutdown(wait=False)
        lio_sock.close()
        if logs["t"]:
            out_npz = Path(args.log_out).resolve()
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                str(out_npz),
                level=np.asarray(args.level),
                dry_run=np.asarray(args.dry_run),
                expected_steps=np.asarray(int(args.max_steps)),
                support_confirmed=np.asarray(support_confirmed),
                support_wait_ticks=np.asarray(max(0, len(logs["t"]) - args.max_steps)),
                fault_reason=np.asarray(fault),
                exit_reason=np.asarray(exit_reason or fault),
                ground_verified=np.asarray(ground_verified),
                pause_events=np.asarray(pause_events),
                reacquire_events=np.asarray(reacquire_events),
                completed_cycles=np.asarray(completed_cycles),
                damping_writes=np.asarray(damped_frames),
                write_failures=np.asarray(getattr(sdk, "write_failures", 0)),
                task_latched=np.asarray(runtime.is_latched and not runtime.is_safe_standing),
                planner_requests=np.asarray(planner.requests if planner is not None else 0),
                planner_worker_ms=np.asarray(planner.worker_ms if planner is not None else []),
                planner_delivery_ms=np.asarray(planner.latencies_ms if planner is not None else []),
                t=np.asarray(logs["t"]),
                loop_dt_ms=np.asarray(logs["loop_dt_ms"], dtype=np.float32),
                q_sdk=np.asarray(logs["q_sdk"]),
                q_cmd=np.asarray(logs["q_cmd"]),
                obj_pos_b=np.asarray(logs["obj_pos_b"]),
                fsm_state=np.asarray(logs["fsm_state"]),
                safety_mode=np.asarray(logs["safety_mode"]),
                session_state=np.asarray(logs["session_state"]),
                contact_intent=np.asarray(logs["contact_intent"], dtype=np.float32),
            )
            p99_ms = float(np.percentile(logs["loop_dt_ms"], 99.0))
            print(
                f"[G1 Onboard] Saved black-box log ({len(logs['t'])} steps, loop P99={p99_ms:.2f} ms) -> {out_npz}"
            )

    if fault:
        raise RuntimeError(f"Onboard run aborted: {fault}")


if __name__ == "__main__":
    main()
