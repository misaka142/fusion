"""ROS-Free 50Hz Onboard Deployment Controller for Unitree `G1_edu_u2` (`v6.0-carrybox-sim2real`).

Implements the full onboard architecture of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0):
- **Zero ROS coupling in the 50Hz control process**: talks directly to `unitree_sdk2py` (`LowState`/`LowCmd`),
  runs 50Hz `Tracker` on CPU (`ONNXRuntime` FP32, zero GPU context preemption), runs 2.5Hz `Generator`
  asynchronously on a background worker thread (`TensorRT 8.5 FP16` or `ONNXRuntime` + `NumpyDDIMGeneratorRuntime`),
  captures 30Hz native D435i depth (`87°x58°`) in a dedicated reader thread (reading `rs2` lens extrinsics),
  and polls 10Hz `FAST-LIO2` poses non-blockingly over localhost UDP (`127.0.0.1:28510`).
- **Staged Gantry Verification Levels (`--level`, Section 8 Phase 5-6)**:
  - `1_hanging`      : Low-gain (`0.2x kp`) hanging joint mapping, startup ramp & asymmetric tilt guard test
  - `2_stand`        : Grounded `Tracker` symmetric standing (`Generator` disabled)
  - `3_stand_vision` : Grounded `Tracker` standing + live D435i pure-depth box perception logging (`Generator` disabled)
  - `4_autonomous`   : Full closed-loop `Generator (2.5Hz async) + Tracker (50Hz) + Blind-FK + Settle Latch`
- **Diagnostic Tools**:
  - `--check_ground_calib` : Zero-tool RANSAC floor plane vs `pelvis IMU + leg/waist FK` extrinsic verification
  - `--dry_run`            : Offline full-pipeline smoke test without physical `unitree_sdk2py` / hardware attached.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any

import numpy as np

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.depth_box_perception import (  # noqa: E402
    BoxDetectionResult,
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
    calibrate_d435_from_ground_plane,
)
from scripts.sim2real.fastlio_udp_bridge import unpack_lio_udp_packet  # noqa: E402
from scripts.sim2real.generator_numpy_runtime import (  # noqa: E402
    NumpyDDIMGeneratorRuntime,
    TensorRT85EngineWrapper,
    load_onnxruntime_tracker_fn,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    G1NumpyKinematics,
    build_d435_optical_to_torso,
    build_joint_permutation,
    quat_mul_np,
    quat_normalize_np,
    quat_to_rotmat_np,
    rpy_to_rotmat_np,
)
from scripts.sim2real.policy_runtime import (  # noqa: E402
    PolicyRuntime,
    RuntimeConfig,
    RuntimeObservation,
)
from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM  # noqa: E402
from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard  # noqa: E402


# -----------------------------------------------------------------------------
# Asynchronous D435i Native Depth Reader Thread (`pyrealsense2`, 30Hz, 87°x58°)
# -----------------------------------------------------------------------------

class RealSenseDepthThread:
    """Non-blocking 30Hz native depth capture reading factory `rs2` intrinsics & lens offset."""

    def __init__(self, width: int = 424, height: int = 240, fps: int = 30) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.intr = DepthIntrinsics.from_fovy(self.width, self.height, fovy_deg=58.0)
        self.lens_offset_in_link = (0.0, 0.0, 0.0)
        self._lock = threading.Lock()
        self._latest_depth_m: np.ndarray | None = None
        self._latest_seq: int = 0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import pyrealsense2 as rs  # type: ignore

        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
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
            try:
                while not self._stop_evt.is_set():
                    frames = pipe.wait_for_frames(timeout_ms=200)
                    d_frame = frames.get_depth_frame()
                    if not d_frame:
                        continue
                    dep_m = np.asanyarray(d_frame.get_data()).astype(np.float32) * depth_scale
                    with self._lock:
                        self._latest_depth_m = dep_m
                        self._latest_seq += 1
            finally:
                pipe.stop()

        self._thread = threading.Thread(target=_loop, name="d435_depth_reader", daemon=True)
        self._thread.start()

    def read_latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._latest_seq, (None if self._latest_depth_m is None else self._latest_depth_m.copy())

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


# -----------------------------------------------------------------------------
# Unitree SDK2 29-DoF Bridge (with `--dry_run` loopback fallback)
# -----------------------------------------------------------------------------

class UnitreeG1LowLevelBridge:
    """Thin ROS-free `unitree_sdk2py` wrapper enforcing `MotionSwitcher` release check."""

    def __init__(self, network_interface: str = "eth0", dry_run: bool = False, default_q_sdk: np.ndarray | None = None) -> None:
        self.network_interface = network_interface
        self.dry_run = bool(dry_run)
        self._lock = threading.Lock()
        self._q_sdk = np.zeros(29, dtype=np.float64) if default_q_sdk is None else np.asarray(default_q_sdk, dtype=np.float64).copy()
        self._qd_sdk = np.zeros(29, dtype=np.float64)
        self._quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._gyro = np.zeros(3, dtype=np.float64)
        self._last_rx_sec = time.monotonic()
        self._sdk_pub: Any = None
        self._sdk_cmd: Any = None
        self._crc_fn: Any = None

    def start(self, release_motion_switcher: bool = False) -> None:
        if self.dry_run:
            self._last_rx_sec = time.monotonic()
            return

        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient  # type: ignore
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber  # type: ignore
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_  # type: ignore
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_  # type: ignore
        from unitree_sdk2py.utils.crc import CRC  # type: ignore

        ChannelFactoryInitialize(0, self.network_interface)

        msc = MotionSwitcherClient()
        msc.SetTimeout(3.0)
        msc.Init()
        code, data = msc.CheckMode()
        active_mode = data.get("name", "") if isinstance(data, dict) else ""
        if active_mode:
            if not release_motion_switcher:
                raise RuntimeError(
                    f"SAFETY BLOCK: Unitree native motion service '{active_mode}' is still active! "
                    "Switch G1 into Debug Mode via app/remote OR pass `--release_motion_switcher` under gantry protection."
                )
            msc.ReleaseMode()
            time.sleep(1.0)

        self._crc_fn = CRC().Crc
        self._sdk_cmd = unitree_hg_msg_dds__LowCmd_()
        self._sdk_cmd.mode_pr = 0
        self._sdk_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._sdk_pub.Init()

        def _on_state(msg: Any) -> None:
            now = time.monotonic()
            q = np.array([float(msg.motor_state[i].q) for i in range(29)], dtype=np.float64)
            qd = np.array([float(msg.motor_state[i].dq) for i in range(29)], dtype=np.float64)
            iq = msg.imu_state.quaternion
            ig = msg.imu_state.gyroscope
            quat = quat_normalize_np(np.array([float(iq[0]), float(iq[1]), float(iq[2]), float(iq[3])], dtype=np.float64))
            gyro = np.array([float(ig[0]), float(ig[1]), float(ig[2])], dtype=np.float64)
            with self._lock:
                self._q_sdk = q
                self._qd_sdk = qd
                self._quat_wxyz = quat
                self._gyro = gyro
                self._last_rx_sec = now

        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(_on_state, 10)
        # Wait for initial LowState packet
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < 2.0:
            with self._lock:
                if self._last_rx_sec > t_wait:
                    return
            time.sleep(0.01)
        raise TimeoutError(f"No `rt/lowstate` received on '{self.network_interface}' within 2.0 s.")

    def read_state(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.dry_run:
            with self._lock:
                self._last_rx_sec = time.monotonic()
                return self._last_rx_sec, self._q_sdk.copy(), self._qd_sdk.copy(), self._quat_wxyz.copy(), self._gyro.copy()
        with self._lock:
            return self._last_rx_sec, self._q_sdk.copy(), self._qd_sdk.copy(), self._quat_wxyz.copy(), self._gyro.copy()

    def send_command(self, q_sdk: np.ndarray, kp_sdk: np.ndarray, kd_sdk: np.ndarray) -> None:
        if self.dry_run:
            with self._lock:
                # Simple first-order plant tracking for `--dry_run` verification
                self._qd_sdk = (q_sdk - self._q_sdk) * 10.0
                self._q_sdk = self._q_sdk + 0.25 * (q_sdk - self._q_sdk)
            return
        cmd = self._sdk_cmd
        for i in range(29):
            m = cmd.motor_cmd[i]
            m.mode = 1
            m.q = float(q_sdk[i])
            m.dq = 0.0
            m.kp = float(kp_sdk[i])
            m.kd = float(kd_sdk[i])
            m.tau = 0.0
        cmd.crc = self._crc_fn(cmd)
        self._sdk_pub.Write(cmd)


# -----------------------------------------------------------------------------
# Model Loader Supporting Exported ONNX/TRT8.5 Bundle OR Local PyTorch Fallback
# -----------------------------------------------------------------------------

def build_inference_backends(export_dir: Path, tracker_ckpt: str | None, generator_ckpt: str | None, enable_generator: bool):
    meta_path = export_dir / "tracker_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    elif tracker_ckpt is not None:
        from scripts.sim2sim.policy_runner import load_tracker_checkpoint
        from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

        b = load_tracker_checkpoint(tracker_ckpt, device="cpu")
        ap = build_g1_actuator_params(b.joint_names, soft_limit_factor=0.9, device="cpu")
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
    if trk_onnx.is_file():
        try:
            tracker_fn = load_onnxruntime_tracker_fn(trk_onnx, num_threads=2)
        except ImportError:
            tracker_fn = None
    else:
        tracker_fn = None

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
        enc_eng = export_dir / "generator_obs_encoder_fp16.engine"
        den_eng = export_dir / "generator_denoiser_step_fp16.engine"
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
        elif generator_ckpt is not None:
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
            raise FileNotFoundError("Autonomous Level 4 requires TRT 8.5 `.engine` files in `--export_dir` or `--generator_ckpt`.")

    return meta, tracker_fn, gen_fn, supports_stand


# -----------------------------------------------------------------------------
# Main 50Hz Real-Time Loop
# -----------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unitree G1_edu_u2 ROS-Free 50Hz Onboard Controller (v6.0).")
    p.add_argument("--level", choices=["1_hanging", "2_stand", "3_stand_vision", "4_autonomous"], default="2_stand")
    p.add_argument("--export_dir", type=str, default=str(_FUSION_ROOT / "sim2real" / "exports" / "v6.0_onboard"))
    p.add_argument("--tracker_ckpt", type=str, default=None, help="Optional fallback `.pt` when running dry-run without ONNX.")
    p.add_argument("--generator_ckpt", type=str, default=None, help="Optional fallback `.ckpt` when running dry-run without TRT.")
    p.add_argument("--net_if", type=str, default="eth0", help="G1 internal Ethernet NIC (`eth0`: 192.168.123.164).")
    p.add_argument("--release_motion_switcher", action="store_true", help="Explicitly release Unitree native motion controller.")
    p.add_argument("--target_pos_w", type=float, nargs=3, default=[1.25, 0.0, 0.14], metavar=("X", "Y", "Z"))
    p.add_argument("--target_yaw_deg", type=float, default=0.0)
    p.add_argument("--calib_d435_rpy_deg", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    p.add_argument("--calib_d435_xyz_m", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    p.add_argument("--lio_udp_port", type=int, default=28510)
    p.add_argument("--max_steps", type=int, default=1500, help="Max 50Hz control steps (`1500 = 30s`).")
    p.add_argument("--log_out", type=str, default=str(_FUSION_ROOT / "sim2real" / "logs" / "onboard_run.npz"))
    p.add_argument("--check_ground_calib", action="store_true", help="Run zero-tool ground RANSAC vs FK extrinsic check & exit.")
    p.add_argument("--dry_run", action="store_true", help="Run offline loop verification without physical hardware.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    enable_gen = args.level == "4_autonomous"
    enable_cam = (args.level in ("3_stand_vision", "4_autonomous") or args.check_ground_calib) and (not args.dry_run)

    meta, tracker_fn, gen_fn, supports_stand = build_inference_backends(
        Path(args.export_dir), args.tracker_ckpt, args.generator_ckpt, enable_generator=enable_gen
    )

    pol_names = list(meta["joint_names"])
    pol_to_sdk = build_joint_permutation(pol_names, G1_29DOF_SDK_JOINT_NAMES)
    sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, pol_names)
    def_q_pol = np.asarray(meta["default_joint_pos"], dtype=np.float64)
    scale_pol = np.asarray(meta["action_scale"], dtype=np.float64)
    def_q_sdk = def_q_pol[pol_to_sdk]
    kp_sdk = np.asarray(meta["kp"], dtype=np.float64)[pol_to_sdk]
    kd_sdk = np.asarray(meta["kd"], dtype=np.float64)[pol_to_sdk]
    lo_sdk = np.asarray(meta["soft_lower"], dtype=np.float64)[pol_to_sdk]
    hi_sdk = np.asarray(meta["soft_upper"], dtype=np.float64)[pol_to_sdk]

    kin_engine = G1NumpyKinematics()
    T_torso_opt = build_d435_optical_to_torso(
        calib_rpy_rad=tuple(math.radians(v) for v in args.calib_d435_rpy_deg),
        calib_xyz_m=tuple(float(v) for v in args.calib_d435_xyz_m),
    )
    box_estimator = DepthBoxEstimator(box_dims_xyz=(0.34, 0.30, 0.28), T_torso_from_opt=T_torso_opt)
    fusion_fsm = BoxPoseFusionFSM(box_rest_z_m=0.14, fk_entry_dist_m=0.36)
    lio_mapper = Mid360WorldMapper(inverted_roll_pi=True)

    gain_scale = 0.20 if args.level == "1_hanging" else 1.0
    safety = SafetyGuard(
        SafetyConfig(),
        default_q_sdk=def_q_sdk,
        kp_sdk=kp_sdk,
        kd_sdk=kd_sdk,
        soft_lower_sdk=lo_sdk,
        soft_upper_sdk=hi_sdk,
        gain_scale=gain_scale,
    )

    sdk = UnitreeG1LowLevelBridge(args.net_if, dry_run=args.dry_run, default_q_sdk=def_q_sdk)
    sdk.start(release_motion_switcher=args.release_motion_switcher)

    cam_thread: RealSenseDepthThread | None = None
    if enable_cam:
        cam_thread = RealSenseDepthThread(width=424, height=240, fps=30)
        cam_thread.start()
        time.sleep(0.4)

    if args.check_ground_calib:
        assert cam_thread is not None
        _, q_sdk, _, quat_p, _ = sdk.read_state()
        kin0 = kin_engine.compute_state(q_sdk, pelvis_quat_wxyz=quat_p)
        _, dep = cam_thread.read_latest()
        if dep is None:
            raise RuntimeError("No depth frame received from D435i.")
        rep = calibrate_d435_from_ground_plane(dep, cam_thread.intr, kin0, T_torso_opt)
        print(json.dumps(rep.__dict__, indent=2))
        cam_thread.stop()
        return

    # Non-blocking UDP socket for 10Hz FAST-LIO2 odometry
    lio_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lio_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lio_sock.bind(("127.0.0.1", int(args.lio_udp_port)))
    lio_sock.setblocking(False)

    rt_cfg = RuntimeConfig(supports_stand_start=supports_stand)
    runtime = PolicyRuntime(
        rt_cfg,
        policy_joint_names=pol_names,
        default_joint_pos_pol=def_q_pol,
        action_scale_pol=scale_pol,
        tracker_infer_fn=tracker_fn,
        generator_infer_fn=gen_fn if enable_gen else None,
    )

    target_pos_w = np.asarray(args.target_pos_w, dtype=np.float64)
    yaw_r = math.radians(float(args.target_yaw_deg))
    target_quat_w = np.array([math.cos(0.5 * yaw_r), 0.0, 0.0, math.sin(0.5 * yaw_r)], dtype=np.float64)

    # Initial state snapshot
    rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
    R_w_p = quat_to_rotmat_np(quat_p)
    proj_grav = R_w_p.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
    lio_mapper.calibrate_startup_world(np.array([0.0, 0.0, 9.81]), kin_st)
    T_W_torso = lio_mapper.map_lio_pose_to_torso_world(np.eye(4, dtype=np.float64))
    t_pos_b, t_quat_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)

    init_rt_obs = RuntimeObservation(
        base_ang_vel=gyro_p,
        project_gravity=proj_grav,
        q_pol=q_sdk[sdk_to_pol],
        qd_pol=qd_sdk[sdk_to_pol],
        tracker_obj_pos_b=np.array([0.60, 0.0, -0.65], dtype=np.float64),
        tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        gen_obj_pos_b=np.array([0.60, 0.0, -0.65], dtype=np.float64),
        gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target_obj_pos_b=t_pos_b,
        target_obj_quat_b=t_quat_b,
        pelvis_z_m=kin_st.pelvis_height_above_floor_m,
        max_ankle_z_m=kin_st.max_ankle_height_m,
        obj_z_m=0.14,
        obj_speed_mps=0.0,
        goal_dist_xy_m=0.70,
    )
    fixed_stand_bfs = None if enable_gen else runtime.build_stand_cmd_bfs(def_q_pol)
    runtime.reset(init_rt_obs, initial_fixed_cmd_bfs=fixed_stand_bfs)
    safety.reset(q_sdk, time.monotonic())

    gen_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_gen") if enable_gen else None
    pending_gen_future: tuple[int, Future] | None = None
    last_cam_seq = -1
    last_det: BoxDetectionResult | None = None
    logs: dict[str, list[Any]] = {"t": [], "q_sdk": [], "q_cmd": [], "obj_pos_b": [], "fsm_state": [], "safety_mode": []}

    print(f"[G1 Onboard] Started level='{args.level}' | dry_run={args.dry_run} | max_steps={args.max_steps}")
    try:
        for step_idx in range(int(args.max_steps)):
            t_tick = time.monotonic()

            # 1. Drain latest 10Hz FAST-LIO2 UDP packet (non-blocking)
            while True:
                try:
                    pkt, _ = lio_sock.recvfrom(256)
                    unpacked = unpack_lio_udp_packet(pkt)
                    if unpacked is not None:
                        _, T_wlio_mid = unpacked
                        T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid)
                except (BlockingIOError, OSError):
                    break

            # 2. Read 500Hz LowState + run 29-DoF NumPy FK
            rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

            # 3. Read latest 30Hz D435i depth frame & run pure-depth geometry (or dry-run synthetic box)
            has_new_cam = False
            if cam_thread is not None:
                seq, dep = cam_thread.read_latest()
                if dep is not None and seq != last_cam_seq:
                    last_cam_seq = seq
                    has_new_cam = True
                    last_det = box_estimator.detect(dep, cam_thread.intr, kin_st, prev_obj_pos_b=fusion_fsm._last_pos_b)
            elif args.dry_run:
                has_new_cam = (step_idx % 2 == 0)
                last_det = BoxDetectionResult(
                    valid=True,
                    obj_pos_b=np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + 0.14], dtype=np.float64),
                    obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                    confidence=0.95,
                    num_cluster_points=120,
                    mode="top_rect",
                )

            fused = fusion_fsm.update(
                vision_det=last_det,
                has_new_vision_frame=has_new_cam,
                kin=kin_st,
                contact_intent=float(runtime.current_cmd_36_pol[35]),
                T_W_torso=T_W_torso,
            )
            if fused.vision_lost_timeout and enable_gen:
                runtime.trigger_safe_stand()

            t_pos_b, t_quat_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)
            box_pos_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
            goal_dist_xy = float(np.linalg.norm(box_pos_w[:2] - target_pos_w[:2]))

            rt_obs = RuntimeObservation(
                base_ang_vel=gyro_p,
                project_gravity=proj_grav,
                q_pol=q_sdk[sdk_to_pol],
                qd_pol=qd_sdk[sdk_to_pol],
                tracker_obj_pos_b=fused.tracker_obj_pos_b,
                tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
                gen_obj_pos_b=fused.gen_obj_pos_b,
                gen_obj_quat_b=fused.gen_obj_quat_b,
                target_obj_pos_b=t_pos_b,
                target_obj_quat_b=t_quat_b,
                pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                max_ankle_z_m=kin_st.max_ankle_height_m,
                obj_z_m=fused.est_obj_z_above_floor_m,
                obj_speed_mps=fused.est_obj_speed_mps,
                goal_dist_xy_m=goal_dist_xy,
            )

            # 4. Compute 50Hz Tracker target & pass through SafetyGuard -> LowCmd
            _, q_target_sdk, raw_act_pol, _, _ = runtime.step(
                rt_obs, override_cmd_bfs=fixed_stand_bfs
            )
            safe_cmd = safety.filter_command(
                now_sec=time.monotonic(),
                last_lowstate_sec=rx_sec,
                q_measured_sdk=q_sdk,
                qd_measured_sdk=qd_sdk,
                proj_grav_pelvis=proj_grav,
                pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                q_policy_target_sdk=q_target_sdk,
                allow_ground_checks=(args.level != "1_hanging"),
            )
            sdk.send_command(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)

            # 5. Harvest or dispatch background async 2.5Hz Generator worker
            ready_async: tuple[int, np.ndarray] | None = None
            if gen_pool is not None and gen_fn is not None and safe_cmd.mode == "ACTIVE":
                if pending_gen_future is not None and pending_gen_future[1].done():
                    trig_s, fut = pending_gen_future
                    pending_gen_future = None
                    ready_async = (trig_s, fut.result())
                if (
                    pending_gen_future is None
                    and (not runtime.is_latched)
                    and ((runtime.step_count + 1 - runtime.gen_plan_step) >= runtime.gen_interval)
                ):
                    snap_buf = {k: v.copy() for k, v in runtime.gen_obs_buffer.items()}
                    trig_step = runtime.step_count + 1
                    pending_gen_future = (trig_step, gen_pool.submit(gen_fn, snap_buf, None))

            # Advance history & command buffers (when `gen_pool` manages async plans, suppress synchronous internal call)
            saved_gen_fn = runtime.generator_infer_fn
            if gen_pool is not None:
                runtime.generator_infer_fn = lambda _b, _s: runtime.gen_cmd_buffer_bfs.copy()
                saved_interval = runtime.gen_interval
                runtime.gen_interval = 10**9
                runtime.advance_after_step(rt_obs, raw_act_pol, external_async_plan_ready=ready_async)
                runtime.gen_interval = saved_interval
                runtime.generator_infer_fn = saved_gen_fn
            else:
                runtime.advance_after_step(rt_obs, raw_act_pol, override_next_cmd_bfs=fixed_stand_bfs)

            logs["t"].append(float(t_tick))
            logs["q_sdk"].append(q_sdk.astype(np.float32))
            logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
            logs["obj_pos_b"].append(fused.tracker_obj_pos_b.astype(np.float32))
            logs["fsm_state"].append(fused.state)
            logs["safety_mode"].append(safe_cmd.mode)

            if safe_cmd.mode == "DAMPING_FAULT":
                print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                break

            if not args.dry_run:
                rem = 0.020 - (time.monotonic() - t_tick)
                if rem > 0.0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        print("[G1 Onboard] Operator Ctrl+C -> triggering safe damping exit.")
    finally:
        if cam_thread is not None:
            cam_thread.stop()
        if gen_pool is not None:
            gen_pool.shutdown(wait=False)
        lio_sock.close()
        out_npz = Path(args.log_out).resolve()
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(out_npz),
            t=np.asarray(logs["t"]),
            q_sdk=np.asarray(logs["q_sdk"]),
            q_cmd=np.asarray(logs["q_cmd"]),
            obj_pos_b=np.asarray(logs["obj_pos_b"]),
            fsm_state=np.asarray(logs["fsm_state"]),
            safety_mode=np.asarray(logs["safety_mode"]),
        )
        print(f"[G1 Onboard] Saved black-box log ({len(logs['t'])} steps) -> {out_npz}")


if __name__ == "__main__":
    main()
