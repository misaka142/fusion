"""One PC2 test per process. Without a stage only show help."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import tempfile
import time

import numpy as np

from .generator_numpy_runtime import GENERATOR_TRT_ENGINES

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "sim2real/logs/real"
EXPORT = ROOT / "sim2real/exports/v6.0_onboard"
YOLO = EXPORT.parent / "yoloe-11s-seg.onnx"
YOLO_ENGINE = EXPORT.parent / "yoloe-11s-seg_trt85_fp16.engine"
LOCAL_CALIB = ROOT / "sim2real/configs/local_calib_override.yaml"
MAX_HANDOFF_DEG = 25.0
MAX_COMPUTE_P99_MS = 5.0
MAX_SESSION_COMPUTE_P99_MS = 20.0
MAX_WORKER_MS = 120.0
MAX_PERIOD_MS = 35.0
LEVELS = {"hanging": ("1_hanging", 300), "stand": ("2_stand", 500),
          "stand-vision": ("3_stand_vision", 500), "carry": ("4_autonomous", 1500),
          "session": ("5_session", 1500)}


def resolve_yolo_model() -> Path:
    """Prefer an on-board compiled TensorRT 8.5 FP16 `.engine` (~19 ms) when present, else `.onnx`."""
    if YOLO_ENGINE.is_file() and YOLO_ENGINE.stat().st_size > 0:
        return YOLO_ENGINE
    return YOLO


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("expected finite metres")
    return number


def parse(argv):
    parser = argparse.ArgumentParser(prog="bash run_real.sh", description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="stage", required=True)
    stages = {"preflight": "read-only all-in-one code freshness, offline check, camera, remote, tracker & UDP probe",
              "camera": "read-only Gemini RGB-D probe (no DDS)", "remote": "read-only remote press and release check",
              "tracker": "read-only Tracker inference FPS and output check (no LowCmd / no PD)",
              "check": "offline Orin checks", "dry-hanging": "offline hanging check",
              "ground": "read-only ground check", "vision": "read-only YOLOE check",
              "localization": "start Livox, FAST-LIO and UDP", "udp": "check 100 packets",
              "report": "summarize an NPZ log"}
    stages.update({key: "MOTION: " + val[0] for key, val in LEVELS.items()})
    for name, text in stages.items():
        p = sub.add_parser(name, help=text, allow_abbrev=False)
        if name in LEVELS or name in ("preflight", "ground", "vision", "remote", "tracker"):
            p.add_argument("--net_if", default=os.getenv("G1_IFACE"))
        if name in ("tracker", "preflight"):
            p.add_argument("--steps", type=int, default=250, help="Number of 50Hz read-only inference steps (default 250 = 5s)")
        if name == "preflight":
            p.add_argument("--skip_remote", action="store_true", help="Skip interactive remote button press check")
            p.add_argument("--skip_udp", action="store_true", help="Skip FAST-LIO2 UDP 10Hz packet check")
            p.add_argument("--force_check", action="store_true", help="Re-run full offline Orin check even if fingerprint matches")
        if name == "ground":
            p.add_argument("--write_local_calib", action="store_true",
                           help="Write recommended RPY to the selected camera calibration file")
        if name in ("vision", "stand-vision", "carry", "session"):
            p.add_argument("--pickup_xy", nargs=2, type=finite, metavar=("X", "Y"))
        if name in LEVELS:
            p.add_argument("--release_motion_switcher", action="store_true",
                           help="Explicitly request release of the native controller")
            if name != "hanging":
                p.add_argument("--no_wait_ground", action="store_true",
                               help="Skip suspended pre-ground hold & Enter confirmation (only when already grounded)")
        if name == "carry":
            p.add_argument("target", nargs=3, type=finite, metavar="METRES", help="world X Y Z of box centre")
        if name == "session":
            p.add_argument("--move_xy", nargs=2, type=finite, metavar=("DX", "DY"),
                           help="Relative world XY displacement from detected box center (default 0.90 0.0)")
            p.add_argument("--target_pos_w", nargs=3, type=finite, metavar=("X", "Y", "Z"),
                           help="Fixed world target X Y Z of box center (mutually exclusive with --move_xy)")
            p.add_argument("--target_yaw_deg", type=finite, default=0.0, help="Target box yaw in degrees")
            p.add_argument("--box_settle_sec", type=finite, default=1.5,
                           help="Stationary seconds required before auto-starting carry (default 1.5s)")
        if name == "localization":
            p.add_argument("--odom_frame", choices=["imu", "lidar"], default=os.getenv("ODOM_FRAME"))
        if name == "report":
            p.add_argument("path", type=Path)
    args = parser.parse_args(argv or ["--help"])
    if args.stage == "session" and args.move_xy is not None and args.target_pos_w is not None:
        parser.error("Specify either --move_xy or --target_pos_w, not both")
    if args.stage == "localization" and args.odom_frame not in ("imu", "lidar"):
        parser.error("Set ODOM_FRAME or --odom_frame to the verified upstream origin (imu/lidar)")
    if hasattr(args, "net_if") and not args.net_if:
        parser.error("Set G1_IFACE or --net_if to the verified robot interface")
    return args


def controller(args, log):
    stage = args.stage
    if stage == "dry-hanging":
        return ["--dry_run", "--level", "1_hanging", "--max_steps", "200", "--log_out", str(log)]
    cmd = ["--net_if", args.net_if]
    if stage in ("vision", "stand-vision", "carry", "session"):
        cmd += ["--yoloe", str(resolve_yolo_model())]
        if args.pickup_xy is not None:
            cmd += ["--pickup_xy", *map(str, args.pickup_xy)]
    if stage in ("ground", "vision"):
        extra = ["--check_box"] if stage == "vision" else ["--check_ground_calib"]
        if stage == "ground" and getattr(args, "write_local_calib", False):
            extra.append("--write_local_calib")
        return cmd + extra
    level, steps = LEVELS[stage]
    cmd += ["--level", level, "--max_steps", str(steps), "--log_out", str(log), "--no_auto_damping"]
    if stage == "carry":
        cmd += ["--target_pos_w", *map(str, args.target)]
    if stage == "session":
        if args.target_pos_w is not None:
            cmd += ["--target_pos_w", *map(str, args.target_pos_w)]
        else:
            dx, dy = (0.90, 0.0) if args.move_xy is None else args.move_xy
            cmd += ["--move_xy", str(dx), str(dy)]
        cmd += ["--target_yaw_deg", str(args.target_yaw_deg), "--box_settle_sec", str(args.box_settle_sec)]
    if args.release_motion_switcher:
        cmd.append("--release_motion_switcher")
    if getattr(args, "no_wait_ground", False):
        cmd.append("--no_wait_ground")
    return cmd


def confirm(args):
    if not sys.stdin.isatty():
        raise SystemExit("STOP: motion needs an interactive operator terminal")
    phrase = ("RELEASE " if args.release_motion_switcher else "START ") + args.stage
    print("实机 LowCmd。确认已换装原厂橡胶手、独立防护、遥控器在线、龙门防坠、监护、净空和退出支撑，上一阶段已验收。")
    print("所有实机模式均取消定时自动阻尼：仅按遥控器 L2+B 或终端 [o] 键（或硬件安全故障）才切纯阻尼，且不自动恢复原厂控制。")
    if args.stage == "session":
        print("连续闭环会话流程：悬空拉姿验收 -> 双脚触地按 [Enter] -> 在线验地面外参+雷达 -> 原地稳站等箱(此时一次性放足 40~45 cm 弯腰吊绳余量) -> 放箱静止 1.5s 免按键自动搬运。")
        print("全程控制键：[p]/[Space] 随时暂停(空手或抱箱双脚稳站)与恢复 | [o] 或 L2+B 全局纯阻尼退场。")
    elif args.stage != "hanging" and not getattr(args, "no_wait_ground", False):
        print("安全交接流程：先在龙门架悬挂调试态(owner='')插值拉至默认站姿，下放吊绳双脚触地后按 [Enter] 无缝切入闭环。")
    if args.stage in ("stand", "stand-vision"):
        print("500 周期后继续保持闭环稳站（绝不自动切阻尼）。确认吊架可靠承重后按 [o] 或 L2+B 切阻尼退场。")
    if args.release_motion_switcher:
        print("此操作会请求释放原厂运动控制权（请仅在悬挂阻尼/零力矩态下使用）。")
    if input(f"输入 {phrase} 才执行，其他输入取消 > ") != phrase:
        raise SystemExit("Cancelled before LowCmd")


def summary(path, stage):
    with np.load(path, allow_pickle=False) as z:
        if "level" in z:
            stages = {level: name for name, (level, _) in LEVELS.items()}
            stage = stages[str(z["level"])]
            if bool(z["dry_run"]):
                stage = "dry-" + stage
        elif stage == "check":
            stage = "dry-hanging"
        if stage not in LEVELS and stage not in ("dry-" + s for s in LEVELS):
            raise ValueError("Cannot identify the test stage from this log")
        active = np.flatnonzero(z["safety_mode"] == "ACTIVE")
        i = int(active[0]) if active.size else 0
        jump = np.degrees(abs(z["q_cmd"][i] - z["q_cmd"][i - 1])) if i else None
        fault = str(z["fault_reason"])
        latched = bool(z["task_latched"])
        ticks = len(z["t"])
        handoff_deg = float(jump.max()) if i else None
        worst_period = float(1000 * np.max(np.diff(z["t"]))) if ticks > 1 else None
        compute_p99 = float(np.percentile(z["loop_dt_ms"], 99)) if len(z["loop_dt_ms"]) else math.inf
        max_worker = float(max(z["planner_worker_ms"], default=0.0))
        expected_ticks_ok = True
        if "expected_steps" in z and stage not in ("carry", "dry-carry", "session", "dry-session"):
            expected_ticks_ok = ticks >= int(z["expected_steps"])
        max_comp_ms = MAX_SESSION_COMPUTE_P99_MS if stage in ("session", "dry-session") else MAX_COMPUTE_P99_MS
        timing_ok = (
            compute_p99 < max_comp_ms
            and max_worker < MAX_WORKER_MS
            and (worst_period is None or (0.0 < worst_period < MAX_PERIOD_MS))
        )
        handoff_ok = handoff_deg is not None and handoff_deg <= MAX_HANDOFF_DEG
        confirmed = bool(z["support_confirmed"]) if "support_confirmed" in z else False
        wait_ticks = int(z["support_wait_ticks"]) if "support_wait_ticks" in z else 0
        support_ok = stage not in ("stand", "stand-vision") or (confirmed and wait_ticks > 0)
        ground_ok = bool(z["ground_verified"]) if "ground_verified" in z else True
        exit_reason = str(z["exit_reason"]) if "exit_reason" in z else fault
        if stage in ("session", "dry-session"):
            ok = (ground_ok and i > 0 and not fault and not int(z["write_failures"]) and int(z["damping_writes"]) > 0
                  and np.isfinite(z["q_cmd"]).all() and timing_ok and handoff_ok)
        else:
            ok = (support_ok and i > 0 and not fault and not int(z["write_failures"]) and int(z["damping_writes"]) > 0
                  and np.isfinite(z["q_cmd"]).all() and (stage != "carry" or latched)
                  and expected_ticks_ok and timing_ok and handoff_ok)
        if stage in ("hanging", "dry-hanging"):
            ok = (ok and np.all(z["fsm_state"][active] == "HANGING_HOLD")
                  and np.allclose(z["q_cmd"][active], z["q_cmd"][i], atol=1e-6))
        rep = dict(stage=stage, passed=bool(ok), ticks=ticks, fault_reason=fault, task_latched=latched,
                   write_failures=int(z["write_failures"]), damping_writes=int(z["damping_writes"]),
                   support_confirmed=confirmed, support_wait_ticks=wait_ticks,
                   handoff_max_deg=handoff_deg,
                   handoff_joint_sdk=int(jump.argmax()) if i else None,
                   worst_period_ms=worst_period,
                   compute_p99_ms=compute_p99,
                   max_worker_ms=max_worker)
        if stage in ("session", "dry-session"):
            rep.update(
                exit_reason=exit_reason,
                ground_verified=ground_ok,
                pause_events=int(z["pause_events"]) if "pause_events" in z else 0,
                reacquire_events=int(z["reacquire_events"]) if "reacquire_events" in z else 0,
                completed_cycles=int(z["completed_cycles"]) if "completed_cycles" in z else 0,
            )
        return rep


def write_report(directory, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    (directory / "summary.json").write_text(text, encoding="utf-8")
    print(text)


def fingerprint():
    """Tie an offline pass to the board, source, config, optional local calibration and inference files."""
    h = hashlib.sha256()
    files = [Path("/etc/machine-id"), ROOT / "run_real.sh", ROOT / "sim2real/configs/g1edu_u2_v6_onboard.yaml", YOLO,
             *sorted(Path(__file__).resolve().parent.glob("*.py")), EXPORT / "tracker_510d.onnx",
             EXPORT / "generator_obs_encoder.onnx", EXPORT / "generator_denoiser_step.onnx",
             EXPORT / "tracker_meta.json", EXPORT / "generator_norm_cfg.npz",
             *(EXPORT / name for name in GENERATOR_TRT_ENGINES)]
    if YOLO_ENGINE.is_file():
        files.append(YOLO_ENGINE)
    from . import depth_native
    files.append(depth_native.SOURCE)
    if depth_native.LIB.is_file():
        files.append(depth_native.LIB)
    for calib in (LOCAL_CALIB, LOCAL_CALIB.with_name("gemini335_calib.yaml")):
        if calib.is_file():
            files.append(calib)
    for path in files:
        h.update(path.name.encode())
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def gemini_selected():
    from . import deploy_g1_onboard as app
    return app.load_onboard_yaml_config(app.DEFAULT_CONFIG_YAML)["sensors"].get("camera") == "gemini335"


def vision_config_id():
    from .gemini335 import transport
    from . import deploy_g1_onboard as app
    h = hashlib.sha256(app.DEFAULT_CONFIG_YAML.read_bytes())
    from . import depth_native
    h.update(transport().encode())
    h.update(depth_native.SOURCE.read_bytes())
    if depth_native.LIB.is_file():
        h.update(depth_native.LIB.read_bytes())
    calib = LOCAL_CALIB.with_name("gemini335_calib.yaml")
    if calib.is_file():
        h.update(calib.read_bytes())
    for source in sorted(Path(__file__).parent.glob("*.py")):
        h.update(source.read_bytes())
    h.update(resolve_yolo_model().read_bytes())
    h.update(Path("/etc/machine-id").read_bytes())
    return h.hexdigest()


def verify_vision_pass(path, pickup_xy):
    if not path.exists() or json.loads(path.read_text()) != dict(config=vision_config_id(), pickup_xy=pickup_xy):
        raise SystemExit("STOP: repeat Gemini vision with the same pickup coordinates on this board")


def run_controller(args, output):
    from . import deploy_g1_onboard as app
    from . import ground_gate
    stage = args.stage
    live_stamp = LOGS / ground_gate.VISION
    if stage == "ground":
        ground_gate.invalidate(LOGS)
    elif stage == "vision":
        live_stamp.unlink(missing_ok=True)
    log = output / "run.npz"
    cmd = controller(args, log)
    if stage != "dry-hanging":
        if os.environ.get("ROS_DOMAIN_ID", "0") != "0" or any(
            os.environ.get(k) for k in ("ROS_DISTRO", "AMENT_PREFIX_PATH", "ROS_PACKAGE_PATH")
        ):
            raise SystemExit("ROS environment detected; launch via `bash run_real.sh` or use a clean non-ROS terminal")
        socket.if_nametoindex(args.net_if)
        if "--yoloe" in cmd and not resolve_yolo_model().is_file():
            raise SystemExit(f"Missing {YOLO}")
    print("Stage:", stage, "Arguments:", cmd)
    calib = LOCAL_CALIB.with_name("gemini335_calib.yaml")
    if stage in ("vision", "stand-vision", "carry") and gemini_selected():
        ground_gate.require(LOGS, app.DEFAULT_CONFIG_YAML, calib, args.net_if)
    checking_ground = stage == "ground" and not args.write_local_calib and gemini_selected()
    if checking_ground:
        initial_id = ground_gate.config_id(app.DEFAULT_CONFIG_YAML, calib, args.net_if)
    if stage in LEVELS:
        stamp = LOGS / "orin_pass.json"
        if not stamp.exists() or json.loads(stamp.read_text())["fingerprint"] != fingerprint():
            raise SystemExit("STOP: run bash run_real.sh check (or preflight) on this board and build first")
        if stage in ("stand-vision", "carry") and gemini_selected():
            verify_vision_pass(live_stamp, args.pickup_xy)
        if stage in ("carry", "session"):
            from .real_localization import check_udp
            print(check_udp())
        confirm(args)
    # Keep SIGINT and the entire damping cleanup in the foreground controller.
    info = None
    try:
        result = app.main(cmd)
        if stage in ("ground", "vision"):
            if checking_ground:
                if initial_id != ground_gate.config_id(app.DEFAULT_CONFIG_YAML, calib, args.net_if):
                    raise SystemExit("STOP: Gemini configuration changed during ground check")
                write_report(output, result)
                ground_gate.record(LOGS, initial_id, result, output.name)
                print("Gemini ground passed:", LOGS / ground_gate.STAMP)
            elif stage == "vision" and result.get("camera") == "gemini335":
                result["passed"] = result["tracking_p99_ms"] < 12 and result["tracking_fps"] >= 15
                write_report(output, result)
                if not result["passed"]:
                    raise SystemExit("STOP: Gemini tracking outside timing limits")
                ground_gate.require(LOGS, app.DEFAULT_CONFIG_YAML, calib, args.net_if)
                ground_gate.atomic_write(live_stamp, json.dumps(dict(config=vision_config_id(), pickup_xy=args.pickup_xy)))
            else:
                write_report(output, result)
    finally:
        if log.is_file():
            info = summary(log, stage)
            write_report(output, info)
    if stage in LEVELS or stage == "dry-hanging":
        if not info or not info["passed"]:
            raise SystemExit("STOP: missing log or failed run. Inspect the run directory.")


def main():
    args = parse(sys.argv[1:])
    if sys.platform == "linux" and (args.stage in LEVELS or args.stage in ("preflight", "check", "dry-hanging")):
        # Linux abstract addresses are host-local, shared by separate bundle copies,
        # and disappear even on an unclean exit. Keep the lock through damping.
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as lock:
            try:
                lock.bind(b"\0fusion.g1.real_test")
            except OSError as exc:
                raise SystemExit(f"STOP: cannot get exclusive G1 test access ({exc})")
            return execute(args)
    return execute(args)


def check_remote(interface):
    """Passive LowState observation only. Never create a publisher or change modes."""
    from .deploy_g1_onboard import UnitreeG1LowLevelBridge
    socket.if_nametoindex(interface)
    bridge = UnitreeG1LowLevelBridge(interface)
    try:
        bridge.connect_lowstate()
        bridge.check_input()
        print("只读检查。仅在吊架可靠承重、已核实安全按键时，按下再松开该键。禁止触发模式切换。")
        deadline = time.monotonic() + 15.0
        pressed = 0
        while time.monotonic() < deadline:
            keys = bridge.check_input(idle=False)
            if keys and keys != pressed:
                pressed = keys
                print(f"remote_keys=0x{keys:04x}")
            elif pressed and not keys:
                return dict(passed=True, observed_mask=pressed, released=True)
            time.sleep(0.01)
        raise RuntimeError("No verified remote press/release within 15 seconds")
    finally:
        bridge.stop()


def check_tracker_readonly(interface, steps=250, out=None):
    """Read-only 50Hz Tracker FPS and model output check using live LowState. Never sends LowCmd or PD commands."""
    from . import deploy_g1_onboard as app
    from .kinematics_np import (
        G1_29DOF_SDK_JOINT_NAMES,
        G1NumpyKinematics,
        build_joint_permutation,
        quat_to_rotmat_np,
    )
    from .policy_runtime import PolicyRuntime, RuntimeConfig, RuntimeObservation

    steps = max(10, int(steps))
    socket.if_nametoindex(interface)
    cfg = app.load_onboard_yaml_config(app.DEFAULT_CONFIG_YAML)
    rt_yaml = cfg["runtime"]
    box_rest_z = float(cfg["box_spec"].get("rest_center_z_m", 0.14))
    control_dt = 1.0 / float(rt_yaml.get("tracker_hz", 50))
    meta, tracker_fn, _, _ = app.build_inference_backends(EXPORT, None, None, False)
    pol_names = list(meta["joint_names"])
    sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, pol_names)
    def_q_pol = np.asarray(meta["default_joint_pos"], dtype=np.float64)
    scale_pol = np.asarray(meta["action_scale"], dtype=np.float64)
    rt_cfg = RuntimeConfig(
        control_dt=control_dt,
        generator_call_interval=int(rt_yaml.get("generator_interval_steps", 20)),
        supports_stand_start=bool(meta.get("supports_stand_start", False)),
        cmd_lag_steps=int(rt_yaml.get("cmd_lag_steps", 5)),
        init_cmd_mode=str(rt_yaml.get("init_cmd_mode", "auto")),
        start_blend_steps=int(rt_yaml.get("start_blend_steps", 10)),
        crossfade_steps=int(rt_yaml.get("crossfade_steps", 4)),
        rest_obj_z=box_rest_z,
    )
    runtime = PolicyRuntime(
        rt_cfg,
        policy_joint_names=pol_names,
        default_joint_pos_pol=def_q_pol,
        action_scale_pol=scale_pol,
        tracker_infer_fn=tracker_fn,
        generator_infer_fn=None,
    )
    kin = G1NumpyKinematics()
    bridge = app.UnitreeG1LowLevelBridge(interface, dry_run=False)
    try:
        bridge.connect_lowstate()
        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = bridge.read_state()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = kin.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        stand_box_b = np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
        stand_ori_6d = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)

        def make_obs(q_s, qd_s, g_p, pg, ks):
            box_b = np.array([0.60, 0.0, ks.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
            return RuntimeObservation(
                base_ang_vel=g_p, project_gravity=pg, q_pol=q_s[sdk_to_pol], qd_pol=qd_s[sdk_to_pol],
                tracker_obj_pos_b=box_b, tracker_obj_ori_6d=stand_ori_6d, gen_obj_pos_b=box_b,
                gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                target_obj_pos_b=box_b, target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                pelvis_z_m=ks.pelvis_height_above_floor_m, max_ankle_z_m=ks.max_ankle_height_m,
                obj_z_m=box_rest_z, obj_speed_mps=0.0, goal_dist_xy_m=0.0,
            )

        runtime.reset(make_obs(q_sdk, qd_sdk, gyro_p, proj_grav, kin_st), initial_fixed_cmd_bfs=stand_bfs)
        print(f"只读 Tracker 模型输出与帧率测试（{steps} 步 @ 50Hz，不接 PD 控制器、不发送 LowCmd）...")
        prev_action = None
        t_stamps, read_ms, fk_ms, infer_ms, loop_ms = [], [], [], [], []
        q_meas_list, q_out_list = [], []
        for _ in range(steps):
            t_tick = time.monotonic()
            t0 = time.perf_counter()
            _, q_sdk, qd_sdk, quat_p, gyro_p = bridge.read_state()
            t1 = time.perf_counter()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_st = kin.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
            obs = make_obs(q_sdk, qd_sdk, gyro_p, proj_grav, kin_st)
            t2 = time.perf_counter()
            if prev_action is not None:
                runtime.advance_after_step(obs, prev_action, override_next_cmd_bfs=stand_bfs)
            _, q_target_sdk, prev_action, _, _ = runtime.step(obs, override_cmd_bfs=stand_bfs)
            t3 = time.perf_counter()
            t_stamps.append(t_tick)
            read_ms.append((t1 - t0) * 1000.0)
            fk_ms.append((t2 - t1) * 1000.0)
            infer_ms.append((t3 - t2) * 1000.0)
            loop_ms.append((t3 - t0) * 1000.0)
            q_meas_list.append(q_sdk.astype(np.float32))
            q_out_list.append(np.asarray(q_target_sdk, dtype=np.float32))
            rem = control_dt - (time.monotonic() - t_tick)
            if rem > 0.0:
                time.sleep(rem)
    finally:
        bridge.stop()

    q_meas = np.asarray(q_meas_list)
    q_out = np.asarray(q_out_list)
    periods_ms = np.diff(t_stamps) * 1000.0
    mean_period_ms = float(np.mean(periods_ms)) if periods_ms.size else 0.0
    achieved_fps = float(1000.0 / mean_period_ms) if mean_period_ms > 0.0 else 0.0
    all_finite = bool(np.isfinite(q_out).all() and np.isfinite(q_meas).all())
    delta_deg = np.rad2deg(np.abs(q_out - q_meas))
    per_joint_max = np.max(delta_deg, axis=0)
    top5 = np.argsort(per_joint_max)[::-1][:5]
    step_jump_deg = np.rad2deg(np.abs(np.diff(q_out, axis=0))) if len(q_out) > 1 else np.zeros((1, 29))
    max_jump_joint = int(np.argmax(np.max(step_jump_deg, axis=0)))
    loop_p99 = float(np.percentile(loop_ms, 99))
    if out is not None:
        np.savez_compressed(
            out / "tracker_readonly.npz",
            t=np.asarray(t_stamps), read_ms=np.asarray(read_ms, dtype=np.float32),
            fk_ms=np.asarray(fk_ms, dtype=np.float32), infer_ms=np.asarray(infer_ms, dtype=np.float32),
            loop_ms=np.asarray(loop_ms, dtype=np.float32), q_sdk=q_meas, q_out=q_out,
        )
    return dict(
        passed=bool(all_finite and achieved_fps >= 45.0 and loop_p99 < 10.0),
        steps=steps,
        achieved_fps=round(achieved_fps, 2),
        period_p50_ms=round(float(np.percentile(periods_ms, 50)), 2),
        period_p99_ms=round(float(np.percentile(periods_ms, 99)), 2),
        period_max_ms=round(float(np.max(periods_ms)), 2),
        read_p50_ms=round(float(np.percentile(read_ms, 50)), 2),
        read_p99_ms=round(float(np.percentile(read_ms, 99)), 2),
        fk_obs_p50_ms=round(float(np.percentile(fk_ms, 50)), 2),
        fk_obs_p99_ms=round(float(np.percentile(fk_ms, 99)), 2),
        infer_p50_ms=round(float(np.percentile(infer_ms, 50)), 2),
        infer_p99_ms=round(float(np.percentile(infer_ms, 99)), 2),
        loop_p50_ms=round(float(np.percentile(loop_ms, 50)), 2),
        loop_p99_ms=round(loop_p99, 2),
        loop_max_ms=round(float(np.max(loop_ms)), 2),
        all_finite=all_finite,
        max_abs_delta_deg=round(float(np.max(per_joint_max)), 2),
        max_delta_joint_sdk=int(top5[0]),
        max_step_jump_deg=round(float(np.max(step_jump_deg)), 2),
        max_jump_joint_sdk=max_jump_joint,
        top5_delta_deg={f"joint_{int(j)}": round(float(per_joint_max[j]), 2) for j in top5},
    )


def verify_sha256sums(root: Path) -> dict:
    """Verify SHA256SUMS manifest in pure Python (works on both Orin Linux and Windows tests)."""
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        return dict(manifest_present=False, checked_files=0, ok=True)
    checked = 0
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"Malformed SHA256SUMS line: {line}")
        want, rel = parts[0].lower(), parts[1].lstrip("*").strip()
        target = root / rel
        if not target.is_file():
            raise RuntimeError(f"SHA256SUMS missing file: {rel}")
        h = hashlib.sha256()
        with target.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest().lower() != want:
            raise RuntimeError(f"SHA256 mismatch for {rel}")
        checked += 1
    return dict(manifest_present=True, checked_files=checked, ok=True)


def check_code_freshness(max_age_days: float = 7.0) -> dict:
    """Verify onboard bundle integrity (REVISION.txt + SHA256SUMS) and offline fingerprint freshness."""
    sha_info = verify_sha256sums(ROOT)
    rev_path = ROOT / "REVISION.txt"
    rev_text = rev_path.read_text(encoding="utf-8").strip() if rev_path.is_file() else ""
    ref_path = rev_path if rev_path.is_file() else (ROOT / "scripts/sim2real/deploy_g1_onboard.py")
    age_hours = max(0.0, (time.time() - ref_path.stat().st_mtime) / 3600.0)
    stale_warning = age_hours > float(max_age_days) * 24.0
    cur_fp = None
    offline_current = False
    try:
        cur_fp = fingerprint()
        stamp = LOGS / "orin_pass.json"
        offline_current = stamp.is_file() and json.loads(stamp.read_text(encoding="utf-8")).get("fingerprint") == cur_fp
    except Exception:
        offline_current = False
    info = dict(
        revision_present=rev_path.is_file(),
        revision=rev_text,
        bundle_age_hours=round(age_hours, 2),
        stale_warning=stale_warning,
        sha256=sha_info,
        fingerprint=cur_fp,
        offline_check_current=offline_current,
        passed=True,
    )
    print(
        f"[Preflight] Code revision={rev_text or '(dev tree)'} | age={age_hours:.1f}h | "
        f"sha256_checked={sha_info['checked_files']} | offline_fp_match={offline_current}"
    )
    if stale_warning:
        print(f"[WARN] 机载代码包已距上次更新 {age_hours/24.0:.1f} 天，请确认是否已上传最新版本！")
    return info


def run_preflight(args, out: Path) -> dict:
    """All-in-one read-only preflight: code freshness, offline check, camera, remote, tracker, UDP. Never sends LowCmd."""
    if os.environ.get("ROS_DOMAIN_ID", "0") != "0" or any(
        os.environ.get(k) for k in ("ROS_DISTRO", "AMENT_PREFIX_PATH", "ROS_PACKAGE_PATH")
    ):
        raise SystemExit("ROS environment detected; launch via `bash run_real.sh preflight`")
    socket.if_nametoindex(args.net_if)
    report: dict = {"stage": "preflight", "passed": False}
    freshness = check_code_freshness()
    report["code_freshness"] = freshness
    if args.force_check or not freshness["offline_check_current"]:
        from .orin_check import check as run_orin_check
        stamp = LOGS / "orin_pass.json"
        stamp.unlink(missing_ok=True)
        run_orin_check(out)
        run_controller(parse(["dry-hanging"]), out)
        fp = fingerprint()
        stamp.write_text(json.dumps({"fingerprint": fp, "run": out.name}), encoding="utf-8")
        freshness["fingerprint"] = fp
        freshness["offline_check_current"] = True
    from .gemini335 import probe as probe_camera
    cam_rep = probe_camera(out)
    report["camera"] = cam_rep
    if not cam_rep.get("passed"):
        write_report(out, report)
        raise SystemExit("STOP: Gemini camera probe failed (troubleshoot with: bash run_real.sh camera)")
    if not args.skip_remote:
        report["remote"] = check_remote(args.net_if)
    else:
        report["remote"] = {"skipped": True, "passed": True}
    trk_rep = check_tracker_readonly(args.net_if, steps=args.steps, out=out)
    report["tracker"] = trk_rep
    if not trk_rep.get("passed"):
        write_report(out, report)
        raise SystemExit("STOP: Read-only Tracker FPS or output failed (troubleshoot with: bash run_real.sh tracker)")
    if not args.skip_udp:
        from .real_localization import check_udp
        report["udp"] = check_udp()
    else:
        report["udp"] = {"skipped": True}
    report["passed"] = True
    write_report(out, report)
    print("PREFLIGHT PASSED (read-only, zero LowCmd). Ready for: bash run_real.sh session --move_xy 0.90 0")
    return report


def execute(args):
    if args.stage == "report":
        print(json.dumps(summary(args.path, args.path.parent.name.split("_")[0]), indent=2))
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.stage + time.strftime("_%Y%m%d-%H%M%S_"), dir=LOGS))
    print("Logs:", out)
    (out / "args.json").write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
    if args.stage == "preflight":
        run_preflight(args, out)
    elif args.stage == "camera":
        from .gemini335 import probe
        report = probe(out)
        write_report(out, report)
        if not report["passed"]:
            raise SystemExit("STOP: Gemini stream outside probe limits")
    elif args.stage == "remote":
        write_report(out, check_remote(args.net_if))
    elif args.stage == "tracker":
        report = check_tracker_readonly(args.net_if, steps=args.steps, out=out)
        write_report(out, report)
        if not report["passed"]:
            raise SystemExit("STOP: Read-only Tracker FPS or output outside limits")
    elif args.stage == "check":
        from .orin_check import check
        stamp = LOGS / "orin_pass.json"
        stamp.unlink(missing_ok=True)
        check(out)
        run_controller(parse(["dry-hanging"]), out)
        stamp.write_text(json.dumps({"fingerprint": fingerprint(), "run": out.name}))
        print("OFFLINE CHECK PASSED. Physical verification still required.")
    elif args.stage == "localization":
        from .real_localization import launch
        launch(args.odom_frame, out)
    elif args.stage == "udp":
        from .real_localization import check_udp
        write_report(out, check_udp())
    else:
        run_controller(args, out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"STOP: {exc}")
