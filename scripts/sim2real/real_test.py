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
MAX_WORKER_MS = 80.0
MAX_PERIOD_MS = 35.0
LEVELS = {"hanging": ("1_hanging", 300), "stand": ("2_stand", 500),
          "stand-vision": ("3_stand_vision", 500), "carry": ("4_autonomous", 1500)}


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
    stages = {"camera": "read-only Gemini RGB-D probe (no DDS)", "remote": "read-only remote press and release check", "check": "offline Orin checks", "dry-hanging": "offline hanging check",
              "ground": "read-only ground check", "vision": "read-only YOLOE check",
              "localization": "start Livox, FAST-LIO and UDP", "udp": "check 100 packets",
              "report": "summarize an NPZ log"}
    stages.update({key: "MOTION: " + val[0] for key, val in LEVELS.items()})
    for name, text in stages.items():
        p = sub.add_parser(name, help=text, allow_abbrev=False)
        if name in LEVELS or name in ("ground", "vision", "remote"):
            p.add_argument("--net_if", default=os.getenv("G1_IFACE"))
        if name == "ground":
            p.add_argument("--write_local_calib", action="store_true",
                           help="Write recommended RPY to the selected camera calibration file")
        if name in ("vision", "stand-vision", "carry"):
            p.add_argument("--pickup_xy", nargs=2, type=finite, metavar=("X", "Y"))
        if name in LEVELS:
            p.add_argument("--release_motion_switcher", action="store_true",
                           help="Explicitly request release of the native controller")
            if name != "hanging":
                p.add_argument("--no_wait_ground", action="store_true",
                               help="Skip suspended pre-ground hold & Enter confirmation (only when already grounded)")
        if name == "carry":
            p.add_argument("target", nargs=3, type=finite, metavar="METRES", help="world X Y Z of box centre")
        if name == "localization":
            p.add_argument("--odom_frame", choices=["imu", "lidar"], default=os.getenv("ODOM_FRAME"))
        if name == "report":
            p.add_argument("path", type=Path)
    args = parser.parse_args(argv or ["--help"])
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
    if stage in ("vision", "stand-vision", "carry"):
        cmd += ["--yoloe", str(resolve_yolo_model())]
        if args.pickup_xy is not None:
            cmd += ["--pickup_xy", *map(str, args.pickup_xy)]
    if stage in ("ground", "vision"):
        extra = ["--check_box"] if stage == "vision" else ["--check_ground_calib"]
        if stage == "ground" and getattr(args, "write_local_calib", False):
            extra.append("--write_local_calib")
        return cmd + extra
    level, steps = LEVELS[stage]
    cmd += ["--level", level, "--max_steps", str(steps), "--log_out", str(log)]
    if stage == "carry":
        cmd += ["--target_pos_w", *map(str, args.target)]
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
    print("运行中按遥控器 L2+B 或终端 [o] 键请求阻尼退场，阻尼无法维持站立，程序不自动恢复原厂控制。")
    if args.stage != "hanging" and not getattr(args, "no_wait_ground", False):
        print("安全交接流程：先在龙门架悬挂调试态(owner='')插值拉至默认站姿，下放吊绳双脚触地后按 [Enter] 无缝切入闭环。")
    if args.stage in ("stand", "stand-vision"):
        print("500 周期后继续平衡。看到 WAIT_SUPPORT 后确认吊架可靠承重且双脚仍接地，按 y 再按 Enter 退出。")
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
        if "expected_steps" in z and stage not in ("carry", "dry-carry"):
            expected_ticks_ok = ticks >= int(z["expected_steps"])
        timing_ok = (
            compute_p99 < MAX_COMPUTE_P99_MS
            and max_worker < MAX_WORKER_MS
            and (worst_period is None or (0.0 < worst_period < MAX_PERIOD_MS))
        )
        handoff_ok = handoff_deg is not None and handoff_deg <= MAX_HANDOFF_DEG
        confirmed = bool(z["support_confirmed"]) if "support_confirmed" in z else False
        wait_ticks = int(z["support_wait_ticks"]) if "support_wait_ticks" in z else 0
        support_ok = stage not in ("stand", "stand-vision") or (confirmed and wait_ticks > 0)
        ok = (support_ok and i > 0 and not fault and not int(z["write_failures"]) and int(z["damping_writes"]) > 0
              and np.isfinite(z["q_cmd"]).all() and (stage != "carry" or latched)
              and expected_ticks_ok and timing_ok and handoff_ok)
        if stage in ("hanging", "dry-hanging"):
            ok = (ok and np.all(z["fsm_state"][active] == "HANGING_HOLD")
                  and np.allclose(z["q_cmd"][active], z["q_cmd"][i], atol=1e-6))
        return dict(stage=stage, passed=bool(ok), ticks=ticks, fault_reason=fault, task_latched=latched,
                    write_failures=int(z["write_failures"]), damping_writes=int(z["damping_writes"]),
                    support_confirmed=confirmed, support_wait_ticks=wait_ticks,
                    handoff_max_deg=handoff_deg,
                    handoff_joint_sdk=int(jump.argmax()) if i else None,
                    worst_period_ms=worst_period,
                    compute_p99_ms=compute_p99,
                    max_worker_ms=max_worker)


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
            raise SystemExit("STOP: run bash run_real.sh check on this board and build first")
        if stage in ("stand-vision", "carry") and gemini_selected():
            verify_vision_pass(live_stamp, args.pickup_xy)
        if stage == "carry":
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
    if sys.platform == "linux" and args.stage not in ("report", "localization"):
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


def execute(args):
    if args.stage == "report":
        print(json.dumps(summary(args.path, args.path.parent.name.split("_")[0]), indent=2))
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.stage + time.strftime("_%Y%m%d-%H%M%S_"), dir=LOGS))
    print("Logs:", out)
    (out / "args.json").write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
    if args.stage == "camera":
        from .gemini335 import probe
        report = probe(out)
        write_report(out, report)
        if not report["passed"]:
            raise SystemExit("STOP: Gemini stream outside probe limits")
    elif args.stage == "remote":
        write_report(out, check_remote(args.net_if))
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
