"""Orin offline screen. No hardware publishers, sensors or motion options."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import platform
import subprocess
import sys
import threading
import time

import numpy as np

from . import deploy_g1_onboard as app
from .generator_numpy_runtime import GENERATOR_TRT_ENGINES
from .real_test import ROOT, EXPORT, YOLO, YOLO_ENGINE, resolve_yolo_model


def check(out):
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise SystemExit("check requires Linux aarch64 on the target Orin. For offline use: dry-hanging")
    if sys.version_info < (3, 8):
        raise SystemExit("Python 3.8+ required")
    camera = app.load_onboard_yaml_config(app.DEFAULT_CONFIG_YAML)["sensors"].get("camera", "d435i_depth")
    backend = "cv2" if camera == "gemini335" else "pyrealsense2"
    for name in ("unitree_sdk2py", backend, "onnxruntime", "tensorrt", "pycuda.driver"):
        if importlib.util.find_spec(name) is None:
            raise SystemExit(f"Missing {name} in the current environment")
    from unitree_sdk2py.utils.crc import CRC
    CRC()  # Some wheels omit the architecture-specific shared library.
    import tensorrt as trt
    if not str(trt.__version__).startswith("8.5."):
        raise SystemExit("Check the board version. This deployment targets TensorRT 8.5.x")
    if (ROOT / "SHA256SUMS").is_file():
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=ROOT, check=True)
    from . import depth_native
    depth_native.build()
    for test in ("test_gemini335", "test_onboard_faults", "test_yoloe_pickup", "test_real_entry", "test_depth_equivalence", "test_session_workflow"):
        print("Offline tests:", test)
        subprocess.run([sys.executable, "-B", str(ROOT / "tests" / (test + ".py"))],
                       stdout=subprocess.DEVNULL, check=True)
    if not (EXPORT / "sim_depth.npz").is_file():
        raise SystemExit("Use the deployment bundle with sim_depth.npz in the export directory")
    engines = [EXPORT / name for name in GENERATOR_TRT_ENGINES]
    if YOLO.is_file():
        engines.append(YOLO_ENGINE)
    if not all(e.is_file() and e.stat().st_size for e in engines):
        subprocess.run(["bash", str(EXPORT / "build_trt85_engines.sh")], check=True)
    if not all(e.is_file() and e.stat().st_size for e in engines):
        raise SystemExit("Incomplete TensorRT build. Rebuild in a fresh bundle.")
    yolo_path = resolve_yolo_model()
    app.CartonMasks(yolo_path)
    report = {"camera": camera, "depth_fixture": "D435i synthetic only", "tensorrt": str(trt.__version__), "yolo_model": yolo_path.name, "offline_screen_pass": False}
    try:
        measure(out, report)
        if not all(report["checks"].values()):
            raise SystemExit("Offline budget or output check failed")
        report["offline_screen_pass"] = True
    finally:
        text = json.dumps(report, indent=2, allow_nan=False)
        (out / "orin_summary.json").write_text(text, encoding="utf-8")
        print(text)


def valid_depth_sample(det):
    """All 40 bundled frames contain a trackable visible box."""
    return (det is not None and det.valid and 0.35 <= det.confidence <= 1.0
            and np.isfinite(det.obj_pos_b).all() and np.isfinite(det.obj_quat_b).all())


def measure(out, report):
    export = EXPORT
    meta, tracker, gen, _ = app.build_inference_backends(export, None, None, True)
    tracker_obs = np.zeros((1, 510), dtype=np.float32)
    times = []
    for _ in range(500):
        start = time.perf_counter()
        y = tracker(tracker_obs)
        times.append((time.perf_counter() - start) * 1000)
        if not np.isfinite(y).all():
            raise RuntimeError("Invalid tracker output")
    report["tracker_dummy_p99_ms"] = float(np.percentile(times, 99))
    enc, den = app._load_onnxruntime_generator_fns(
        export / "generator_obs_encoder.onnx", export / "generator_denoiser_step.onnx"
    )
    ref = app.NumpyDDIMGeneratorRuntime(
        export / "generator_norm_cfg.npz", encode_fn=enc, denoise_step_fn=den
    )

    def v(x):
        return np.asarray(x, np.float32).reshape(1, 1, -1)

    max_err = 0.0
    times = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(gen.worker_warmup).result(timeout=30)
        for k, p in enumerate(
            ([0.55, 0.0, -0.63], [0.4, 0.05, -0.1], [0.5, -0.08, -0.58])
        ):
            obs = dict(
                obj_pos_b=v(p),
                obj_ori_b=v([1, 0, 0, 0]),
                joint_pos=v(meta["default_joint_pos"]),
                project_gravity=v([0, 0, -1]),
                target_obj_pos_b=v([1.25, 0, -0.63]),
                target_obj_ori_b=v([1, 0, 0, 0]),
                last_command=v(np.zeros(36)),
            )
            pred = pool.submit(gen, obs, 42 + k).result(timeout=30)
            ref_pred = ref.predict(obs, seed=42 + k)
            if (
                pred.shape != (1, 36, 36)
                or not np.isfinite(pred).all()
                or not np.isfinite(ref_pred).all()
            ):
                raise RuntimeError("Invalid plan")
            max_err = max(max_err, float(np.max(abs(pred - ref_pred))))
        for _ in range(30):
            times.append(pool.submit(gen.worker_warmup).result(timeout=30) * 1000)
    report["plan_max_abs_error_3_probes"] = max_err
    report["generator_dummy_max_ms"] = max(times)
    cam = app.RealSenseDepthThread(
        width=424, height=240, fps=30, box_estimator=app.DepthBoxEstimator()
    )
    kin = app.G1NumpyKinematics()
    depths = []
    invalid = []
    with np.load(export / "sim_depth.npz", allow_pickle=False) as samples:
        depth_imgs = samples["depth"]
        q_arr = samples["q"]
        quat_arr = samples["quat"]
        hint_arr = samples["hint"]
        # Cold-start warmup frame (real controller warms up camera during PREFLIGHT_WAIT before takeover).
        cam.update_kinematics(kin.compute_state(q_arr[0], pelvis_quat_wxyz=quat_arr[0]), prev_obj_pos_b=None)
        cam.process_frame_once(depth_imgs[0])
        cold_ms = float(cam.read_latest_detection()[2])
        for i, (img, q, quat, hint) in enumerate(zip(depth_imgs, q_arr, quat_arr, hint_arr)):
            state = kin.compute_state(q, pelvis_quat_wxyz=quat)
            cam.update_kinematics(state, prev_obj_pos_b=hint if i >= 3 else None)
            if not valid_depth_sample(cam.process_frame_once(img)):
                invalid.append(i)
            depths.append(cam.read_latest_detection()[2])
    report["synthetic_depth_cold_ms"] = cold_ms
    report["synthetic_depth_frames"] = len(depths)
    report["synthetic_depth_invalid_indices"] = invalid
    report["synthetic_depth_median_ms"] = float(np.median(depths))
    report["synthetic_depth_p99_ms"] = float(np.percentile(depths, 99))
    report["synthetic_depth_max_ms"] = float(max(depths))

    logfile = out / "dry_auto.npz"
    conc = run_concurrent_dry_load(export, logfile, max_steps=200)
    report.update(conc)
    checks = {
        "tracker": report["tracker_dummy_p99_ms"] < 3.5,
        "generator": max(times) < 120 and report["max_worker_ms"] < 120,
        "trajectory": max_err < 0.01,
        "depth": len(depths) == 40 and not invalid and all(0 < dt < 12 for dt in depths),
        "concurrent_depth": (
            report["concurrent_depth_frames"] >= 60
            and not report["concurrent_depth_error"]
            and report["concurrent_depth_p99_ms"] < 20
        ),
        "loop": report["loop_compute_p99_ms"] < 14,
        "dry_run": report["ticks"] == 200
        and not report["fault_reason"]
        and report["plans_delivered"] >= 2
        and report["active_frames"] > 0,
    }
    report["checks"] = checks


def run_concurrent_dry_load(export, logfile, max_steps: int = 200, config_path=None):
    """Run 50Hz control + async 2.5Hz Generator concurrently with a 30Hz background depth worker."""
    with np.load(export / "sim_depth.npz", allow_pickle=False) as samples:
        depth_imgs = samples["depth"].copy()
        q_arr = samples["q"].copy()
        quat_arr = samples["quat"].copy()
        hint_arr = samples["hint"].copy()

    bg_cam = app.RealSenseDepthThread(width=424, height=240, fps=30, box_estimator=app.DepthBoxEstimator())
    bg_kin = app.G1NumpyKinematics()
    bg_cam.update_kinematics(bg_kin.compute_state(q_arr[0], pelvis_quat_wxyz=quat_arr[0]), prev_obj_pos_b=None)
    bg_cam.process_frame_once(depth_imgs[0])

    stop_bg = threading.Event()
    control_phase = threading.Event()
    bg_times: list[float] = []
    bg_errors: list[str] = []

    def _bg_depth_30hz() -> None:
        idx = 0
        period = 1.0 / 30.0
        n = len(depth_imgs)
        control_phase.wait(timeout=30.0)
        try:
            while not stop_bg.is_set():
                t0 = time.monotonic()
                k = idx % n
                st = bg_kin.compute_state(q_arr[k], pelvis_quat_wxyz=quat_arr[k])
                bg_cam.update_kinematics(st, prev_obj_pos_b=hint_arr[k] if k >= 3 else None)
                det = bg_cam.process_frame_once(depth_imgs[k])
                if not valid_depth_sample(det):
                    bg_errors.append(f"invalid_concurrent_depth_frame({k})")
                    break
                bg_times.append(float(bg_cam.read_latest_detection()[2]))
                idx += 1
                rem = period - (time.monotonic() - t0)
                if rem > 0.0:
                    stop_bg.wait(rem)
        except Exception as exc:
            bg_errors.append(f"{type(exc).__name__}: {exc}")

    orig_build = app.build_inference_backends

    def _build_then_start_depth(*args, **kwargs):
        res = orig_build(*args, **kwargs)
        control_phase.set()
        return res

    worker = threading.Thread(target=_bg_depth_30hz, name="orin_check_30hz_depth", daemon=True)
    worker.start()
    app.build_inference_backends = _build_then_start_depth
    try:
        cmd = ["--dry_run", "--level", "4_autonomous", "--max_steps", str(int(max_steps)),
               "--export_dir", str(export), "--log_out", str(logfile)]
        if config_path is not None:
            cmd += ["--config", str(config_path)]
        app.main(cmd)
    finally:
        app.build_inference_backends = orig_build
        control_phase.set()
        stop_bg.set()
        worker.join(timeout=2.0)

    with np.load(logfile, allow_pickle=False) as data:
        return dict(
            fault_reason=str(data["fault_reason"]),
            ticks=int(data["t"].size),
            loop_compute_p99_ms=float(np.percentile(data["loop_dt_ms"], 99)),
            plans_delivered=int(data["planner_delivery_ms"].size),
            max_worker_ms=float(max(data["planner_worker_ms"], default=0.0)),
            active_frames=int(np.sum(data["fsm_state"] == "VISION_TRACK")),
            concurrent_depth_frames=len(bg_times),
            concurrent_depth_p99_ms=float(np.percentile(bg_times, 99)) if bg_times else 999.0,
            concurrent_depth_max_ms=float(max(bg_times)) if bg_times else 999.0,
            concurrent_depth_error=bg_errors[0] if bg_errors else "",
        )
