"""Offline regression tests for the unified `preflight` + continuous `5_session` workflow.

Zero hardware, zero ROS, zero camera, zero network required.
Covers TC-01 through TC-07:
- TC-01: `preflight` code freshness (`REVISION.txt` + `SHA256SUMS` + fingerprint) and strict zero-LowCmd guarantee
- TC-02: No auto-damping on step limits / completion across all states + 1-tick global `[o]` damping response
- TC-03: Online `GROUND_VERIFY` (floor extrinsic + LIO UDP) and in-place `[c]` 3-frame recalibration while standing
- TC-04: Waiting in `SEARCH_AND_STAND` without box, moving-box debounce, 1.5s settled auto-start, near-target guard
- TC-05: Dynamic vision re-acquisition when box is relocated mid-approach or removed from view
- TC-06: Dual-mode `[p]` pause (empty-handed full stand vs holding-box arm lock + `contact_intent=1.0`) and `[p]` resume
- TC-07: Soft fault -> `SAFE_STAND` (no damping) vs hard safety fault -> immediate `DAMPING_FAULT`
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import deploy_g1_onboard as app
from scripts.sim2real import real_test as rt
from scripts.sim2real.depth_box_perception import BoxDetectionResult
from scripts.sim2real.kinematics_np import G1_29DOF_SDK_JOINT_NAMES, G1_ISAACLAB_BFS_JOINT_NAMES
from scripts.sim2real.policy_runtime import PolicyRuntime, RuntimeConfig, RuntimeObservation


def _make_meta():
    return dict(
        joint_names=list(G1_29DOF_SDK_JOINT_NAMES),
        default_joint_pos=np.zeros(29, dtype=np.float64),
        action_scale=np.ones(29, dtype=np.float64),
        kp=np.full(29, 40.0, dtype=np.float64),
        kd=np.full(29, 2.0, dtype=np.float64),
        soft_lower=np.full(29, -2.5, dtype=np.float64),
        soft_upper=np.full(29, 2.5, dtype=np.float64),
    )


def _make_det(pos_b, *, valid=True, conf=0.92, capture_sec=None):
    return BoxDetectionResult(
        valid=valid,
        obj_pos_b=np.asarray(pos_b, dtype=np.float64),
        obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        confidence=float(conf),
        num_cluster_points=120,
        mode="top_rect" if valid else "none",
        capture_sec=app.time.monotonic() if capture_sec is None else capture_sec,
    )


class _FakeBridge:
    def __init__(self, *_a, **_kw):
        self.fault_reason = ""
        self.write_failures = 0
        self.mode_machine = 5
        self.remote_keys = 0
        self.remote_header_bad = False
        self.cmds = []
        self.damped = 0
        self._lowcmd_active = False
        self.q_sdk = np.zeros(29, dtype=np.float64)
        self.quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.step_cb = None
        self.read_calls = 0

    def check_input(self):
        return 0

    def connect_lowstate(self):
        pass

    def activate_lowcmd(self, **_kw):
        self._lowcmd_active = True

    def read_state(self):
        self.read_calls += 1
        if self.step_cb is not None:
            self.step_cb(self)
        return (app.time.monotonic(), self.q_sdk.copy(), np.zeros(29), self.quat_wxyz.copy(), np.zeros(3))

    def send_command(self, q, kp, kd):
        self.cmds.append((q.copy(), kp.copy(), kd.copy()))

    def enter_damping_and_hold(self, duration_sec=1.0):
        self.damped = 10
        return 10

    def hold_damping_until_enter(self):
        return 0

    def stop(self):
        pass


class _FakeKeys:
    def __init__(self, seq):
        self._it = iter(seq)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def poll_key(self):
        return next(self._it, None)


class _ScriptedCamera:
    """Deterministic non-blocking camera stub for `5_session` offline workflow tests."""

    def __init__(self, det_fn, ground_reports=None):
        self._det_fn = det_fn
        self._ground_reports = list(
            ground_reports
            if ground_reports is not None
            else [dict(camera="gemini335", valid=True, tilt_error_deg=0.25, height_error_m=0.003)]
        )
        self.error = ""
        self.last_capture_sec = app.time.monotonic()
        self.acquisition_enabled = False
        self.reacquire_blocked = False
        self.reacquire_requests = 0
        self.ground_requests = []
        self._ground_req_seq = 0
        self._ground_resp = None
        self._seq = 0
        self._kin = None
        self._acquired = app.threading.Event()
        self.stopped = False

    def start(self):
        self.last_capture_sec = app.time.monotonic()

    def stop(self):
        self.stopped = True

    def enable_acquisition(self):
        self.acquisition_enabled = True

    def set_reacquire_blocked(self, blocked: bool):
        self.reacquire_blocked = bool(blocked)

    def request_reacquire(self):
        self.reacquire_requests += 1
        self._acquired.clear()

    def request_ground_check(self, write_calib: bool = False) -> int:
        self._ground_req_seq += 1
        self.ground_requests.append((self._ground_req_seq, bool(write_calib)))
        rep = self._ground_reports.pop(0) if len(self._ground_reports) > 1 else self._ground_reports[0]
        self._ground_resp = (self._ground_req_seq, dict(rep))
        return self._ground_req_seq

    def poll_ground_check(self):
        return self._ground_resp

    def update_kinematics(self, kin, prev_obj_pos_b=None):
        self._kin = kin
        self.last_capture_sec = app.time.monotonic()

    def read_latest_detection(self):
        self._seq += 1
        now = app.time.monotonic()
        self.last_capture_sec = now
        det = self._det_fn(self._seq, self._kin, now, self)
        if det is not None and det.valid:
            self._acquired.set()
        return self._seq, det, 1.5


def _patch_session_env(cam, keys_seq, gen_fn, *, bridge_cls=_FakeBridge, lio_fn=None):
    meta = _make_meta()
    tracker = Mock(return_value=np.zeros(29, dtype=np.float64))
    if isinstance(gen_fn, Mock):
        gen_fn.worker_warmup = None
    lio_stamp = [1.0]

    def _default_lio(_sock, last_stamp):
        lio_stamp[0] += 0.1
        return (lio_stamp[0], np.eye(4, dtype=np.float64))

    return [
        patch.object(app, "build_inference_backends", return_value=(meta, tracker, gen_fn, True)),
        patch.object(app, "UnitreeG1LowLevelBridge", bridge_cls),
        patch.object(app, "_TerminalKeyReader", side_effect=lambda **_kw: _FakeKeys(keys_seq)),
        patch.object(app, "GeminiDepthThread", return_value=cam),
        patch.object(app, "RealSenseDepthThread", return_value=cam),
        patch.object(app, "wait_for_initial_lio_packet", return_value=(1.0, np.eye(4, dtype=np.float64))),
        patch.object(app, "read_new_lio", side_effect=lio_fn or _default_lio),
        patch.object(app.socket, "socket", return_value=Mock()),
        patch.object(app.time, "sleep", side_effect=lambda _dt, _s=app.time.sleep: _s(0.002)),
    ]


class SessionWorkflowTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # TC-01: preflight code freshness + SHA256 tampering block + zero LowCmd
    # ------------------------------------------------------------------
    def test_tc01_preflight_code_freshness_and_readonly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "sample.py"
            src.write_text("x = 1\n", encoding="utf-8")
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            (root / "SHA256SUMS").write_text(f"{digest}  sample.py\n", encoding="utf-8")
            (root / "REVISION.txt").write_text("commit 3a4426c 2026-12-20\n", encoding="utf-8")
            logs = root / "logs"
            logs.mkdir()
            (logs / "orin_pass.json").write_text(json.dumps({"fingerprint": "fp-ok"}), encoding="utf-8")

            with patch.object(rt, "ROOT", root), patch.object(rt, "LOGS", logs), \
                    patch.object(rt, "fingerprint", return_value="fp-ok"):
                info = rt.check_code_freshness()
                self.assertTrue(info["passed"])
                self.assertTrue(info["revision_present"])
                self.assertEqual(info["sha256"]["checked_files"], 1)
                self.assertTrue(info["offline_check_current"])

                # Tamper with tracked file -> must reject immediately.
                src.write_text("x = 2\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                    rt.check_code_freshness()

            # Restore valid file and run end-to-end read-only `preflight`.
            src.write_text("x = 1\n", encoding="utf-8")
            args = rt.parse(["preflight", "--net_if", "eth0", "--steps", "10"])
            with patch.object(rt, "ROOT", root), patch.object(rt, "LOGS", logs), \
                    patch.object(rt, "fingerprint", return_value="fp-ok"), \
                    patch.object(rt.socket, "if_nametoindex", return_value=1), \
                    patch.dict("os.environ", {"ROS_DOMAIN_ID": "0", "ROS_DISTRO": "", "AMENT_PREFIX_PATH": "", "ROS_PACKAGE_PATH": ""}), \
                    patch("scripts.sim2real.gemini335.probe", return_value={"passed": True, "fps": 29.7}), \
                    patch.object(rt, "check_remote", return_value={"passed": True, "released": True}), \
                    patch.object(rt, "check_tracker_readonly", return_value={"passed": True, "achieved_fps": 49.8}), \
                    patch("scripts.sim2real.real_localization.check_udp", return_value={"packets": 100, "receive_hz": 10.0}), \
                    patch.object(app.UnitreeG1LowLevelBridge, "activate_lowcmd") as act_lowcmd:
                rep = rt.run_preflight(args, logs)
                self.assertTrue(rep["passed"])
                self.assertTrue((logs / "summary.json").is_file())
                act_lowcmd.assert_not_called()

    # ------------------------------------------------------------------
    # TC-02: No auto-damping on step limits / completion + global [o] stop
    # ------------------------------------------------------------------
    def test_tc02_no_auto_damping_and_global_o_key_estop(self):
        # Part A: `1_hanging --no_auto_damping` runs well past `max_steps=5` and only stops on `[o]`.
        keys = [None] * 18 + ["o"]
        meta = _make_meta()
        tracker = Mock(return_value=np.zeros(29))
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hang_no_auto.npz"
            argv = ["deploy", "--level", "1_hanging", "--startup_ramp_sec", "0.02", "--max_steps", "5",
                    "--no_auto_damping", "--damping_hold_sec", "0.01", "--log_out", str(log)]
            with patch.object(sys, "argv", argv), \
                    patch.object(app, "build_inference_backends", return_value=(meta, tracker, None, True)), \
                    patch.object(app, "UnitreeG1LowLevelBridge", _FakeBridge), \
                    patch.object(app, "_TerminalKeyReader", return_value=_FakeKeys(keys)), \
                    patch.object(app.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "operator_estop_key"):
                    app.main()
            with np.load(log) as data:
                self.assertEqual(len(data["t"]), 18)  # Ran past max_steps=5 until [o] at index 18!
                self.assertEqual(str(data["fault_reason"]), "operator_estop_key")
                self.assertEqual(int(data["damping_writes"]), 10)

        # Part B: `5_session` stays in SEARCH_AND_STAND well past max_steps=8 without damping, then exits cleanly on [o].
        cam = _ScriptedCamera(lambda _seq, _kin, _now, _c: None)
        gen = Mock(return_value=np.zeros((1, 36, 36), dtype=np.float32))
        keys_s = [None] * 25 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s = Path(td) / "session_no_auto.npz"
            argv_s = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.04",
                      "--max_steps", "8", "--box_settle_sec", "0.10", "--damping_hold_sec", "0.01",
                      "--log_out", str(log_s)]
            patches = _patch_session_env(cam, keys_s, gen)
            orig_sleep = app.time.sleep
            patches[-1] = patch.object(app.time, "sleep", side_effect=lambda _dt: orig_sleep(0.004))
            with patch.object(sys, "argv", argv_s):
                for p in patches:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches):
                        p.stop()
            with np.load(log_s) as data:
                self.assertEqual(len(data["t"]), 25)
                self.assertEqual(str(data["fault_reason"]), "")
                self.assertEqual(str(data["exit_reason"]), "operator_estop_key")
                self.assertTrue(bool(data["ground_verified"]))
                self.assertEqual(int(data["damping_writes"]), 10)
            rep = rt.summary(log_s, "session")
            self.assertTrue(rep["passed"], rep)
            self.assertEqual(rep["exit_reason"], "operator_estop_key")

    # ------------------------------------------------------------------
    # TC-03: Online GROUND_VERIFY + in-place [c] recalibration while standing
    # ------------------------------------------------------------------
    def test_tc03_online_ground_verify_and_inplace_recalibration(self):
        bad_ground = dict(camera="gemini335", valid=True, tilt_error_deg=3.5, height_error_m=0.04)
        fixed_ground = dict(camera="gemini335", valid=True, tilt_error_deg=0.18, height_error_m=0.004,
                            recalibrated=True, written_local_calib="gemini335_calib.yaml")
        cam = _ScriptedCamera(lambda _seq, _kin, _now, _c: None, ground_reports=[bad_ground, fixed_ground])
        gen = Mock(return_value=np.zeros((1, 36, 36), dtype=np.float32))
        # Stay in GROUND_VERIFY for several ticks, press 'c' to recalibrate in place, verify transition to SEARCH_AND_STAND, then 'o'.
        keys_s = [None] * 6 + ["c"] + [None] * 6 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s = Path(td) / "session_ground_recalib.npz"
            argv_s = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                      "--damping_hold_sec", "0.01", "--log_out", str(log_s)]
            patches = _patch_session_env(cam, keys_s, gen)
            with patch.object(sys, "argv", argv_s):
                for p in patches:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches):
                        p.stop()
            self.assertEqual(cam.ground_requests, [(1, False), (2, True)])
            self.assertTrue(cam.acquisition_enabled)
            with np.load(log_s) as data:
                states = data["session_state"].tolist()
                self.assertIn("GROUND_VERIFY", states)
                self.assertIn("SEARCH_AND_STAND", states)
                self.assertTrue(bool(data["ground_verified"]))
                self.assertEqual(str(data["fault_reason"]), "")

    # ------------------------------------------------------------------
    # TC-04: Wait without box -> moving box debounce -> settled auto-start + near-target guard
    # ------------------------------------------------------------------
    def test_tc04_wait_without_box_debounce_auto_start_and_near_target_guard(self):
        # Part A: No box (ticks 1..6) -> moving box (ticks 7..10) -> stationary box (ticks 11+) -> auto-start!
        def det_seq(seq, kin, now, _cam):
            z_b = (kin.z_floor_in_g_torso + 0.14) if kin is not None else -0.65
            if seq <= 6:
                return None
            if seq <= 10:
                return _make_det([0.70 + 0.08 * (seq - 6), 0.0, z_b], capture_sec=now)
            return _make_det([0.80, 0.0, z_b], capture_sec=now)

        cam = _ScriptedCamera(det_seq)
        plan = np.zeros((1, 36, 36), dtype=np.float32)
        plan[:, :, 29] = 0.25  # forward walk cmd
        gen = Mock(return_value=plan)
        keys_s = [None] * 30 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s = Path(td) / "session_autostart.npz"
            argv_s = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                      "--box_settle_sec", "0.08", "--move_xy", "0.90", "0.0",
                      "--damping_hold_sec", "0.01", "--log_out", str(log_s)]
            patches = _patch_session_env(cam, keys_s, gen)
            with patch.object(sys, "argv", argv_s):
                for p in patches:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches):
                        p.stop()
            with np.load(log_s) as data:
                states = data["session_state"].tolist()
                self.assertIn("SEARCH_AND_STAND", states)
                self.assertIn("CARRY_ACTIVE", states)
                # First CARRY_ACTIVE must happen after moving box settled (step > 12).
                first_carry = states.index("CARRY_ACTIVE")
                self.assertGreater(first_carry, 12)
                self.assertGreaterEqual(int(data["planner_requests"]), 1)

        # Part B: Fixed target too close to detected box (< 0.55m) -> refuses start and stays standing.
        def det_near(_seq, kin, now, _cam):
            z_b = (kin.z_floor_in_g_torso + 0.14) if kin is not None else -0.65
            return _make_det([1.15, 0.0, z_b], capture_sec=now)

        cam2 = _ScriptedCamera(det_near)
        gen2 = Mock(return_value=plan)
        keys_s2 = [None] * 18 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s2 = Path(td) / "session_near_guard.npz"
            argv_s2 = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                       "--box_settle_sec", "0.04", "--target_pos_w", "1.25", "0.0", "0.14",
                       "--damping_hold_sec", "0.01", "--log_out", str(log_s2)]
            patches2 = _patch_session_env(cam2, keys_s2, gen2)
            with patch.object(sys, "argv", argv_s2):
                for p in patches2:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches2):
                        p.stop()
            with np.load(log_s2) as data:
                self.assertNotIn("CARRY_ACTIVE", data["session_state"].tolist())
                self.assertEqual(int(data["planner_requests"]), 0)

    # ------------------------------------------------------------------
    # TC-05: Dynamic vision re-acquisition when box is relocated or removed
    # ------------------------------------------------------------------
    def test_tc05_dynamic_vision_reacquire_on_relocation_and_removal(self):
        # Part A: Perception worker automatically resets `_acquired` after `reacquire_loss_frames` invalid tracks.
        est = Mock()
        est.track.return_value = _make_det([0.5, 0.0, -0.65], valid=False, conf=0.0)
        worker = app.RealSenseDepthThread(
            box_estimator=est,
            carton_masks=Mock(return_value=[]),
            allow_reacquire=True,
            reacquire_loss_frames=3,
            acquisition_enabled=True,
        )
        kin = app.G1NumpyKinematics().compute_state(np.zeros(29), project_gravity_pelvis=np.array([0.0, 0.0, -1.0]))
        worker.update_kinematics(kin)
        worker._acquired.set()
        worker._focus = _make_det([0.8, 0.0, -0.65], valid=True, conf=0.9)
        dep = np.ones((240, 424), dtype=np.float32)
        for _ in range(3):
            worker.process_frame_once(dep, None, app.time.monotonic())
        self.assertFalse(worker._acquired.is_set())
        self.assertIsNone(worker._focus)

        # Part B: Mid-approach box jumps to a new position (>0.15m) -> reacquire_events increments without fault,
        # then box disappears (stale) -> smoothly falls back to SEARCH_AND_STAND instead of damping!
        def det_move(seq, kin_s, now, _cam):
            z_b = (kin_s.z_floor_in_g_torso + 0.14) if kin_s is not None else -0.65
            if seq <= 14:
                return _make_det([0.75, 0.0, z_b], capture_sec=now)
            if seq <= 22:
                return _make_det([0.95, 0.25, z_b], capture_sec=now)  # Relocated box!
            return _make_det([0.95, 0.25, z_b], valid=False, conf=0.0, capture_sec=now - 5.0)  # Removed!

        cam = _ScriptedCamera(det_move)
        plan = np.zeros((1, 36, 36), dtype=np.float32)
        plan[:, :, 29] = 0.20
        gen = Mock(return_value=plan)
        keys_s = [None] * 55 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s = Path(td) / "session_reacquire.npz"
            argv_s = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                      "--box_settle_sec", "0.04", "--move_xy", "0.90", "0.0",
                      "--damping_hold_sec", "0.01", "--log_out", str(log_s)]
            patches = _patch_session_env(cam, keys_s, gen)
            with patch.object(sys, "argv", argv_s):
                for p in patches:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches):
                        p.stop()
            with np.load(log_s) as data:
                states = data["session_state"].tolist()
                self.assertEqual(str(data["fault_reason"]), "")
                self.assertGreaterEqual(int(data["reacquire_events"]), 2)
                self.assertEqual(states[-1], "SEARCH_AND_STAND")
                self.assertGreaterEqual(cam.reacquire_requests, 1)

    # ------------------------------------------------------------------
    # TC-06: Dual-mode pause (empty-handed vs holding-box arm lock) + resume
    # ------------------------------------------------------------------
    def test_tc06_dual_mode_pause_empty_and_holding_box_with_resume(self):
        # Unit-level strict joint verification on PolicyRuntime
        arm_pose = np.zeros(29, dtype=np.float32)
        arm_pose[15:] = np.linspace(0.35, 0.85, 14, dtype=np.float32)  # Distinct holding-box arm angles
        leg_bent = np.zeros(29, dtype=np.float32)
        leg_bent[:15] = 0.55  # Bent legs/waist while walking/crouching
        hold_walk_plan = np.zeros((1, 36, 36), dtype=np.float32)
        hold_walk_plan[:, :, :29] = (leg_bent + arm_pose)[
            app.build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, G1_ISAACLAB_BFS_JOINT_NAMES)
        ]
        hold_walk_plan[:, :, 29] = 0.40  # vx = 0.40 m/s
        hold_walk_plan[:, :, 35] = 1.0   # contact_intent = 1.0 (holding box!)

        rt_cfg = RuntimeConfig(supports_stand_start=True, latch_posture_ramp_steps=10, start_blend_steps=2)
        runtime = PolicyRuntime(
            rt_cfg,
            policy_joint_names=list(G1_29DOF_SDK_JOINT_NAMES),
            default_joint_pos_pol=np.zeros(29),
            action_scale_pol=np.ones(29),
            tracker_infer_fn=lambda _obs: np.zeros(29),
            generator_infer_fn=lambda _buf, _seed: hold_walk_plan.copy(),
        )
        obs = RuntimeObservation(
            base_ang_vel=np.zeros(3), project_gravity=np.array([0.0, 0.0, -1.0]),
            q_pol=np.zeros(29), qd_pol=np.zeros(29),
            tracker_obj_pos_b=np.array([0.28, 0.0, 0.05]), tracker_obj_ori_6d=np.array([1., 0., 0., 1., 0., 0.]),
            gen_obj_pos_b=np.array([0.28, 0.0, 0.05]), gen_obj_quat_b=np.array([1., 0., 0., 0.]),
            target_obj_pos_b=np.array([1.2, 0.0, -0.65]), target_obj_quat_b=np.array([1., 0., 0., 0.]),
            pelvis_z_m=0.72, max_ankle_z_m=0.04, obj_z_m=0.65, obj_speed_mps=0.1, goal_dist_xy_m=0.9,
        )
        runtime.reset(obs, precomputed_init_plan_bfs=hold_walk_plan)
        for _ in range(6):
            runtime.advance_after_step(obs, np.zeros(29))
        self.assertTrue(runtime.has_lifted_box)

        # 1) Holding-box pause: legs+waist (0..14) return to 0.0, arms (15..28) stay locked at arm_pose, contact stays 1.0!
        runtime.pause_to_stand(holding_box=True, q_hold_pol=runtime.current_cmd_36_pol[:29])
        for _ in range(15):
            runtime.advance_after_step(obs, np.zeros(29))
        np.testing.assert_allclose(runtime.current_cmd_36_pol[:15], 0.0, atol=1e-5)
        np.testing.assert_allclose(runtime.current_cmd_36_pol[15:29], arm_pose[15:], atol=1e-5)
        np.testing.assert_allclose(runtime.current_cmd_36_pol[29:35], 0.0, atol=1e-5)
        self.assertEqual(float(runtime.current_cmd_36_pol[35]), 1.0)

        # 2) Resume from holding-box pause keeps `has_lifted_box=True` and `contact_intent=1.0` without zeroing!
        runtime.resume_from_pause(obs, precomputed_init_plan_bfs=hold_walk_plan)
        self.assertFalse(runtime.is_paused)
        self.assertTrue(runtime.has_lifted_box)
        self.assertEqual(float(runtime.current_cmd_36_pol[35]), 1.0)

        # 3) Empty-handed pause: all 29 joints return to default_q (0.0) and contact_intent becomes 0.0!
        runtime.pause_to_stand(holding_box=False)
        for _ in range(15):
            runtime.advance_after_step(obs, np.zeros(29))
        np.testing.assert_allclose(runtime.current_cmd_36_pol[:29], 0.0, atol=1e-5)
        self.assertEqual(float(runtime.current_cmd_36_pol[35]), 0.0)

        # 4) Session integration: press [p] during CARRY_ACTIVE -> PAUSED_STAND -> press [p] -> resume -> press [o].
        cam = _ScriptedCamera(
            lambda _seq, kin_s, now, _c: _make_det(
                [0.80, 0.0, (kin_s.z_floor_in_g_torso + 0.14) if kin_s is not None else -0.65], capture_sec=now
            )
        )
        gen = Mock(return_value=hold_walk_plan.copy())
        keys_s = [None] * 14 + ["p"] + [None] * 6 + ["p"] + [None] * 8 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s = Path(td) / "session_pause_resume.npz"
            argv_s = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                      "--box_settle_sec", "0.04", "--move_xy", "0.90", "0.0",
                      "--damping_hold_sec", "0.01", "--log_out", str(log_s)]
            patches = _patch_session_env(cam, keys_s, gen)
            with patch.object(sys, "argv", argv_s):
                for p in patches:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches):
                        p.stop()
            with np.load(log_s) as data:
                states = data["session_state"].tolist()
                self.assertEqual(str(data["fault_reason"]), "")
                self.assertEqual(int(data["pause_events"]), 1)
                self.assertIn("PAUSED_STAND", states)
                p_idx = states.index("PAUSED_STAND")
                self.assertIn("CARRY_ACTIVE", states[:p_idx])
                self.assertTrue(any(s in ("SEARCH_AND_STAND", "CARRY_ACTIVE") for s in states[p_idx + 1:]))

    # ------------------------------------------------------------------
    # TC-07: Soft fault -> SAFE_STAND (no damping) vs Hard fault -> DAMPING_FAULT
    # ------------------------------------------------------------------
    def test_tc07_soft_fault_safe_stand_vs_hard_fault_damping(self):
        # Part A: Soft fault (planner_exception during CARRY_ACTIVE) -> SAFE_STAND (no damping) until [o].
        cam = _ScriptedCamera(
            lambda _seq, kin_s, now, _c: _make_det(
                [0.80, 0.0, (kin_s.z_floor_in_g_torso + 0.14) if kin_s is not None else -0.65], capture_sec=now
            )
        )
        plan = np.zeros((1, 36, 36), dtype=np.float32)
        plan[:, :, 29] = 0.25
        calls = [0]

        def flaky_gen(_obs, _seed):
            calls[0] += 1
            if calls[0] == 1:
                return plan.copy()
            raise RuntimeError("transient_trt_glitch")

        keys_s = [None] * 45 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s = Path(td) / "session_soft_fault.npz"
            argv_s = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                      "--box_settle_sec", "0.04", "--move_xy", "0.90", "0.0",
                      "--damping_hold_sec", "0.01", "--log_out", str(log_s)]
            patches = _patch_session_env(cam, keys_s, flaky_gen)
            with patch.object(sys, "argv", argv_s):
                for p in patches:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches):
                        p.stop()
            with np.load(log_s) as data:
                states = data["session_state"].tolist()
                self.assertEqual(str(data["fault_reason"]), "")
                self.assertIn("SAFE_STAND", states)
                self.assertEqual(len(data["t"]), 45)  # Stayed safely standing until [o] at step 45!

        # Part B: Hard hardware safety fault (roll > 45 deg) -> immediate DAMPING_FAULT without waiting for [o].
        class _RollFaultBridge(_FakeBridge):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                def _tilt(b):
                    if b.read_calls >= 12:
                        # 60 deg roll around +X
                        ang = np.radians(60.0)
                        b.quat_wxyz = np.array([np.cos(ang / 2), np.sin(ang / 2), 0.0, 0.0])
                self.step_cb = _tilt

        cam2 = _ScriptedCamera(lambda _seq, _kin, _now, _c: None)
        keys_none = [None] * 50
        with tempfile.TemporaryDirectory() as td:
            log_h = Path(td) / "session_hard_fault.npz"
            argv_h = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                      "--damping_hold_sec", "0.01", "--log_out", str(log_h)]
            patches2 = _patch_session_env(cam2, keys_none, Mock(return_value=plan), bridge_cls=_RollFaultBridge)
            with patch.object(sys, "argv", argv_h):
                for p in patches2:
                    p.start()
                try:
                    with self.assertRaisesRegex(RuntimeError, "roll_limit"):
                        app.main()
                finally:
                    for p in reversed(patches2):
                        p.stop()
            with np.load(log_h) as data:
                self.assertIn("roll_limit", str(data["fault_reason"]))
                self.assertEqual(str(data["safety_mode"][-1]), "DAMPING_FAULT")
                self.assertEqual(int(data["damping_writes"]), 10)

    # ------------------------------------------------------------------
    # TC-08: World-frame reacquire ignores robot rotation & Tracker-only bias
    # ------------------------------------------------------------------
    def test_tc08_world_frame_reacquire_ignores_body_rotation_and_tracker_only_bias(self):
        # Stationary box in world W at (0.80, 0.0, 0.14), while robot rotates +30 deg in world W!
        # In body frame, `obj_pos_b` shifts laterally by ~0.40m (>0.20m), which MUST NOT falsely trigger reacquire.
        yaw_rad_state = [0.0]
        lio_stamp = [1.0]

        def rotating_lio(_sock, _last):
            lio_stamp[0] += 0.02
            T_w = np.eye(4, dtype=np.float64)
            c, s = np.cos(yaw_rad_state[0]), np.sin(yaw_rad_state[0])
            T_w[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            # Note: Mid360WorldMapper maps `T_wlio_mid` via `T_torso_mid_raw`, so return `T_w @ T_torso_mid_raw`
            mapper_ref = app.Mid360WorldMapper(inverted_roll_pi=True)
            return (lio_stamp[0], T_w @ mapper_ref.T_torso_mid_raw)

        def det_stationary_world(seq, kin_s, now, _cam):
            if seq >= 12:
                yaw_rad_state[0] = np.radians(min(30.0, (seq - 11) * 5.0))
            c, s = np.cos(yaw_rad_state[0]), np.sin(yaw_rad_state[0])
            R_wt = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            z_b = (kin_s.z_floor_in_g_torso + 0.14) if kin_s is not None else -0.65
            pos_w_rel = np.array([0.80, 0.0, z_b], dtype=np.float64)
            pos_b = R_wt.T @ pos_w_rel
            return _make_det(pos_b, capture_sec=now)

        cam = _ScriptedCamera(det_stationary_world)
        plan = np.zeros((1, 36, 36), dtype=np.float32)
        plan[:, :, 29] = 0.20
        gen_obs_seen = []
        trk_obs_seen = []

        def spy_gen(obs_buf, _seed):
            gen_obs_seen.append(obs_buf["obj_pos_b"].copy())
            return plan.copy()

        keys_s = [None] * 28 + ["o"]
        with tempfile.TemporaryDirectory() as td:
            log_s = Path(td) / "session_rot_no_reacquire.npz"
            argv_s = ["deploy", "--level", "5_session", "--no_wait_ground", "--startup_ramp_sec", "0.01",
                      "--box_settle_sec", "0.04", "--move_xy", "0.90", "0.0",
                      "--damping_hold_sec", "0.01", "--log_out", str(log_s)]
            patches = _patch_session_env(cam, keys_s, spy_gen, lio_fn=rotating_lio)
            # Spy on tracker_infer_fn input (510-D: `tracker_obj_pos_b` is at `[-9:-6]`)
            meta = _make_meta()

            def spy_trk(obs_510):
                trk_obs_seen.append(np.asarray(obs_510, dtype=np.float64).reshape(-1)[-9:-6].copy())
                return np.zeros(29, dtype=np.float64)

            patches[0] = patch.object(app, "build_inference_backends", return_value=(meta, spy_trk, spy_gen, True))
            init_T = app.Mid360WorldMapper(inverted_roll_pi=True).T_torso_mid_raw.copy()
            patches[5] = patch.object(app, "wait_for_initial_lio_packet", return_value=(1.0, init_T))
            with patch.object(sys, "argv", argv_s):
                for p in patches:
                    p.start()
                try:
                    app.main()
                finally:
                    for p in reversed(patches):
                        p.stop()
            with np.load(log_s) as data:
                self.assertEqual(int(data["reacquire_events"]), 0)
            self.assertGreaterEqual(len(gen_obs_seen), 1)
            # Initial pre-rotation frame (`yaw == 0`): Generator sees ~0.80m, Tracker sees ~0.83m (+3.0cm bias)!
            gen_x0 = float(gen_obs_seen[0][0, -1, 0])
            self.assertAlmostEqual(gen_x0, 0.80, delta=0.005)
            self.assertTrue(any(abs(float(p[0]) - 0.83) < 0.008 for p in trk_obs_seen))


if __name__ == "__main__":
    unittest.main()
