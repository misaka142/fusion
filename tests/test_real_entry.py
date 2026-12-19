"""Offline regression tests. No motion SDK, ROS, camera or exported weights required."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import deploy_g1_onboard as app


class HangingTest(unittest.TestCase):
    def test_hanging_holds_default_after_ramp_without_balance_actions(self):
        meta = dict(joint_names=app.G1_29DOF_SDK_JOINT_NAMES, default_joint_pos=np.zeros(29),
                    action_scale=np.ones(29), kp=np.full(29, 20.), kd=np.ones(29),
                    soft_lower=np.full(29, -2.), soft_upper=np.full(29, 2.))
        tracker = Mock(return_value=np.full(29, 0.25))
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hold.npz"
            argv = ["deploy", "--level", "1_hanging", "--dry_run", "--startup_ramp_sec", "0.06",
                    "--max_steps", "12", "--damping_hold_sec", "0.01", "--log_out", str(log)]
            with patch.object(sys, "argv", argv), patch.object(
                app, "build_inference_backends", return_value=(meta, tracker, None, True)
            ):
                app.main()
            with np.load(log) as data:
                self.assertEqual(str(data["level"]), "1_hanging")
                self.assertTrue(data["dry_run"])
                active = data["safety_mode"] == "ACTIVE"
                self.assertTrue(active.any() and (~active).any())
                np.testing.assert_allclose(data["q_cmd"][active], 0)
                self.assertTrue((data["fsm_state"][active] == "HANGING_HOLD").all())
                self.assertFalse(str(data["fault_reason"]))
            tracker.assert_not_called()

    def test_pre_ground_hold_waits_for_enter_without_consuming_max_steps_and_o_key_estops(self):
        meta = dict(joint_names=app.G1_29DOF_SDK_JOINT_NAMES, default_joint_pos=np.zeros(29),
                    action_scale=np.ones(29), kp=np.full(29, 40.), kd=np.full(29, 2.),
                    soft_lower=np.full(29, -2.), soft_upper=np.full(29, 2.))
        tracker = Mock(return_value=np.zeros(29))

        class FakeBridge:
            def __init__(self, *_a, **_kw):
                self.fault_reason = ""
                self.write_failures = 0
                self.mode_machine = 5
                self.remote_keys = 0
                self.remote_header_bad = False
                self.cmds = []
                self.damped = 0
            def check_input(self): return 0
            def connect_lowstate(self): pass
            def activate_lowcmd(self, **_kw): pass
            def read_state(self):
                return (app.time.monotonic(), np.zeros(29), np.zeros(29), np.array([1., 0., 0., 0.]), np.zeros(3))
            def send_command(self, q, kp, kd): self.cmds.append((q.copy(), kp.copy(), kd.copy()))
            def enter_damping_and_hold(self, duration_sec=1.0):
                self.damped = 10
                return 10
            def stop(self): pass

        # 1) Pre-ground hold waits for Enter, then executes all 10 grounded steps cleanly.
        keys = iter([None, None, None, None, "\n"] + [None] * 10 + ["\n", None, "y", "\n"])

        class FakeKeys:
            def __init__(self, **_kw): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def poll_key(self): return next(keys, None)

        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "stand_handoff.npz"
            argv = ["deploy", "--level", "2_stand", "--startup_ramp_sec", "0.04",
                    "--max_steps", "10", "--damping_hold_sec", "0.02", "--log_out", str(log)]
            with patch.object(sys, "argv", argv), \
                 patch.object(app, "build_inference_backends", return_value=(meta, tracker, None, True)), \
                 patch.object(app, "UnitreeG1LowLevelBridge", FakeBridge), \
                 patch.object(app, "_TerminalKeyReader", FakeKeys):
                app.main()
            with np.load(log) as data:
                self.assertEqual(len(data["t"]), 13)
                self.assertTrue(data["support_confirmed"])
                self.assertEqual(int(data["support_wait_ticks"]), 3)
                self.assertTrue((data["safety_mode"][-3:] == "ACTIVE").all())
                self.assertEqual(str(data["fault_reason"]), "")
                self.assertEqual(int(data["damping_writes"]), 10)

        # 2) Pressing 'o' during support wait immediately triggers operator_estop_key + damping hold.
        o_keys = iter([None] * 21 + ["o"])

        class FakeOKeys:
            def __init__(self, **_kw): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def poll_key(self): return next(o_keys, None)

        with tempfile.TemporaryDirectory() as td:
            log2 = Path(td) / "stand_estop.npz"
            argv2 = ["deploy", "--level", "2_stand", "--no_wait_ground", "--startup_ramp_sec", "0.02",
                     "--max_steps", "20", "--damping_hold_sec", "0.02", "--log_out", str(log2)]
            with patch.object(sys, "argv", argv2), \
                 patch.object(app, "build_inference_backends", return_value=(meta, tracker, None, True)), \
                 patch.object(app, "UnitreeG1LowLevelBridge", FakeBridge), \
                 patch.object(app, "_TerminalKeyReader", FakeOKeys):
                with self.assertRaisesRegex(RuntimeError, "operator_estop_key"):
                    app.main()
            with np.load(log2) as data:
                self.assertEqual(str(data["fault_reason"]), "operator_estop_key")
                self.assertEqual(int(data["damping_writes"]), 10)

    def test_signal_interrupt_runs_damping_hold_and_logs(self):
        meta = dict(joint_names=app.G1_29DOF_SDK_JOINT_NAMES, default_joint_pos=np.zeros(29),
                    action_scale=np.ones(29), kp=np.full(29, 20.), kd=np.ones(29),
                    soft_lower=np.full(29, -2.), soft_upper=np.full(29, 2.))
        tracker = Mock(return_value=np.zeros(29))
        calls = {"n": 0}
        orig_sleep = app.time.sleep

        def fake_sleep(dt):
            calls["n"] += 1
            if calls["n"] == 2:
                raise app._SignalInterrupt("signal_sigterm")
            orig_sleep(min(dt, 0.002))

        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "sigterm.npz"
            argv = ["deploy", "--level", "1_hanging", "--dry_run", "--startup_ramp_sec", "0.04",
                    "--max_steps", "20", "--damping_hold_sec", "0.01", "--log_out", str(log)]
            with patch.object(sys, "argv", argv), \
                 patch.object(app, "build_inference_backends", return_value=(meta, tracker, None, True)), \
                 patch.object(app.time, "sleep", side_effect=fake_sleep):
                with self.assertRaisesRegex(RuntimeError, "signal_sigterm"):
                    app.main()
            with np.load(log) as data:
                self.assertEqual(str(data["fault_reason"]), "signal_sigterm")
                self.assertGreater(int(data["damping_writes"]), 0)


class EntryTests(unittest.TestCase):
    def test_readonly_results_are_saved(self):
        from scripts.sim2real import real_test as rt
        import json
        with tempfile.TemporaryDirectory() as td, patch("socket.if_nametoindex", return_value=1), \
                patch.object(app, "main", return_value={"tilt_error_deg": 0.3}), \
                patch.dict("os.environ", {"ROS_DOMAIN_ID": "0"}):
            rt.run_controller(rt.parse(["ground", "--net_if", "eth0"]), Path(td))
            report = Path(td) / "summary.json"
            self.assertTrue(report.is_file())
            self.assertEqual(json.loads(report.read_text())["tilt_error_deg"], 0.3)

    def test_localization_stops_its_children_on_bridge_failure(self):
        from scripts.sim2real import real_localization as loc
        node = Mock()
        node.count_publishers.side_effect = [0, 0, 0, 1, 1, 1, 1]
        ros = Mock()
        ros.create_node.return_value = node
        processes = [Mock(), Mock(), Mock()]
        for proc in processes:
            proc.poll.return_value = None
        processes[-1].poll.return_value = 1
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"ROS_DOMAIN_ID": "42"}), \
                patch.dict(sys.modules, {"rclpy": ros}), patch.object(loc.socket, "socket"), \
                patch.object(loc, "check_sensors"), patch.object(loc, "stop_group") as stop, \
                patch.object(loc.time, "sleep"), patch.object(loc, "signal"), \
                patch.object(loc.subprocess, "run"), patch.object(loc.subprocess, "Popen", side_effect=processes):
            with self.assertRaisesRegex(RuntimeError, "bridge exited"):
                loc.launch("imu", Path(td))
            self.assertEqual([c.args[0] for c in stop.call_args_list], processes[::-1])

    def test_offline_check_rejects_non_orin(self):
        from scripts.sim2real import orin_check
        with patch("platform.machine", return_value="x86_64"), tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(SystemExit, "aarch64"):
                orin_check.check(Path(td))

    def test_bad_or_delayed_odometry_is_rejected(self):
        from scripts.sim2real.real_localization import packet_report
        stamps = np.arange(1, 101) * .1
        self.assertEqual(packet_report(stamps, stamps)["packets"], 100)
        for bad in (np.zeros(100), stamps * 6, stamps[::-1], np.full(100, np.nan)):
            with self.assertRaises(ValueError):
                packet_report(stamps, bad)
        with self.assertRaises(ValueError):
            packet_report(stamps * 6, stamps)

    def test_motion_rejected_before_check(self):
        from scripts.sim2real import real_test as rt
        with tempfile.TemporaryDirectory() as td, patch.object(rt, "LOGS", Path(td)), \
                patch.dict("os.environ", {"ROS_DOMAIN_ID": "0"}), \
                patch("socket.if_nametoindex", return_value=1), patch.object(app, "main") as run:
            with self.assertRaisesRegex(SystemExit, "check"):
                rt.run_controller(rt.parse(["stand", "--net_if", "eth0"]), Path(td))
            run.assert_not_called()

    def test_release_requires_separate_exact_phrase(self):
        from scripts.sim2real import real_test as rt
        args = rt.parse(["stand", "--net_if", "eth0", "--release_motion_switcher"])
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="START stand"):
            with self.assertRaises(SystemExit):
                rt.confirm(args)

    def test_vision_is_always_read_only(self):
        from scripts.sim2real import real_test as rt
        args = rt.parse(["vision", "--net_if", "enp3s0", "--pickup_xy", "0.55", "0"])
        cmd = rt.controller(args, Path("test.npz"))
        self.assertIn("--check_box", cmd)
        self.assertIn("--yoloe", cmd)
        self.assertNotIn("--level", cmd)
        self.assertNotIn("--release_motion_switcher", cmd)
        self.assertIn("enp3s0", cmd)
        self.assertIn("--pickup_xy", cmd)

    def test_safe_defaults_and_rejected_arguments(self):
        from scripts.sim2real import real_test as rt
        with patch("sys.stderr"), patch("sys.stdout"):
            for argv in ([], ["bogus"], ["vision", "--release_motion_switcher"],
                         ["carry"], ["carry", "nan", "0", ".14"], ["hanging", "--level", "4_autonomous"],
                         ["localization", "--odom_frame", "unknown"], ["stand", "--pickup_xy", "1", "0"]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    rt.parse(argv)

    def test_carry_keeps_destination_separate(self):
        from scripts.sim2real import real_test as rt
        args = rt.parse(["carry", "1.15", "0", "0.14", "--pickup_xy", "0.55", "0", "--net_if", "eth0"])
        cmd = rt.controller(args, Path("test.npz"))
        self.assertEqual(cmd[cmd.index("--level") + 1], "4_autonomous")
        self.assertNotIn("--release_motion_switcher", cmd)
        self.assertIn("--yoloe", cmd)
        for option, values in [("--target_pos_w", [1.15, 0, .14]), ("--pickup_xy", [.55, 0])]:
            i = cmd.index(option) + 1
            self.assertEqual([float(x) for x in cmd[i:i+len(values)]], values)

    def test_noninteractive_motion_is_refused(self):
        from scripts.sim2real import real_test as rt
        with patch("sys.stdin.isatty", return_value=False), patch("builtins.input", return_value="START stand"):
            with self.assertRaises(SystemExit):
                rt.confirm(rt.parse(["stand", "--net_if", "eth0"]))

    def test_second_control_process_is_rejected(self):
        from scripts.sim2real import real_test as rt
        with patch.object(sys, "argv", ["program", "stand", "--net_if", "eth0"]), \
                patch.object(sys, "platform", "linux"), patch.object(rt.socket, "AF_UNIX", 1, create=True), \
                patch.object(rt.socket, "socket") as sock, patch.object(rt, "run_controller") as run, \
                tempfile.TemporaryDirectory() as td, patch.object(rt, "LOGS", Path(td)):
            sock.return_value.__enter__.return_value.bind.side_effect = OSError("busy")
            with self.assertRaisesRegex(SystemExit, "exclusive"):
                rt.main()
            run.assert_not_called()

    def test_terminal_ignores_batched_confirmation_and_prioritizes_stop(self):
        reader = app._TerminalKeyReader()
        reader._fd = 1
        with patch.object(app.select, "select", return_value=([1], [], [])), \
             patch.object(app.os, "read", side_effect=[b"y\n", b"yo\n", b""]):
            self.assertEqual(reader.poll_key(), "invalid")
            self.assertEqual(reader.poll_key(), "o")
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                reader.poll_key()

    def test_readonly_remote_requires_transition(self):
        from scripts.sim2real import real_test as rt
        with patch.object(rt.socket, "if_nametoindex"), patch.object(app, "UnitreeG1LowLevelBridge") as factory:
            bridge = factory.return_value
            bridge.check_input.side_effect = [0, 0, 1, 0]
            self.assertTrue(rt.check_remote("mock")["released"])
            bridge.activate_lowcmd.assert_not_called()
            bridge.stop.assert_called_once()

    def test_no_missing_or_false_pass_for_failed_control(self):
        from scripts.sim2real import real_test as rt
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.npz"
            np.savez(path, t=[0., .02], q_cmd=np.zeros((2, 29)), safety_mode=["STARTUP_RAMP", "ACTIVE"],
                     fault_reason="", damping_writes=10, write_failures=0, task_latched=False,
                     loop_dt_ms=[3, 3], planner_worker_ms=[], planner_delivery_ms=[])
            self.assertFalse(rt.summary(path, "carry")["passed"])
            self.assertFalse(rt.summary(path, "stand")["passed"])

    def test_summary_rejects_handoff_jump_slow_compute_and_truncated_runs(self):
        from scripts.sim2real import real_test as rt
        with tempfile.TemporaryDirectory() as td:
            # 1) 30-deg handoff jump + 7.12 ms compute P99 -> must fail!
            bad_jump = Path(td) / "jump.npz"
            q = np.zeros((3, 29))
            q[1:, 0] = np.radians(30.0)
            np.savez(bad_jump, level="1_hanging", dry_run=True, t=[0., .02, .04],
                     safety_mode=["STARTUP_RAMP", "ACTIVE", "ACTIVE"],
                     fsm_state=["STARTUP_RAMP", "HANGING_HOLD", "HANGING_HOLD"],
                     q_cmd=q, fault_reason="", task_latched=False, write_failures=0,
                     damping_writes=1, planner_worker_ms=[], loop_dt_ms=[7.12, 7.12, 7.12])
            self.assertFalse(rt.summary(bad_jump, "dry-hanging")["passed"])

            # 2) Truncated run with expected_steps=500 but only 10 ticks -> must fail!
            short = Path(td) / "short.npz"
            np.savez(short, level="2_stand", dry_run=False, expected_steps=500,
                     t=np.arange(10) * 0.02, q_cmd=np.zeros((10, 29)),
                     safety_mode=["STARTUP_RAMP"] * 5 + ["ACTIVE"] * 5,
                     fault_reason="", task_latched=False, write_failures=0,
                     damping_writes=10, planner_worker_ms=[], loop_dt_ms=np.full(10, 2.0))
            self.assertFalse(rt.summary(short, "stand")["passed"])

    def test_yoloe_prefers_compiled_trt_engine_when_present(self):
        from scripts.sim2real import real_test as rt
        with tempfile.TemporaryDirectory() as td:
            onnx_p = Path(td) / "yoloe-11s-seg.onnx"
            eng_p = Path(td) / "yoloe-11s-seg_trt85_fp16.engine"
            onnx_p.write_bytes(b"onnx")
            with patch.object(rt, "YOLO", onnx_p), patch.object(rt, "YOLO_ENGINE", eng_p):
                self.assertEqual(rt.resolve_yolo_model(), onnx_p)
                eng_p.write_bytes(b"trt85_engine")
                self.assertEqual(rt.resolve_yolo_model(), eng_p)

    def test_moving_a_log_does_not_turn_incomplete_carry_into_a_pass(self):
        from scripts.sim2real import real_test as rt
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moved.npz"
            np.savez(path, t=[0., .02], q_cmd=np.zeros((2, 29)), safety_mode=["STARTUP_RAMP", "ACTIVE"],
                     fault_reason="", damping_writes=10, write_failures=0, task_latched=False,
                     loop_dt_ms=[3, 3], planner_worker_ms=[], level="4_autonomous", dry_run=False)
            self.assertFalse(rt.summary(path, "stand")["passed"])

    def test_changed_board_check_stops_before_confirmation(self):
        from scripts.sim2real import real_test as rt
        with tempfile.TemporaryDirectory() as td, patch.object(rt, "LOGS", Path(td)), \
                patch.dict("os.environ", {"ROS_DOMAIN_ID": "0"}), patch("socket.if_nametoindex"), \
                patch.object(rt, "fingerprint", return_value="changed"), patch.object(rt, "confirm") as ask, \
                patch.object(app, "main") as run:
            (Path(td) / "orin_pass.json").write_text('{"fingerprint":"old"}')
            with self.assertRaisesRegex(SystemExit, "check"):
                rt.run_controller(rt.parse(["hanging", "--net_if", "eth0"]), Path(td))
            ask.assert_not_called()
            run.assert_not_called()

    def test_ros_noetic_env_rejected_in_control_and_guided_in_localization(self):
        from scripts.sim2real import real_test as rt
        from scripts.sim2real import real_localization as loc
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"ROS_DOMAIN_ID": "0", "ROS_DISTRO": "noetic"}):
            with self.assertRaisesRegex(SystemExit, "ROS environment"):
                rt.run_controller(rt.parse(["ground", "--net_if", "eth0"]), Path(td))
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"ROS_DOMAIN_ID": "42", "ROS_DISTRO": "noetic"}):
            with self.assertRaisesRegex(RuntimeError, "ROS 1 Noetic"):
                loc.launch("imu", Path(td))


if __name__ == "__main__":
    unittest.main()
