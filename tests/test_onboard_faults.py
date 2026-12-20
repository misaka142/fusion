"""Offline regression tests. No robot, camera, model files or network required."""

from __future__ import annotations

import sys
import unittest
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier, Event
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import deploy_g1_onboard as app
from scripts.sim2real import fastlio_udp_bridge as lio
from scripts.sim2real.kinematics_np import (
    G1_ISAACLAB_BFS_JOINT_NAMES,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
)

Q = np.zeros(29)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
G = np.array([0.0, 0.0, -1.0])


class ControlFaults(unittest.TestCase):
    def guard(self, **overrides):
        guard = app.SafetyGuard(
            app.SafetyConfig(startup_ramp_sec=0),
            default_q_sdk=Q,
            kp_sdk=Q + 40,
            kd_sdk=Q + 2,
            soft_lower_sdk=Q - 1,
            soft_upper_sdk=Q + 1,
        )
        args = dict(
            now_sec=1.0,
            last_lowstate_sec=1.0,
            q_measured_sdk=Q,
            qd_measured_sdk=Q,
            proj_grav_pelvis=G,
            pelvis_height_fk_m=0.75,
            q_policy_target_sdk=Q,
        )
        return guard.filter_command(**{**args, **overrides})

    def test_nonfinite_input_finite_damping(self):
        for field, value in [
            ("qd_measured_sdk", Q + np.nan),
            ("proj_grav_pelvis", G + np.nan),
            ("pelvis_height_fk_m", np.nan),
            ("q_measured_sdk", Q + np.nan),
            ("last_lowstate_sec", np.nan),
        ]:
            with self.subTest(field=field):
                c = self.guard(**{field: value})
                self.assertEqual(c.mode, "DAMPING_FAULT")
                self.assertTrue(np.isfinite(c.q_cmd_sdk).all())
                self.assertFalse(c.kp_cmd_sdk.any())

    def test_hanging_only_skips_height(self):
        g = np.array([0.0, -np.sin(np.radians(50)), -np.cos(np.radians(50))])
        self.assertEqual(
            self.guard(allow_ground_checks=False, proj_grav_pelvis=g).mode,
            "DAMPING_FAULT",
        )
        self.assertEqual(
            self.guard(allow_ground_checks=False, pelvis_height_fk_m=0.1).mode, "ACTIVE"
        )

    def test_motion_switcher_must_confirm_idle(self):
        for reply, release in [
            ((1, None), 0),
            ((0, {}), 0),
            ((0, {"name": "busy"}), 1),
            ((0, {"name": "busy"}), 0),
        ]:
            m = Mock()
            m.CheckMode.return_value = reply
            m.ReleaseMode.return_value = (release, None)
            with self.assertRaises(RuntimeError):
                app.require_idle_controller(m, True)
        m.CheckMode.side_effect = [(0, {"name": "busy"}), (0, {"name": ""})]
        app.require_idle_controller(m, True)

    def test_stall_latches_even_when_control_resumes(self):
        bridge = app.UnitreeG1LowLevelBridge(dry_run=True)
        bridge.send_command(Q, Q + 40, Q + 2)
        bridge._last_cmd_refresh_sec -= 0.1
        bridge._write_lowcmd_once()
        bridge.send_command(Q, Q + 40, Q + 2)
        self.assertFalse(bridge.last_tx_kp_sdk.any())

    def test_failed_writes_are_not_counted(self):
        b = app.UnitreeG1LowLevelBridge()
        b._lowcmd_active = True
        b._sdk_pub = Mock()
        b._sdk_pub.Write.return_value = False
        b._sdk_cmd = SimpleNamespace(motor_cmd=[SimpleNamespace() for _ in range(29)])
        b._crc_fn = lambda _: 0
        self.assertEqual(b.enter_damping_and_hold(0.008), 0)
        self.assertTrue(b.fault_reason)

    def test_truncated_joint_feedback(self):
        with self.assertRaises(ValueError):
            app.validate_lowstate(Q[:-1], Q, IDENTITY, G)

    def test_invalid_imu_before_normalizing(self):
        for quat in (Q[:4], Q[:4] + np.nan):
            with self.assertRaises(ValueError):
                app.validate_lowstate(Q, Q, quat, Q[:3])

    def test_publisher_failure_never_releases_native_controller(self):
        calls = []

        class Switch:
            def SetTimeout(self, _): pass
            def Init(self): pass
            def CheckMode(self): return (0, {"name": "ai"})
            def ReleaseMode(self):
                calls.append("released")
                return (0, None)

        class BadPublisher:
            def __init__(self, *_): pass
            def Init(self):
                calls.append("pub_init_failed")
                raise RuntimeError("dds_pub_error")

        imports = {
            "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": SimpleNamespace(MotionSwitcherClient=Switch),
            "unitree_sdk2py.core.channel": SimpleNamespace(ChannelPublisher=BadPublisher),
            "unitree_sdk2py.idl.default": SimpleNamespace(unitree_hg_msg_dds__LowCmd_=lambda: SimpleNamespace(mode_pr=0)),
            "unitree_sdk2py.idl.unitree_hg.msg.dds_": SimpleNamespace(LowCmd_=object),
            "unitree_sdk2py.utils.crc": SimpleNamespace(CRC=lambda: SimpleNamespace(Crc=lambda _: 0)),
        }
        with patch.dict(sys.modules, imports):
            bridge = app.UnitreeG1LowLevelBridge(network_interface="MOCK")
            bridge._lowstate_connected = True
            with self.assertRaisesRegex(RuntimeError, "dds_pub_error"):
                bridge.activate_lowcmd(release_motion_switcher=True)
            self.assertEqual(calls, ["pub_init_failed"])
            self.assertFalse(bridge._lowcmd_active)

    def test_post_release_failure_still_allows_damping_hold(self):
        calls = []

        class StuckSwitch:
            def SetTimeout(self, _): pass
            def Init(self): pass
            def CheckMode(self): return (0, {"name": "ai"})
            def ReleaseMode(self):
                calls.append("released")
                return (0, None)

        class GoodPublisher:
            def __init__(self, *_): pass
            def Init(self): calls.append("pub_ready")
            def Write(self, _): return True

        def fake_cmd():
            return SimpleNamespace(mode_pr=0, mode_machine=0, crc=0,
                                   motor_cmd=[SimpleNamespace() for _ in range(29)])

        imports = {
            "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": SimpleNamespace(MotionSwitcherClient=StuckSwitch),
            "unitree_sdk2py.core.channel": SimpleNamespace(ChannelPublisher=GoodPublisher),
            "unitree_sdk2py.idl.default": SimpleNamespace(unitree_hg_msg_dds__LowCmd_=fake_cmd),
            "unitree_sdk2py.idl.unitree_hg.msg.dds_": SimpleNamespace(LowCmd_=object),
            "unitree_sdk2py.utils.crc": SimpleNamespace(CRC=lambda: SimpleNamespace(Crc=lambda _: 0)),
        }
        with patch.dict(sys.modules, imports), patch.object(app.time, "sleep"):
            bridge = app.UnitreeG1LowLevelBridge(network_interface="MOCK")
            bridge._lowstate_connected = True
            bridge._on_raw_lowstate(self._make_fake_lowstate(remote=[0x55, 0x51] + [0]*38))
            with self.assertRaisesRegex(RuntimeError, "still active after release"):
                bridge.activate_lowcmd(release_motion_switcher=True)
            self.assertEqual(calls, ["pub_ready", "released"])
            self.assertTrue(bridge._lowcmd_active)
            self.assertGreater(bridge.enter_damping_and_hold(0.01), 0)

    def _make_fake_lowstate(
        self,
        *,
        tick=100,
        mode_machine=5,
        mode_pr=0,
        motorstate=0,
        fault_joint=None,
        remote=None,
        crc=12345,
    ):
        motors = [
            SimpleNamespace(
                q=0.0,
                dq=0.0,
                motorstate=(motorstate if fault_joint is None or i == fault_joint else 0),
            )
            for i in range(35)
        ]
        imu = SimpleNamespace(quaternion=[1.0, 0.0, 0.0, 0.0], gyroscope=[0.0, 0.0, 0.0])
        wr = [0] * 40 if remote is None else list(remote)
        return SimpleNamespace(
            tick=tick,
            mode_machine=mode_machine,
            mode_pr=mode_pr,
            motor_state=motors,
            imu_state=imu,
            wireless_remote=wr,
            crc=crc,
        )

    def _armed_bridge(self):
        b = app.UnitreeG1LowLevelBridge(dry_run=False)
        b._sdk_cmd = SimpleNamespace(motor_cmd=[SimpleNamespace() for _ in range(29)])
        b._sdk_pub = Mock()
        b._sdk_pub.Write.return_value = True
        b._crc_fn = lambda _: 0
        b._lowstate_crc_fn = Mock(return_value=12345)
        remote = [0x55, 0x51] + [0] * 38
        b._on_raw_lowstate(self._make_fake_lowstate(remote=remote), now=1.0)
        self.assertTrue(b._ingest_latest_msg())
        with patch.object(app.time, "monotonic", return_value=1.0):
            b.send_command(Q, Q + 40, Q + 2)
        self.assertTrue((b.last_tx_kp_sdk > 0).all())
        return b, remote

    def test_tx_refreshes_validated_state_during_control_stall(self):
        b, remote = self._armed_bridge()
        for ms in range(1, 31):
            b._on_raw_lowstate(self._make_fake_lowstate(tick=100 + ms, remote=remote),
                               now=1.0 + ms / 1000)
        with patch.object(app.time, "monotonic", return_value=1.030):
            b._write_lowcmd_once()
        self.assertEqual(b._lowstate_crc_fn.call_count, 2)
        self.assertEqual(b._last_rx_tick, 130)
        self.assertEqual(b._last_rx_sec, 1.030)
        for now in (1.045, 1.051):
            with patch.object(app.time, "monotonic", return_value=now):
                b._write_lowcmd_once()
            if now < 1.050:
                self.assertFalse(b.fault_reason)
                self.assertTrue((b.last_tx_kp_sdk > 0).all())
        self.assertEqual(b.fault_reason, "command_watchdog")
        self.assertFalse(b.last_tx_kp_sdk.any())

    def test_tx_expires_on_silence_or_replayed_tick(self):
        for replay in (False, True):
            with self.subTest(replay=replay):
                b, remote = self._armed_bridge()
                for now in (1.030, 1.041):
                    if replay:
                        b._on_raw_lowstate(self._make_fake_lowstate(remote=remote), now=now)
                    with patch.object(app.time, "monotonic", return_value=now):
                        b._write_lowcmd_once()
                self.assertEqual(b._last_rx_sec, 1.0)
                self.assertEqual(b.stale_tick_count, 2 if replay else 0)
                self.assertEqual(b.fault_reason, "lowstate_expired")
                self.assertTrue(b._damping_latched)
                self.assertFalse(b.last_tx_kp_sdk.any())
                self.assertTrue((b.last_tx_kd_sdk > 0).all())

    def test_concurrent_ingest_validates_each_sequence_once(self):
        b = app.UnitreeG1LowLevelBridge(dry_run=False)
        b._on_raw_lowstate(self._make_fake_lowstate(), now=1.0)
        start = Barrier(2)
        duplicate = Event()

        def crc(msg):
            # Give a competing reader time to enter CRC if ingestion is unlocked.
            if b._lowstate_crc_fn.call_count > 1:
                duplicate.set()
            duplicate.wait(0.05)
            return msg.crc

        def consume():
            start.wait(timeout=2)
            return b._ingest_latest_msg()

        b._lowstate_crc_fn = Mock(side_effect=crc)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(consume) for _ in range(2)]
            self.assertEqual(sum(f.result(timeout=2) for f in results), 1)
        self.assertEqual(b._lowstate_crc_fn.call_count, 1)
        self.assertEqual(b.stale_tick_count, 0)

    def test_lowstate_crc_error_rejects_and_latches_after_three_consecutive(self):
        b = app.UnitreeG1LowLevelBridge(dry_run=False, max_consecutive_crc_errors=3)
        b._lowstate_crc_fn = lambda m: 12345
        good = self._make_fake_lowstate(tick=10, crc=12345)
        b._on_raw_lowstate(good, now=1.0)
        self.assertTrue(b._ingest_latest_msg())
        self.assertEqual(b._last_rx_sec, 1.0)

        # Two consecutive bad CRCs are rejected without updating _last_rx_sec, then a good one resets the counter.
        for idx in range(2):
            b._on_raw_lowstate(self._make_fake_lowstate(tick=11 + idx, crc=99999), now=1.1 + idx * 0.01)
            self.assertFalse(b._ingest_latest_msg())
            self.assertEqual(b._last_rx_sec, 1.0)
            self.assertFalse(b.fault_reason)
        b._on_raw_lowstate(self._make_fake_lowstate(tick=15, crc=12345), now=1.2)
        self.assertTrue(b._ingest_latest_msg())
        self.assertEqual(b._last_rx_sec, 1.2)

        # Three consecutive bad CRCs latch `lowstate_crc_error` into damping.
        for idx in range(3):
            b._on_raw_lowstate(self._make_fake_lowstate(tick=16 + idx, crc=0), now=1.3 + idx * 0.01)
            self.assertFalse(b._ingest_latest_msg())
        self.assertEqual(b.fault_reason, "lowstate_crc_error")
        self.assertTrue(b._damping_latched)

    def test_lowstate_stale_tick_does_not_refresh_freshness_and_wraparound_passes(self):
        b = app.UnitreeG1LowLevelBridge(dry_run=False)
        b._lowstate_crc_fn = lambda m: m.crc
        b._on_raw_lowstate(self._make_fake_lowstate(tick=0xFFFFFFFE), now=2.0)
        self.assertTrue(b._ingest_latest_msg())
        self.assertEqual(b._last_rx_sec, 2.0)
        # Replayed same tick must NOT refresh _last_rx_sec.
        b._on_raw_lowstate(self._make_fake_lowstate(tick=0xFFFFFFFE), now=2.5)
        self.assertFalse(b._ingest_latest_msg())
        self.assertEqual(b._last_rx_sec, 2.0)
        self.assertEqual(b.stale_tick_count, 1)
        # 32-bit wraparound (+3 ms) is accepted as strictly advancing.
        b._on_raw_lowstate(self._make_fake_lowstate(tick=1), now=2.6)
        self.assertTrue(b._ingest_latest_msg())
        self.assertEqual(b._last_rx_sec, 2.6)

    def test_lowstate_motor_fault_and_mode_mismatch_latch(self):
        for kwargs, expected in [
            (dict(motorstate=0x40000000, fault_joint=3), "motor_fault(j3=0x40000000)"),
            (dict(mode_machine=4), "unexpected_mode_machine(4)"),
            (dict(mode_pr=1), "unexpected_mode_pr(1)"),
        ]:
            with self.subTest(expected=expected):
                b = app.UnitreeG1LowLevelBridge(dry_run=False)
                b._lowstate_crc_fn = lambda m: m.crc
                b._on_raw_lowstate(self._make_fake_lowstate(tick=1, **kwargs), now=1.0)
                self.assertFalse(b._ingest_latest_msg())
                self.assertEqual(b.fault_reason, expected)
                self.assertTrue(b._damping_latched)

    def test_wireless_remote_l2_b_latches_damping_in_callback(self):
        b = app.UnitreeG1LowLevelBridge(dry_run=False)
        # No remote is distinct from a verified idle frame.
        self.assertEqual(app.decode_wireless_remote_keys([0] * 40), (False, 0))
        # Malformed non-zero header flags header error.
        b._on_raw_lowstate(self._make_fake_lowstate(remote=[0x12, 0x34] + [0] * 38), now=1.0)
        self.assertTrue(b.remote_header_bad)
        self.assertFalse(b.fault_reason)
        # Valid 0x55 0x51 frame with L2+B (0x0220 -> lo=0x20, hi=0x02) immediately latches damping!
        l2_b = [0x55, 0x51, 0x20, 0x02] + [0] * 36
        self.assertEqual(app.decode_wireless_remote_keys(l2_b), (True, app.REMOTE_MASK_L2_B))
        b._on_raw_lowstate(self._make_fake_lowstate(remote=l2_b), now=1.01)
        self.assertFalse(b.remote_header_bad)
        self.assertEqual(b.remote_keys, app.REMOTE_MASK_L2_B)
        self.assertEqual(b.fault_reason, "remote_estop_l2_b")
        self.assertTrue(b._damping_latched)

    def test_damping_kd_floor_independent_of_hanging_gain_scale(self):
        kd_nom = np.full(29, 0.9)
        guard = app.SafetyGuard(
            app.SafetyConfig(startup_ramp_sec=0),
            default_q_sdk=Q,
            kp_sdk=Q + 40,
            kd_sdk=kd_nom,
            soft_lower_sdk=Q - 1,
            soft_upper_sdk=Q + 1,
            gain_scale=0.20,
        )
        guard.trigger_estop("test_estop")
        cmd = guard.filter_command(
            now_sec=1.0, last_lowstate_sec=1.0, q_measured_sdk=Q, qd_measured_sdk=Q,
            proj_grav_pelvis=G, pelvis_height_fk_m=0.75, q_policy_target_sdk=Q,
            allow_ground_checks=False,
        )
        self.assertEqual(cmd.mode, "DAMPING_FAULT")
        self.assertTrue(np.all(cmd.kp_cmd_sdk == 0.0))
        self.assertTrue(np.all(cmd.kd_cmd_sdk[:15] >= 6.0))
        self.assertTrue(np.all(cmd.kd_cmd_sdk[15:19] >= 3.0))
        self.assertTrue(np.all(cmd.kd_cmd_sdk[19:22] >= 1.5))
        self.assertTrue(np.all(cmd.kd_cmd_sdk[22:26] >= 3.0))
        self.assertTrue(np.all(cmd.kd_cmd_sdk[26:29] >= 1.5))

        bridge = app.UnitreeG1LowLevelBridge(dry_run=True, kd_nominal_sdk=kd_nom * 0.20, damping_kd_sdk=guard.damping_kd_sdk)
        bridge._lowcmd_active = True
        self.assertGreater(bridge.enter_damping_and_hold(0.008), 0)
        np.testing.assert_allclose(bridge.last_tx_kd_sdk, guard.damping_kd_sdk)

    def test_remote_required_and_dropout_latched(self):
        b = app.UnitreeG1LowLevelBridge()
        for tick, remote, reason in [(1, [0]*40, "remote_invalid"),
                                     (2, [0x55, 0x51, 1] + [0]*37, "remote_pressed")]:
            b._on_raw_lowstate(self._make_fake_lowstate(tick=tick, remote=remote))
            with self.assertRaisesRegex(RuntimeError, reason):
                b.check_input()
        idle = [0x55, 0x51] + [0]*38
        b._on_raw_lowstate(self._make_fake_lowstate(tick=3, remote=idle))
        self.assertEqual(b.check_input(), 0)
        b._cmd_armed = True
        b._on_raw_lowstate(self._make_fake_lowstate(tick=4))
        b._on_raw_lowstate(self._make_fake_lowstate(tick=5, remote=idle))
        self.assertTrue(b._damping_latched)
        self.assertEqual(b.fault_reason, "remote_invalid")

    def test_activate_lowcmd_refreshes_after_switch(self):
        writes = []

        class Switch:
            def SetTimeout(self, _): pass
            def Init(self): pass
            def CheckMode(self):
                if fresh:
                    msg = make_state(tick=101, remote=idle)
                    msg.motor_state[0].q = 0.25
                    bridge._on_raw_lowstate(msg)
                return (0, {"name": ""})

        class Pub:
            def __init__(self, *_): pass
            def Init(self): pass
            def Write(self, cmd):
                writes.append((cmd.motor_cmd[0].kp, cmd.motor_cmd[0].q))
                return True

        def fake_cmd():
            return SimpleNamespace(mode_pr=0, mode_machine=0, crc=0,
                                   motor_cmd=[SimpleNamespace() for _ in range(29)])

        imports = {
            "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": SimpleNamespace(MotionSwitcherClient=Switch),
            "unitree_sdk2py.core.channel": SimpleNamespace(ChannelPublisher=Pub),
            "unitree_sdk2py.idl.default": SimpleNamespace(unitree_hg_msg_dds__LowCmd_=fake_cmd),
            "unitree_sdk2py.idl.unitree_hg.msg.dds_": SimpleNamespace(LowCmd_=object),
            "unitree_sdk2py.utils.crc": SimpleNamespace(CRC=lambda: SimpleNamespace(Crc=lambda _: 0)),
        }
        with patch.dict(sys.modules, imports):
            bridge = app.UnitreeG1LowLevelBridge(network_interface="MOCK")
            bridge._lowstate_connected = True
            make_state = self._make_fake_lowstate
            idle = [0x55, 0x51] + [0]*38
            fresh = False
            bridge._on_raw_lowstate(make_state(remote=idle))
            with self.assertRaisesRegex(RuntimeError, "no_fresh_lowstate_after_handoff"):
                bridge.activate_lowcmd(initial_hold_kp_sdk=np.ones(29))
            self.assertFalse(writes)
            fresh = True
            bridge = app.UnitreeG1LowLevelBridge(network_interface="MOCK")
            bridge._lowstate_connected = True
            bridge._on_raw_lowstate(make_state(remote=idle))
            try:
                bridge.activate_lowcmd(
                    release_motion_switcher=False,
                    initial_hold_kp_sdk=np.full(29, 30.0),
                    initial_hold_kd_sdk=np.full(29, 4.0),
                )
                self.assertTrue(bridge._cmd_armed)
                self.assertGreaterEqual(len(writes), 1)
                self.assertEqual(writes[0], (30.0, 0.25))
            finally:
                bridge.stop()


class InferenceFaults(unittest.TestCase):
    def test_cuda_context_released_on_error(self):
        from scripts.sim2real.generator_numpy_runtime import TensorRT85EngineWrapper

        engine = TensorRT85EngineWrapper.__new__(TensorRT85EngineWrapper)
        engine.cuda_context = Mock()
        engine._cuda = Mock()
        engine.context = Mock()
        engine.context.execute_async_v2.return_value = False
        engine.bindings = []
        engine.stream = Mock()
        engine.output_names = []
        with self.assertRaises(RuntimeError):
            engine.run({})
        engine.cuda_context.push.assert_called_once()
        engine.cuda_context.pop.assert_called_once()


class SensorFaults(unittest.TestCase):
    def setUp(self):
        self.kin = app.G1NumpyKinematics().compute_state(Q, pelvis_quat_wxyz=IDENTITY)
        self.det = app.BoxDetectionResult(
            True,
            np.array([0.6, 0.0, self.kin.z_floor_in_g_torso + 0.14]),
            IDENTITY,
            np.eye(3)[:, :2].flatten(),
            0.95,
            120,
            "top_rect",
        )

    def observe_heading(self, fsm, degrees, *, new=True, contact=1.0, heading=0.0):
        T = np.eye(4)
        T[:3, :3] = rpy_to_rotmat_np(0, 0, np.radians(heading)) @ self.kin.R_g_torso
        R = T[:3, :3].T @ rpy_to_rotmat_np(0, 0, np.radians(degrees))
        self.det.obj_quat_b = rotmat_to_quat_np(R)
        self.det.obj_ori_6d = R[:, :2].flatten()
        self.det.R_g_torso_at_capture = self.kin.R_g_torso
        out = fsm.update(
            vision_det=self.det, has_new_vision_frame=new, kin=self.kin,
            contact_intent=contact, T_W_torso=T,
        )
        def world_yaw(q):
            R_wb = T[:3, :3] @ quat_to_rotmat_np(q)
            return np.degrees(np.arctan2(R_wb[1, 0], R_wb[0, 0]))
        return world_yaw(out.tracker_obj_quat_b), world_yaw(out.gen_obj_quat_b)

    def test_grasp_occlusion_cannot_rotate_box_by_quarter_turn(self):
        # Rounded 25 Hz depth headings from the two failed first lifts.
        for headings in ([1, 33, 40, 40, 47, 41, 49, 91, 88, 89],
                         [1, 33, 36, 35, 41, 42, 49, 48, 90, 87]):
            with self.subTest(headings=headings):
                fsm = app.BoxPoseFusionFSM()
                readings = []
                for angle in headings:
                    readings.append(self.observe_heading(fsm, angle))
                    readings.append(self.observe_heading(fsm, angle, new=False))
                self.assertLess(np.max(np.abs(readings)), 10)
                self.assertEqual(fsm.state, "VISION_TRACK")

    def test_rejected_yaw_tracks_torso_motion_and_keeps_fresh_position(self):
        fsm = app.BoxPoseFusionFSM()
        for _ in range(4):
            self.observe_heading(fsm, 8)
        self.det.obj_pos_b[0] += 0.04
        for heading in (10, 20, 30):
            tracker, _ = self.observe_heading(fsm, 44, heading=heading)
            self.assertAlmostEqual(tracker, 8)
        np.testing.assert_allclose(fsm._last_pos_b, self.det.obj_pos_b)
        tracker, _ = self.observe_heading(fsm, 12, heading=30)
        self.assertAlmostEqual(tracker, 12)

    def test_repeated_ambiguous_yaw_times_out_and_recovers(self):
        fsm = app.BoxPoseFusionFSM(max_vision_dropout_steps=6)
        self.observe_heading(fsm, 0)
        self.observe_heading(fsm, 40)
        for tick in range(6):
            out = fsm.update(
                vision_det=self.det, has_new_vision_frame=bool(tick % 2),
                kin=self.kin, contact_intent=1.0, T_W_torso=np.eye(4),
            )
        self.assertTrue(out.vision_lost_timeout)
        self.observe_heading(fsm, 2)
        out = fsm.update(
            vision_det=self.det, has_new_vision_frame=True, kin=self.kin,
            contact_intent=1.0, T_W_torso=np.eye(4),
        )
        self.assertFalse(out.vision_lost_timeout)

    def test_continuous_rotation_through_diagonal_is_preserved(self):
        fsm = app.BoxPoseFusionFSM()
        for angle in range(0, 100, 5):
            tracker, _ = self.observe_heading(fsm, angle)
            self.assertAlmostEqual(tracker, angle)

    def test_camera_heartbeat_independent_of_box_visibility(self):
        cam = SimpleNamespace(error="", last_capture_sec=1.0)
        self.assertEqual(app.camera_fault(cam, 1.02, 0.4), "")
        self.assertEqual(app.camera_fault(cam, 1.41, 0.4), "camera_timeout")
        cam.error = "failed"
        self.assertEqual(app.camera_fault(cam, 1.02, 0.4), "failed")

    def test_no_new_camera_frames_times_out(self):
        fsm = app.BoxPoseFusionFSM()
        for i in range(22):
            out = fsm.update(
                vision_det=self.det,
                has_new_vision_frame=i == 0,
                kin=self.kin,
                contact_intent=0.0,
            )
        self.assertTrue(out.vision_lost_timeout)

    def test_initial_region_and_height(self):
        spec = app.load_onboard_yaml_config(app.DEFAULT_CONFIG_YAML)["box_spec"]
        self.assertTrue(app.valid_start_box(self.det, self.kin, spec))
        self.det.obj_pos_b[0] = 1.55
        self.assertFalse(app.valid_start_box(self.det, self.kin, spec))
        self.det.obj_pos_b[0] = 0.7
        self.det.obj_pos_b[2] -= 0.16
        self.assertFalse(app.valid_start_box(self.det, self.kin, spec))

    def test_side_rest_needs_matching_top_face_and_height(self):
        est = app.DepthBoxEstimator()
        face = np.array([[0.0, 0.0], [0.30, 0.0], [0.30, 0.28], [0.0, 0.28]])
        self.assertAlmostEqual(est.side_rest_center_z(0.34, face), 0.17)
        self.assertIsNone(est.side_rest_center_z(0.40, face))
        self.assertIsNone(est.side_rest_center_z(0.34, face * 0.6))
        self.assertIsNone(est.side_rest_center_z(0.34, face * [1.0, 0.34 / 0.28]))

    def test_side_rest_height_only_after_release(self):
        self.det.obj_pos_b[2] += 0.06
        self.det.side_rest_center_z_m = 0.17
        fsm = app.BoxPoseFusionFSM()

        def observe(contact):
            return fsm.update(
                vision_det=self.det,
                has_new_vision_frame=True,
                kin=self.kin,
                contact_intent=contact,
            ).est_obj_z_above_floor_m

        self.assertAlmostEqual(observe(0.0), 0.20)
        self.assertAlmostEqual(observe(1.0), 0.20)
        self.assertAlmostEqual(observe(0.0), 0.17)

    def test_lio_invalid_packets(self):
        for t, p, q in [
            (np.nan, Q[:3], IDENTITY),
            (1.0, Q[:3] + np.nan, IDENTITY),
            (1.0, Q[:3], Q[:4]),
        ]:
            self.assertIsNone(
                lio.unpack_lio_udp_packet(lio.pack_lio_udp_packet(t, p, q))
            )

    def test_imu_origin_conversion(self):
        np.testing.assert_allclose(
            lio.lidar_origin(Q[:3], IDENTITY, "imu"), lio.LIVOX_MID360_EXT_T_IMU
        )
        np.testing.assert_allclose(lio.lidar_origin(Q[:3], IDENTITY, "lidar"), Q[:3])

    def test_older_lio_is_ignored(self):
        packets = [
            lio.pack_lio_udp_packet(t, Q[:3], IDENTITY) for t in (20.0, 19.0, 20.0)
        ]
        sock = Mock()
        sock.recvfrom.side_effect = [(p, None) for p in packets] + [BlockingIOError()]
        self.assertIsNone(app.read_new_lio(sock, 20.0))

    def test_ros2_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = lio.emit_g1_fastlio_config_yaml(
                Path(tmp) / "test.yaml", ros_version="ros2"
            )
            params = yaml.safe_load(path.read_text(encoding="utf8"))["/**"][
                "ros__parameters"
            ]
            self.assertEqual(params["preprocess"]["blind"], 0.65)

    def test_camera_slow_first_frame_and_domain_mismatch_diagnostics(self):
        timeouts = []

        class Frame:
            def __init__(self, n, dom): self.n, self.dom = n, dom
            def get_frame_number(self): return self.n
            def get_frame_timestamp_domain(self): return self.dom
            def get_timestamp(self): return self.n * 33.0
            def get_data(self): return np.ones((240, 424), dtype=np.uint16)

        def make_rs(mode):
            class Pipe:
                def __init__(self): self.n = 0
                def start(self, _):
                    intr = SimpleNamespace(width=424, height=240, fx=212., fy=212., ppx=211., ppy=119.)
                    return SimpleNamespace(
                        get_device=lambda: SimpleNamespace(first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: 0.001)),
                        get_stream=lambda _: SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr)),
                    )
                def wait_for_frames(self, timeout_ms):
                    self.n += 1
                    timeouts.append(timeout_ms)
                    if mode == "slow_ok" and self.n == 1 and timeout_ms < 650:
                        raise RuntimeError("Frame didn't arrive within 200")
                    app.time.sleep(0.005)
                    c_dom = "system_time" if mode == "cross_domain" else "global_time"
                    return SimpleNamespace(
                        get_depth_frame=lambda: Frame(self.n, "global_time"),
                        get_color_frame=lambda: Frame(self.n, c_dom),
                    )
                def stop(self): pass
            return SimpleNamespace(
                pipeline=Pipe,
                config=lambda: SimpleNamespace(enable_stream=lambda *_: None),
                stream=SimpleNamespace(depth=1, color=2),
                format=SimpleNamespace(z16=1, rgb8=2),
                align=lambda _: SimpleNamespace(process=lambda f: f),
            )

        with patch.dict(sys.modules, {"pyrealsense2": make_rs("slow_ok")}):
            cam = app.RealSenseDepthThread(carton_masks=lambda _: [], startup_frame_timeout_ms=2500, steady_frame_timeout_ms=200)
            try:
                cam.start()
                app.time.sleep(0.02)
            finally:
                cam.stop()
            self.assertEqual(timeouts[0], 2500)
            self.assertIn(200, timeouts[1:])

        with patch.dict(sys.modules, {"pyrealsense2": make_rs("cross_domain")}):
            cam2 = app.RealSenseDepthThread(carton_masks=lambda _: [], ready_wait_timeout_sec=0.20)
            with self.assertRaisesRegex(RuntimeError, "RGB-D timestamp domain mismatch.*videohub_pc4"):
                cam2.start()

    def test_camera_rgb_warmup_and_drop_color_after_acquire(self):
        starts = []
        mask_calls = []

        class Frame:
            def __init__(self, n, is_rgb=False):
                self.n = n
                self.is_rgb = is_rgb
            def get_frame_number(self): return self.n
            def get_frame_timestamp_domain(self): return "global_time"
            def get_timestamp(self): return self.n * 33.0
            def get_data(self):
                if self.is_rgb:
                    return np.zeros((240, 424, 3), dtype=np.uint8)
                return np.ones((240, 424), dtype=np.uint16) * 1000

        class Pipe:
            def __init__(self): self.n = 0
            def start(self, cfg):
                starts.append(list(cfg.streams))
                intr = SimpleNamespace(width=424, height=240, fx=212., fy=212., ppx=211., ppy=119.)
                return SimpleNamespace(
                    get_device=lambda: SimpleNamespace(first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: 0.001)),
                    get_stream=lambda _: SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr)),
                )
            def wait_for_frames(self, timeout_ms):
                self.n += 1
                app.time.sleep(0.002)
                return SimpleNamespace(
                    get_depth_frame=lambda: Frame(self.n, False),
                    get_color_frame=lambda: Frame(self.n, True),
                )
            def stop(self): pass

        class Cfg:
            def __init__(self): self.streams = []
            def enable_stream(self, s, *_): self.streams.append(s)

        rs_mod = SimpleNamespace(
            pipeline=Pipe,
            config=Cfg,
            stream=SimpleNamespace(depth="depth", color="color"),
            format=SimpleNamespace(z16=1, rgb8=2),
            align=lambda _: SimpleNamespace(process=lambda f: f),
        )
        fake_det = self.det

        class FakeEst:
            def detect(self, *_a, **_kw): return fake_det

        def fake_masks(_rgb):
            mask_calls.append(1)
            return [np.ones((240, 424), dtype=bool)]

        spec = app.load_onboard_yaml_config(app.DEFAULT_CONFIG_YAML)["box_spec"]
        with patch.dict(sys.modules, {"pyrealsense2": rs_mod}):
            cam = app.RealSenseDepthThread(
                box_estimator=FakeEst(),
                carton_masks=fake_masks,
                box_spec=spec,
                rgb_warmup_frames=3,
                drop_color_after_acquire=True,
                ready_wait_timeout_sec=1.0,
            )
            cam.update_kinematics(self.kin)
            try:
                cam.start()
                deadline = app.time.monotonic() + 1.0
                while not cam.color_stream_dropped and app.time.monotonic() < deadline:
                    app.time.sleep(0.005)
            finally:
                cam.stop()
            self.assertEqual(cam._rgb_warmup_done, 3)
            self.assertTrue(cam._acquired.is_set())
            self.assertTrue(cam.color_stream_dropped)
            self.assertEqual(len(mask_calls), 3)
            self.assertEqual(starts[0], ["depth", "color"])
            self.assertEqual(starts[1], ["depth"])

    def test_mid360_ground_pitch_tilt_diagnostic_distinguishes_sign(self):
        from scripts.sim2real.depth_box_perception import Mid360WorldMapper
        from scripts.sim2real.kinematics_np import T_TORSO_MID360_RAW_INVERTED, rpy_to_rotmat_np

        xs, ys = np.meshgrid(np.linspace(-2.5, 2.5, 20), np.linspace(-2.5, 2.5, 20))
        pts_torso = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, -1.20)])
        # Case 1: matches URDF `Ry(+2.3 deg) @ Rx(pi)` -> residual tilt ~0 deg
        R_pos = T_TORSO_MID360_RAW_INVERTED[:3, :3]
        pts_pos = pts_torso @ R_pos
        rep_pos = Mid360WorldMapper.check_raw_pointcloud_upside_down(pts_pos)
        self.assertTrue(rep_pos["valid"] and rep_pos["is_inverted"])
        self.assertAlmostEqual(rep_pos["measured_pitch_urdf_deg"], 2.3, delta=0.1)
        self.assertLess(rep_pos["residual_tilt_vs_urdf_deg"], 0.1)

        # Case 2: opposite mount tilt `Rx(pi) @ Ry(+2.3 deg) = Ry(-2.3 deg) @ Rx(pi)` -> ~4.6 deg residual!
        R_neg = rpy_to_rotmat_np(np.pi, 0.0, 0.0) @ rpy_to_rotmat_np(0.0, np.radians(2.3), 0.0)
        pts_neg = pts_torso @ R_neg
        rep_neg = Mid360WorldMapper.check_raw_pointcloud_upside_down(pts_neg)
        self.assertTrue(rep_neg["valid"] and rep_neg["is_inverted"])
        self.assertAlmostEqual(rep_neg["measured_pitch_urdf_deg"], -2.3, delta=0.1)
        self.assertAlmostEqual(rep_neg["residual_tilt_vs_urdf_deg"], 4.6, delta=0.15)

    def test_ground_calibration_closed_form_eliminates_tilt_and_lever_height(self):
        from scripts.sim2real import depth_box_perception as dp
        from scripts.sim2real.kinematics_np import build_d435_optical_to_torso
        intr = dp.DepthIntrinsics.from_fovy()
        kin = SimpleNamespace(R_g_torso=np.eye(3), z_floor_in_g_torso=-0.8086)
        truth = build_d435_optical_to_torso((np.radians(-1.0), np.radians(2.75), 0.0))
        v, u = np.mgrid[0:intr.height, 0:intr.width]
        rays = np.stack(((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones_like(u)), axis=2)
        depth = ((kin.z_floor_in_g_torso + 0.018) - truth[2, 3]) / (rays @ truth[2, :3])
        rep = dp.calibrate_d435_from_ground_plane(depth, intr, kin, build_d435_optical_to_torso())
        self.assertTrue(rep.valid)
        self.assertAlmostEqual(rep.tilt_corrected_height_error_m, 0.018, places=4)
        fixed_pose = build_d435_optical_to_torso(tuple(np.radians(v) for v in rep.recommended_calib_delta_rpy_deg))
        after = dp.calibrate_d435_from_ground_plane(depth, intr, kin, fixed_pose)
        self.assertLess(after.tilt_error_deg, 1e-3)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.obs = app.RuntimeObservation(
            Q[:3],
            G,
            Q,
            Q,
            Q[:3],
            Q[:6],
            Q[:3],
            IDENTITY,
            Q[:3],
            IDENTITY,
            0.75,
            0.04,
            0.14,
            0.0,
            0.8,
        )
        self.plan = np.zeros((1, 36, 36), np.float32)
        self.plan[:, :, 29] = 0.25
        self.rt = app.PolicyRuntime(
            app.RuntimeConfig(),
            policy_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
            default_joint_pos_pol=Q,
            action_scale_pol=Q + 1,
            tracker_infer_fn=lambda _: Q,
            generator_infer_fn=lambda *_: self.plan,
        )
        self.rt.reset(self.obs)
        self.pending = []

        def submit(fn, buf, seed):
            future = Future()
            self.pending.append((self.rt.step_count, future))
            return future

        self.pool = SimpleNamespace(submit=submit)

    def test_off_target_drop_stops_replanning_and_cannot_complete_task(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        self.obs.obj_z_m = 0.23
        for _ in range(6):
            self.rt.current_cmd_36_bfs[35] = 1.0
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.obs.obj_z_m = 0.14
        for _ in range(self.rt.cfg.settle_latch_frames - 1):
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertFalse(self.rt.is_safe_standing)
        self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertTrue(self.rt.is_safe_standing)
        self.assertEqual(planner.error, "box_released_off_target")
        for _ in range(25):
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertFalse(self.pending)

    def test_single_height_spike_does_not_confirm_lift(self):
        self.obs.obj_z_m = 0.25
        self.rt.current_cmd_36_bfs[35] = 1.0
        self.rt.advance_after_step(self.obs, Q)
        self.obs.obj_z_m = 0.14
        for _ in range(12):
            self.rt.advance_after_step(self.obs, Q)
        self.assertFalse(self.rt.has_lifted_box)
        self.assertFalse(self.rt.is_safe_standing)

    def test_single_submission_per_period(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        for step in range(1, 56):
            if self.pending and step - self.pending[-1][0] == 3:
                self.pending[-1][1].set_result((self.plan, 0.06))
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertEqual([s for s, _ in self.pending], [20, 40])

    def test_worker_failure_or_malformed_plan_cannot_be_installed(self):
        for value in (RuntimeError("offline"), self.plan * np.nan, self.plan[:, :1]):
            planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
            planner.request(0, {}, 0)
            f = self.pending[-1][1]
            if isinstance(value, Exception):
                f.set_exception(value)
            else:
                f.set_result((value, 0.06))
            self.assertIsNone(planner.poll(1, 36))
            self.assertTrue(planner.error)

    def test_worker_over_budget_even_if_control_clock_lags(self):
        def submit(fn, obs, seed):
            f = Future()
            f.set_result(fn(obs, seed))
            return f

        planner = app.AsyncPlanner(
            SimpleNamespace(submit=submit), self.rt.generator_infer_fn, 4
        )
        with patch("scripts.sim2real.policy_runtime.time") as clock:
            clock.monotonic.side_effect = [1.0, 1.085, 1.086]
            planner.request(0, {}, 0)
            self.assertIsNone(planner.poll(4, 36))
            self.assertEqual(planner.error, "planner_timeout")

    def test_late_result_is_discarded(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        planner.request(0, {}, 0)
        f = self.pending[-1][1]
        self.assertIsNone(planner.poll(5, 36))
        f.set_result((self.plan, 0.06))
        self.assertIsNone(planner.poll(6, 36))
        self.assertEqual(planner.error, "planner_timeout")

    def test_stuck_worker_stops_before_plan_expires(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        for step in range(40):
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertTrue(self.rt.is_safe_standing)
        self.assertAlmostEqual(self.rt.current_cmd_36_pol[29], 0.0)


if __name__ == "__main__":
    unittest.main()
