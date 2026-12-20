"""Offline tests using synthetic depth, without a network, device or weights."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import deploy_g1_onboard as app


def _single_mask(rgb):
    return [rgb[:, :, 0] > 0]


def _synthetic_gemini_worker(conn, mode, config):
    """Run the actual spawn/relay path without importing DDS or opening a camera."""
    from scripts.sim2real import gemini335
    v, u = np.indices((240, 424))
    dep = ((abs(u - 255) <= 42) & (abs(v - 120) <= 37)).astype(np.float32)
    rgb = np.repeat(dep[:, :, None].astype(np.uint8), 3, axis=2)

    class Stream:
        K = np.array([[500, 0, 424], [0, 500, 240], [0, 0, 1]])
        depth_only = 0

        def read(self, color):
            time.sleep(.02)
            if not color:
                self.depth_only += 1
                if self.depth_only > 5:
                    raise RuntimeError("test stream stopped")
            return dep, rgb if color else None, time.monotonic()

        def close(self):
            pass

    with patch.object(gemini335, "GeminiStream", return_value=Stream()):
        app._gemini_detect(conn, mode, config)


class PickupTests(unittest.TestCase):
    def setUp(self):
        # Top-down pinhole camera, one metre above two 34x30 cm carton tops.
        self.kin = SimpleNamespace(R_g_torso=np.eye(3), z_floor_in_g_torso=-0.8,
                                   arm_sphere_centers_torso=np.empty((0, 3)))
        transform = np.diag([1., -1., -1., 1.])
        transform[:3, 3] = [0.75, 0., 0.48]
        self.est = app.DepthBoxEstimator(T_torso_from_opt=transform)
        v, u = np.indices((240, 424))
        self.near = (abs(u - 165) <= 42) & (abs(v - 120) <= 37)
        self.far = (abs(u - 255) <= 42) & (abs(v - 120) <= 37)
        self.dep = (self.near | self.far).astype(np.float32)
        self.rgb = np.zeros((240, 424, 3), np.uint8)
        self.model = Mock(return_value=[self.near, self.far])

    def camera(self, xy=None):
        cam = app.RealSenseDepthThread(box_estimator=self.est, carton_masks=self.model, pickup_xy=xy)
        cam.intr = app.DepthIntrinsics(424, 240, 250, 250, 212, 120)
        cam.update_kinematics(self.kin)
        return cam

    def test_ambiguous_or_missing_never_selects_by_size(self):
        cam = self.camera()
        for masks in ([self.near, self.far], [], [self.near | self.far]):
            self.model.return_value = masks
            for _ in range(4):
                self.assertIsNone(cam.process_frame_once(self.dep, self.rgb))
        with self.assertRaises(RuntimeError):
            cam.wait_for_carton(None, None, timeout=0)

    def test_three_matching_pairs_then_track_without_inference(self):
        cam = self.camera(np.array([0.92, 0.]))
        for _ in range(2):
            self.assertIsNone(cam.process_frame_once(self.dep, self.rgb))
        det = cam.process_frame_once(self.dep, self.rgb)
        np.testing.assert_allclose(det.obj_pos_b, [0.922, 0., -0.66], atol=0.01)
        for _ in range(5):
            tracked = cam.process_frame_once(self.dep)
            self.assertTrue(tracked.valid)
            np.testing.assert_allclose(tracked.obj_pos_b, det.obj_pos_b, atol=0.01)
        cam.require_carton(self.kin, 0.4)
        with patch.object(app.time, "monotonic", return_value=tracked.capture_sec + 1):
            with self.assertRaises(RuntimeError):
                cam.require_carton(self.kin, 0.4)
        cam.update_kinematics(self.kin, tracked.obj_pos_b)
        self.assertFalse(cam.process_frame_once(self.near.astype(np.float32)).valid)
        self.assertEqual(self.model.call_count, 3)

    def test_roi_only_after_lock_and_reject_foreign_target(self):
        cam = self.camera(np.array([.92, 0.]))
        with patch.object(self.est, "track", wraps=self.est.track) as track:
            for _ in range(3):
                first = cam.process_frame_once(self.dep, self.rgb)
            track.assert_not_called()
            with patch.object(self.est, "detect", wraps=self.est.detect) as detect:
                current = cam.process_frame_once(self.dep)
                self.assertTrue(current.valid)
                np.testing.assert_allclose(first.obj_pos_b, current.obj_pos_b, atol=.01)
                self.assertLess(detect.call_args_list[0][0][0].size, self.dep.size)
            self.assertFalse(cam.process_frame_once(self.near.astype(np.float32)).valid)
            self.assertTrue(cam.process_frame_once(self.dep).valid)
            self.assertEqual(self.model.call_count, 3)

    def test_roi_projection_preserves_sampling_on_moving_box(self):
        cam = self.camera(np.array([.92, 0.]))
        focus = self.est.detect(self.far.astype(np.float32), cam.intr, self.kin)
        self.assertTrue(focus.valid)
        for dx in (-18, -8, 0, 15, 25):
            dep = np.roll(self.far, dx, axis=1).astype(np.float32)
            ref = self.est.detect(dep, cam.intr, self.kin, prev_obj_pos_b=focus.obj_pos_b)
            roi = self.est.track(dep, cam.intr, self.kin, focus, focus.obj_pos_b)
            self.assertTrue(ref.valid and roi.valid)
            self.assertLess(roi.roi_fraction, 1.0)
            self.assertEqual(ref.roi_fraction, 1.0)
            np.testing.assert_allclose(roi.obj_pos_b, ref.obj_pos_b, atol=1e-6)
            self.assertEqual(roi.num_cluster_points, ref.num_cluster_points)

    def test_gemini_process_gates_acquisition_and_propagates_failure(self):
        cam = app.GeminiDepthThread(box_estimator=self.est, carton_masks=_single_mask,
                                    acquisition_enabled=False, rgb_warmup_frames=1)
        cam.update_kinematics(self.kin)
        try:
            with patch.object(app, "_gemini_detect", _synthetic_gemini_worker):
                cam.start()
            proc = cam._process
            self.assertFalse(cam._acquired.wait(.12))
            cam.enable_acquisition()
            self.assertTrue(cam._acquired.wait(3), cam.error)
            self.assertTrue(cam._worker_done.wait(3))
            self.assertIn("test stream stopped", app.camera_fault(cam, time.monotonic(), .4))
            _, det, _ = cam.read_latest_detection()
            self.assertTrue(det.valid)
            self.assertLess(det.roi_fraction, 1.0)
        finally:
            cam.stop()
        self.assertFalse(proc.is_alive())

    def test_alternating_instances_reset_confirmation(self):
        cam = self.camera()
        for mask in [self.near, self.near, self.far, self.far, self.near]:
            self.model.return_value = [mask]
            self.assertIsNone(cam.process_frame_once(self.dep, self.rgb))
        self.model.return_value = [self.near[:, :-1]]
        with self.assertRaises(ValueError):
            cam.process_frame_once(self.dep, self.rgb)

    def test_raw_segmentation_letterbox_nms_and_shape_guard(self):
        net = app.CartonMasks.__new__(app.CartonMasks)
        net.size = 64
        pred = np.zeros((1, 37, 2), np.float32)
        pred[0, :6] = np.array([32., 24., 24., 12., .85, 1.])[:, None]
        proto = np.ones((1, 32, 16, 16), np.float32)
        net._run = Mock(return_value=[proto, pred])
        mask, = net(np.zeros((32, 64, 3), np.uint8))
        expected = np.zeros((32, 64), bool)
        expected[2:14, 20:44] = True
        np.testing.assert_array_equal(mask, expected)
        net._run.return_value = [pred[:, :-1], proto]
        with self.assertRaises(ValueError):
            net(self.rgb)

    def test_read_only_check_does_not_request_control(self):
        with patch.object(sys, "argv", ["deploy", "--check_box", "--yoloe", "test.onnx"]), \
             patch.object(app, "probe_motion_switcher_readonly", return_value="ai"), \
             patch.object(app.ground_gate, "require"), patch.object(app, "GeminiDepthThread") as cam, \
             patch.object(app, "UnitreeG1LowLevelBridge") as bridge, patch.object(app.time, "sleep"):
            bridge.return_value.read_state.side_effect = lambda: (
                app.time.monotonic(), np.zeros(29), None, np.array([1., 0., 0., 0.]), None)
            cam.return_value.measure_tracking.return_value = {"tracking_p99_ms": 4., "tracking_fps": 20.}
            app.main()
            cam.return_value.measure_tracking.assert_called_once()
            bridge.return_value.start.assert_called_once_with(release_motion_switcher=False, read_only=True)
            bridge.return_value.activate_lowcmd.assert_not_called()
            cam.return_value.require_carton.assert_called_once()


if __name__ == "__main__":
    unittest.main()
