"""Synthetic rectified Gemini RGB-D packets, no connection to PC2."""
from __future__ import annotations

import os
import tempfile
import base64
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import deploy_g1_onboard as app, gemini335 as g


def encoded(image):
    return base64.b64encode(cv2.imencode(".png", image)[1]).decode()


def clipped_top(pitch, x, yaw):
    kin = SimpleNamespace(R_g_torso=np.eye(3), z_floor_in_g_torso=-0.77,
                          arm_sphere_centers_torso=np.empty((0, 3)))
    intr = app.DepthIntrinsics(424, 240, 230, 230, 213, 120)
    pose = app.build_gemini_optical_to_torso(np.radians([0, pitch - 35, 0]))
    est = app.DepthBoxEstimator(T_torso_from_opt=pose)
    center = np.array([x, 0., kin.z_floor_in_g_torso + est.lz / 2])
    # Intersect optical rays with the grounded carton's top plane.
    v, u = np.mgrid[:intr.height, :intr.width]
    rays = np.stack(((u-intr.cx)/intr.fx, (v-intr.cy)/intr.fy, np.ones_like(u)), axis=2)
    rays = rays @ pose[:3, :3].T
    depth = (center[2] + est.lz / 2 - pose[2, 3]) / rays[:, :, 2]
    dx, dy = (pose[:2, 3] + depth[:, :, None] * rays[:, :, :2] - center[:2]).transpose(2, 0, 1)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    inside = (abs(c*dx + s*dy) <= est.lx/2) & (abs(c*dy - s*dx) <= est.ly/2)
    return est, np.where(inside, depth, 0.).astype(np.float32), intr, kin, center


def yaw_error_deg(det, yaw):
    # The synthetic torso is level and the box is equivalent after a half turn.
    w, _, _, z = det.obj_quat_b
    estimated = np.degrees(2 * np.arctan2(z, w))
    return abs((estimated - yaw + 90) % 180 - 90)


class GeminiTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(ok=True, head_source="gemini335", head_depth_unit="mm",
                         head_depth_aligned_to="rectified_color", head_seq=1,
                         head_rgb_timestamp_us=100000, head_depth_timestamp_us=100150,
                         head_K=[[460, 0, 426], [0, 458, 240], [0, 0, 1]],
                         ego_depth_png_b64=encoded(np.full((480, 848), 1250, np.uint16)),
                         ego_view_jpg_b64=encoded(np.full((480, 848, 3), [10, 20, 30], np.uint8)))

    def test_pair_units_grid_and_duplicates(self):
        stream = g.GeminiStream("http")
        dep, rgb, _ = stream.decode(self.data, time.monotonic())
        self.assertEqual(dep.shape, (240, 424))
        self.assertAlmostEqual(float(dep[0, 0]), 1.25)
        self.assertEqual(rgb[0, 0].tolist(), [30, 20, 10])
        self.assertIsNone(stream.decode(self.data, time.monotonic()))
        with self.assertRaises(ValueError):
            stream.decode(dict(self.data, head_seq=2), time.monotonic())

    def test_invalid_pairs(self):
        for changes in [dict(head_depth_unit="m"), dict(head_source="D435"),
                        dict(head_depth_aligned_to=None), dict(head_K=np.eye(3)),
                        dict(head_depth_timestamp_us=121000),
                        dict(ego_depth_png_b64=encoded(np.zeros((480, 848), np.uint16))),
                        dict(ego_depth_png_b64=encoded(np.ones((480, 848), np.uint8)))]:
            with self.assertRaises(ValueError):
                g.GeminiStream("http").decode(dict(self.data, **changes), time.monotonic())
        with self.assertRaises(RuntimeError):
            g.GeminiStream("http").decode(self.data, time.monotonic() - 0.5)

    def test_worker_intrinsics(self):
        health = dict(cameras=dict(head_rgb_ready=True, head_depth_ready=True, ages_sec={"head_depth": .01}))
        with patch.object(g, "transport", return_value="http"), patch.object(g, "_get", side_effect=lambda p: health if p == "/health" else self.data):
            cam = app.GeminiDepthThread()
            try:
                cam.start()
                self.assertEqual((cam.intr.fx, cam.intr.fy, cam.intr.cx, cam.intr.cy), (230, 229, 213, 120))
                self.assertEqual(cam.read_latest()[0], 1)
            finally:
                cam.stop()

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux shared memory")
    def test_shm_pairs_locking_and_stale_guard(self):
        from scripts.sim2real.gemini_shm import Mailbox
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "camera"
            pub = Mailbox(path, writer=True)
            sub = g.GeminiStream("shm", path)
            try:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertIsNone(sub.read())
                depth = np.full((480,848), 1250, np.uint16)
                depth[::2, 2] = 650
                bgr = np.full((480,848,3), [10, 20, 30], np.uint8)
                bgr[0, 2] = [4, 5, 6]
                K = np.asarray(self.data["head_K"])
                def publish(seq, age=0):
                    return pub.publish(seq, (1000*seq, 1000*seq+1), time.monotonic()-age, K, depth, bgr)
                self.assertTrue(publish(1))
                with patch.object(g, "_get", side_effect=AssertionError("HTTP not allowed")):
                    dep, rgb, stamp = sub.read()
                    self.assertAlmostEqual(float(dep[0, 1]), 0.65)
                    self.assertEqual(rgb[0, 1].tolist(), [6, 5, 4])
                    self.assertIsNone(sub.read())
                self.assertTrue(sub.box._try_lock(False))
                try:
                    self.assertFalse(publish(2))
                finally:
                    sub.box.lock.flock(sub.box.file, sub.box.lock.LOCK_UN)
                depth.fill(2000)
                self.assertTrue(publish(3))
                self.assertIsNone(sub.read(color=False)[1])
                self.assertAlmostEqual(float(dep[0, 1]), 0.65)
                self.assertTrue(publish(4, age=1.0))
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    sub.read()
            finally:
                sub.close()
                pub.close()
            self.assertFalse(path.exists())

    def test_auto_does_not_change_transport_mid_session(self):
        with patch.dict(os.environ, FUSION_GEMINI_TRANSPORT="http"):
            stream = g.GeminiStream()
            os.environ["FUSION_GEMINI_TRANSPORT"] = "shm"
            self.assertEqual(stream.mode, "http")
            self.assertIsNone(stream.box)

    def test_visual_motion_requires_matching_check(self):
        from scripts.sim2real import real_test as rt
        import tempfile
        with tempfile.TemporaryDirectory() as root, patch.object(rt, "vision_config_id", return_value="abc"):
            path = Path(root) / "pass.json"
            with self.assertRaises(SystemExit):
                rt.verify_vision_pass(path, None)
            path.write_text('{"config":"abc","pickup_xy":[0.8,0]}')
            rt.verify_vision_pass(path, [0.8, 0])
            with self.assertRaises(SystemExit):
                rt.verify_vision_pass(path, [0.5, 0])

    def test_clipped_top_tracks_from_far_edge(self):
        for pitch in (35, 39.7):
            for x in (0.43, 0.48, 0.55):
                for yaw in (-30, 0, 25):
                    with self.subTest(pitch=pitch, x=x, yaw=yaw):
                        est, depth, intr, kin, center = clipped_top(pitch, x, yaw)
                        self.assertTrue(depth[-1].any())
                        prev = center + np.array([0.01, 0., 0.])
                        self.assertEqual(est._tracking_window(intr, kin, prev)[3], intr.height)
                        half = np.radians(yaw + 3) / 2
                        focus = SimpleNamespace(obj_pos_b=prev, obj_quat_b=np.array(
                            [np.cos(half), 0., 0., np.sin(half)]))
                        tracked = est.track(depth, intr, kin, focus, prev_obj_pos_b=prev)
                        self.assertTrue(tracked.valid)
                        self.assertLess(np.linalg.norm(tracked.obj_pos_b - center), 0.025)
                        self.assertLess(yaw_error_deg(tracked, yaw), 10)
                        self.assertLess(np.linalg.norm(tracked.obj_pos_b - prev), est.MAX_LOCK_STEP_M)
                        self.assertLess(tracked.roi_fraction, 1.0)

    def test_clipped_top_without_yaw_prior_keeps_axes(self):
        for pitch in (35, 39.7):
            with self.subTest(pitch=pitch):
                est, depth, intr, kin, center = clipped_top(pitch, 0.48, 0)
                det = est.detect(depth, intr, kin, prev_obj_pos_b=center)
                self.assertTrue(det.valid)
                self.assertLess(np.linalg.norm(det.obj_pos_b - center), 0.015)
                self.assertLess(yaw_error_deg(det, 0), 5)

    def test_roi_edge_above_full_bottom_keeps_near_anchor(self):
        est, depth, intr, kin, center = clipped_top(35, 0.48, 0)
        with patch.object(est, "_fit_known_box_xy", wraps=est._fit_known_box_xy) as fit:
            det = est.detect(depth, intr, kin, prev_obj_pos_b=center, full_bottom_margin_px=30)
            self.assertTrue(det.valid)
            self.assertFalse(fit.call_args.kwargs["bottom_clipped"])

    def test_clipped_top_rejected_at_startup(self):
        for pitch in (35, 39.7):
            est, depth, intr, kin, _ = clipped_top(pitch, 0.48, 0)
            self.assertFalse(est.detect(depth, intr, kin, prev_obj_pos_b=None).valid)

    def test_gemini_ground(self):
        kin = SimpleNamespace(R_g_torso=np.eye(3), z_floor_in_g_torso=-0.8)
        intr = app.DepthIntrinsics(424, 240, 230, 230, 213, 120)
        v, u = np.mgrid[:240, :424]
        rays = np.stack(((u-213)/230, (v-120)/230, np.ones_like(u)), axis=2)
        truth = app.build_gemini_optical_to_torso(np.radians([1, -2, 0]))
        dep = (-0.8 - truth[2, 3]) / (rays @ truth[2, :3])
        nominal = app.build_gemini_optical_to_torso()
        np.testing.assert_allclose(nominal[:3, 3], [.101633, 0, .4029])
        np.testing.assert_allclose(nominal[:3, 2], [.819152, 0, -.573576], atol=1e-6)
        rep = app.calibrate_d435_from_ground_plane(dep, intr, kin, nominal, nominal_link=app.T_TORSO_GEMINI_LINK)
        self.assertTrue(rep.valid)
        np.testing.assert_allclose(rep.recommended_calib_delta_rpy_deg, [1, -2, 0], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
