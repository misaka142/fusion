"""Depth geometry invariants. No devices, model weights or network required."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import tracemalloc
import unittest

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import depth_box_perception as depth


def reference_labels(points):
    tree = cKDTree(points)
    graph = tree.sparse_distance_matrix(tree, max_distance=0.055, output_type="coo_matrix")
    return connected_components(graph, directed=False)[1]


def reference_filter(points, arms):
    centers = [arms]
    if len(arms) >= 10:
        for chain in ([0, 1, 2, 3, 8], [4, 5, 6, 7, 9]):
            centers.append((arms[chain[:-1]] + arms[chain[1:]]) * .5)
    keep = ~((points[:, 0] < .13) & (np.abs(points[:, 1]) < .17))
    for c in np.vstack(centers):
        keep &= np.sum((points - c)**2, axis=1) > .088**2
    return points[keep]


class DepthGeometry(unittest.TestCase):
    def compare(self, points):
        np.testing.assert_array_equal(depth._radius_labels(points), reference_labels(points))

    def test_interior_bridge_and_single_point_link(self):
        x = np.arange(72) * .009
        first = np.column_stack([x, x*0, x*0])
        second = first[13:63] + [0, .10, 0]
        third = first + [0, .10 + .055001, 0]
        # Only the isolated midpoint joins the first two runs. The third must stay separate.
        self.compare(np.vstack([first, second, third, [.3, .05, 0]]))
        self.compare(np.vstack([first, second, third]))

    def test_exact_boundary_duplicate_points_and_ties(self):
        for gap in (np.nextafter(.055, 0), .055, np.nextafter(.055, 1)):
            points = np.array([[0., 0., 0.], [.3, 0., 0.], [0., gap, 0.], [0., 0., 0.]])
            self.compare(points)
        self.compare(np.zeros((80, 3)))
        self.compare(np.zeros((1, 3)))

    def test_diagonal_radius_rounding_matches_kdtree(self):
        rng = np.random.default_rng(333)
        directions = rng.normal(size=(100, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        # Offset by 1e-12 relative (~4500 ULPs, 5.5e-14 m) across the 55 mm sphere so
        # x86_64 non-fused multiply-add and ARM64 FMA (`fmadd` in SciPy cKDTree) agree deterministically.
        for scale, expected_same in ((1.0 - 1e-12, True), (1.0 + 1e-12, False)):
            for p in directions * (0.055 * scale):
                pts = np.array([np.zeros(3), p])
                self.compare(pts)
                labels = depth._radius_labels(pts)
                self.assertEqual(labels[0] == labels[1], expected_same)

    def test_depth_projection_matches_numpy_for_strided_roi(self):
        from unittest.mock import patch
        rng = np.random.default_rng(99)
        image = rng.uniform(.2, 2.5, (480, 848)).astype(np.float32)
        image[:8] = np.nan
        intr = depth.DepthIntrinsics(424, 240, 229.91, 230.05, 212.9, 119.96)
        for view in (image[::2, ::2], image[1::2, 1::2], image[3:243, 35:459]):
            args = dict(height_band=(np.array([.01, -.8, -.6]), -1.18, -.78))
            with patch.object(depth.depth_native, "library", return_value=None):
                expected = depth.deproject_depth_to_optical_points(view, intr, **args)
            actual = depth.deproject_depth_to_optical_points(view, intr, **args)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)

    def test_preflight_rejects_fast_missing_or_nonfinite_detections(self):
        from scripts.sim2real import orin_check
        self.assertFalse(orin_check.valid_depth_sample(None))
        det = SimpleNamespace(valid=True, obj_pos_b=np.array([.5, 0., -.6]),
                              obj_quat_b=np.array([1., 0., 0., 0.]), confidence=.9)
        self.assertTrue(orin_check.valid_depth_sample(det))
        det.valid = False
        self.assertFalse(orin_check.valid_depth_sample(det))
        det.valid = True
        det.obj_pos_b[0] = np.nan
        self.assertFalse(orin_check.valid_depth_sample(det))

    def test_unordered_scattered_and_strided_clouds(self):
        rng = np.random.default_rng(115)
        for n in (30, 125, 230, 615, 1419, 2799):
            self.compare(rng.uniform(-.55, .55, (n, 3)))
            groups = rng.normal(0, .034, (n, 3)) + rng.integers(0, 3, (n, 1)) * .15
            self.compare(groups[::2])
            self.compare(groups[np.argsort(groups[:, 1])])

    def test_interleaved_surfaces_do_not_build_a_dense_graph(self):
        rng = np.random.default_rng(42)
        p = rng.normal(0, .009, (1600, 3))
        p[::2] += [1., .25, 0.]
        tracemalloc.start()
        try:
            labels = depth._radius_labels(p)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(labels, np.arange(len(p)) % 2)
        self.assertLess(peak, 6 * 1024 * 1024)

    def test_arm_boundaries_and_midpoints(self):
        rng = np.random.default_rng(86)
        est = depth.DepthBoxEstimator()
        p = rng.uniform([0, -.7, -.5], [.9, .7, .5], (3000, 3))
        for n in (0, 1, 9, 10, 12):
            arms = p[:n].copy()
            points = np.vstack([p, arms + [.088, 0., 0.], arms - [0., 0., .088]])
            np.testing.assert_array_equal(est._filter_self_arms_in_torso(points, arms),
                                          reference_filter(points, arms))

    def test_nonfinite_arm_center_cannot_disable_self_filter(self):
        points = np.array([[.6, .0, .1], [.5, .01, .1]])
        arms = np.array([[float("nan"), .0, .1]])
        self.assertEqual(len(depth.DepthBoxEstimator()._filter_self_arms_in_torso(points, arms)), 0)

    def test_floor_is_pruned_before_distances_and_recovery_still_finds_box(self):
        class Measured(depth.DepthBoxEstimator):
            def _filter_self_arms_in_torso(self, points, arms):
                self.count = len(points)
                return super()._filter_self_arms_in_torso(points, arms)

        camera = np.diag([1., -1., -1., 1.])
        camera[:3, 3] = [.75, 0., .48]
        est = Measured(T_torso_from_opt=camera)
        intr = depth.DepthIntrinsics(424, 240, 250., 250., 212., 120.)
        kin = SimpleNamespace(R_g_torso=np.eye(3), z_floor_in_g_torso=-.8,
                              arm_sphere_centers_torso=np.empty((0, 3)))
        image = np.full((240, 424), 1.28, np.float32)
        image[83:158, 170:255] = 1.
        # Prior was raised above the floor. The wide second pass must still see the top.
        det = est.detect(image, intr, kin, prev_obj_pos_b=np.array([.75, .0, .02]))
        self.assertTrue(det.valid)
        np.testing.assert_allclose(det.obj_pos_b, [.75, .0, -.66], atol=.005)
        self.assertLess(est.count, 2000)

    def test_height_pruning_preserves_the_full_cloud_minimum(self):
        camera = np.diag([1., -1., -1., 1.])
        camera[:3, 3] = [.75, 0., .48]
        est = depth.DepthBoxEstimator(T_torso_from_opt=camera, stride=1)
        intr = depth.DepthIntrinsics(64, 32, 100., 100., 32., 16.)
        kin = SimpleNamespace(R_g_torso=np.eye(3), z_floor_in_g_torso=-.8,
                              arm_sphere_centers_torso=np.empty((0, 3)))
        image = np.zeros((32, 64))
        image[12, 16:48] = 1.
        hint = np.array([.75, 0., -.66])
        self.assertFalse(est.detect(image, intr, kin, prev_obj_pos_b=hint).valid)
        image[16, 16:19] = 1.28   # 35 visible points, 32 eligible for clustering
        self.assertTrue(est.detect(image, intr, kin, prev_obj_pos_b=hint).valid)

    def test_arm_filter_does_not_allocate_full_point_by_sphere_tensor(self):
        # A full 424 x 240 depth image at stride 2 previously needed >20 MiB here.
        p = np.random.default_rng(8).uniform([.15, -.7, -.5], [2., .7, .5], (24000, 3))
        arms = p[:10] * .2
        est = depth.DepthBoxEstimator()
        tracemalloc.start()
        try:
            out = est._filter_self_arms_in_torso(p, arms)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 6 * 1024 * 1024)
        np.testing.assert_array_equal(out, reference_filter(p, arms))


if __name__ == "__main__":
    unittest.main()
