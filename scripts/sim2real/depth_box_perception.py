"""Zero-Tag Pure-Depth 3D Box Estimator, Ground-Plane Self-Calibrator & Mid-360 World Mapper.

Implements Sections 3 & 4 of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0):
1. `DepthBoxEstimator`:
   - Uses native D435i depth stream (`87°x58°`, zero RGB/YOLO/LIO dependency)
   - 500Hz `pelvis IMU + waist FK` gravity alignment & `support-leg FK` floor height
   - Arm capsule/sphere self-occlusion filtering
   - Primary: Top-face slice (`z_above in [0.23, 0.33] m`) Euclidean clustering + 2D `minAreaRect`
     with frustum-clipping inward edge compensation
   - Fallback: Side-face slice (`z_above in [0.04, 0.25] m`) known-size `[0.34, 0.30] m` L-shape /
     single-face camera-facing boundary inward half-thickness offset
2. `calibrate_d435_from_ground_plane`:
   - Zero-tool extrinsic verification comparing RANSAC depth floor plane vs `IMU + leg FK` prediction
3. `Mid360WorldMapper`:
   - Upside-down (`z_ground ~ +1.2m`) check, startup gravity alignment `R_align`, leg-FK `h_0` origin,
     robot/held-box self-point cropping (`blind >= 0.5m` + FK), and 10Hz `T_W_torso -> target_obj_b`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import depth_native
from .kinematics_np import (
    LIVOX_MID360_EXT_T_IMU,
    OnboardKinematicsState,
    R_LINK_FROM_OPTICAL,
    T_TORSO_D435_LINK,
    T_TORSO_MID360_LINK,
    T_TORSO_MID360_RAW_INVERTED,
    build_d435_optical_to_torso,
    gravity_alignment_rotmat,
    invert_se3,
    make_se3,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    rotmat_to_rpy_np,
    rpy_to_rotmat_np,
    subtract_frame_transforms_np,
    sugar_rot6d_from_rotmat_np,
)


# -----------------------------------------------------------------------------
# Camera Intrinsics & Depth Deprojection
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class DepthIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fovy(cls, width: int = 424, height: int = 240, fovy_deg: float = 58.0) -> "DepthIntrinsics":
        """Construct pinhole intrinsics matching MuJoCo OpenGL `<camera fovy='58'/>` (424x240 -> 88.2°x58°)."""
        fy = (0.5 * float(height)) / math.tan(0.5 * math.radians(float(fovy_deg)))
        fx = fy
        # OpenGL pixel centers sit at (u + 0.5, v + 0.5), so principal point in 0-based index is (W-1)/2, (H-1)/2
        cx = 0.5 * (float(width) - 1.0)
        cy = 0.5 * (float(height) - 1.0)
        return cls(width=int(width), height=int(height), fx=fx, fy=fy, cx=cx, cy=cy)


def deproject_depth_to_optical_points(
    depth_m: np.ndarray,
    intr: DepthIntrinsics,
    *,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 2.40,
    border_crop_px: int = 3,
    height_band: tuple[np.ndarray, float, float] | None = None,
) -> np.ndarray:
    """Deproject depth to optical XYZ (+Z forward, +X right, +Y down).

    Optional height_band is (optical up vector, low, high) relative to the camera.
    """
    H, W = depth_m.shape[:2]
    b = max(0, int(border_crop_px))
    s = max(1, int(stride))
    sub = depth_m[b : H - b : s, b : W - b : s]
    if height_band is not None:
        up, low, high = height_band
        points = depth_native.project(sub, (intr.fx, intr.fy, intr.cx-b, intr.cy-b, s,
                                            min_depth_m, max_depth_m, *up, low-1e-6, high+1e-6))
        if points is not None:
            return points
    valid = np.isfinite(sub) & (sub >= min_depth_m) & (sub <= max_depth_m)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)

    vs = np.arange(b, H - b, s, dtype=np.float64) - intr.cy
    us = np.arange(b, W - b, s, dtype=np.float64) - intr.cx
    if height_band is not None:
        # Project just the vertical component first. Both the tracking and
        # ground-recovery windows are included. Exact XYZ checks follow.
        up, low, high = height_band
        height = (up[0] / intr.fx) * us + ((up[1] / intr.fy) * vs + up[2])[:, None]
        np.multiply(height, sub, out=height, where=valid)
        valid &= (height >= low - 1e-6) & (height <= high + 1e-6)
    rows, cols = np.nonzero(valid)
    z = sub[rows, cols].astype(np.float64)
    x = us[cols] * z / intr.fx
    y = vs[rows] * z / intr.fy
    return np.column_stack([x, y, z])


# -----------------------------------------------------------------------------
# Zero-Tool Ground Plane Extrinsic Self-Check (Section 3.2 / Review Item #10)
# -----------------------------------------------------------------------------

@dataclass
class GroundCalibrationReport:
    valid: bool
    num_inliers: int
    measured_floor_z_in_g_torso: float
    fk_floor_z_in_g_torso: float
    height_error_m: float
    tilt_error_deg: float
    suggested_delta_roll_rad: float
    suggested_delta_pitch_rad: float
    tilt_corrected_height_error_m: float = 0.0
    recommended_calib_delta_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


def calibrate_d435_from_ground_plane(
    depth_m: np.ndarray,
    intr: DepthIntrinsics,
    kin: OnboardKinematicsState,
    T_torso_from_opt: np.ndarray | None = None,
    *,
    nominal_link: np.ndarray = T_TORSO_D435_LINK,
    ransac_iters: int = 80,
    inlier_thresh_m: float = 0.015,
    seed: int = 42,
) -> GroundCalibrationReport:
    """Compare RANSAC ground plane from raw depth against 500Hz `pelvis IMU + leg/waist FK` floor prediction."""
    T_t_opt = build_d435_optical_to_torso() if T_torso_from_opt is None else np.asarray(T_torso_from_opt, dtype=np.float64)
    pts_opt = deproject_depth_to_optical_points(depth_m, intr, stride=3, min_depth_m=0.35, max_depth_m=2.20)
    if pts_opt.shape[0] < 100:
        return GroundCalibrationReport(False, 0, 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    pts_torso = (pts_opt @ T_t_opt[:3, :3].T) + T_t_opt[:3, 3]
    pts_gt = pts_torso @ kin.R_g_torso.T

    # Candidate ground region: near predicted FK floor height (+/- 12 cm)
    cand_mask = np.abs(pts_gt[:, 2] - kin.z_floor_in_g_torso) < 0.12
    cand = pts_gt[cand_mask]
    if cand.shape[0] < 80:
        return GroundCalibrationReport(False, int(cand.shape[0]), 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(0, dtype=np.int64)
    n_pts = cand.shape[0]

    for _ in range(ransac_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = cand[idx[0]], cand[idx[1]], cand[idx[2]]
        n_vec = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n_vec))
        if nn < 1e-8:
            continue
        n_vec /= nn
        if n_vec[2] < 0.0:
            n_vec = -n_vec
        if n_vec[2] < 0.85:
            continue
        dists = np.abs((cand - p0) @ n_vec)
        inl = np.flatnonzero(dists < inlier_thresh_m)
        if inl.size > best_inliers.size:
            best_inliers = inl

    if best_inliers.size < 60:
        return GroundCalibrationReport(False, int(best_inliers.size), 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    inl_pts = cand[best_inliers]
    centroid = np.mean(inl_pts, axis=0)
    _, _, vh = np.linalg.svd(inl_pts - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0.0:
        normal = -normal

    tilt_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(normal[2])))))
    meas_z = float(centroid[2])
    h_err = meas_z - kin.z_floor_in_g_torso

    # Exact closed-form solution in the selected nominal mount frame (`T_TORSO_D435_LINK @ T_calib`):
    # Solve `R_g_torso @ R_torso_link @ Rz(cur_yaw) @ Ry(new_pitch) @ Rx(new_roll) @ R_link_opt @ n_opt == [0, 0, 1]`
    # while holding `cur_yaw` fixed (unobservable from a horizontal plane).
    R_torso_link = nominal_link[:3, :3]
    R_calib_cur = R_torso_link.T @ T_t_opt[:3, :3] @ R_LINK_FROM_OPTICAL.T
    cur_roll, cur_pitch, cur_yaw = rotmat_to_rpy_np(R_calib_cur)

    n_opt = (kin.R_g_torso @ T_t_opt[:3, :3]).T @ normal
    v = R_LINK_FROM_OPTICAL @ n_opt
    v_norm = float(np.linalg.norm(v))
    if v_norm > 1e-9:
        v = v / v_norm
    R_prefix = kin.R_g_torso @ R_torso_link @ rpy_to_rotmat_np(0.0, 0.0, cur_yaw)
    u = R_prefix.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

    rho = math.hypot(float(v[1]), float(v[2]))
    if rho > 1e-9:
        uy = max(-rho, min(rho, float(u[1])))
        wz_pos = math.sqrt(max(0.0, rho * rho - uy * uy))
        new_roll = math.atan2(wz_pos, uy) - math.atan2(float(v[2]), float(v[1]))
        new_roll = math.atan2(math.sin(new_roll), math.cos(new_roll))
    else:
        new_roll = cur_roll
    cr, sr = math.cos(new_roll), math.sin(new_roll)
    wx = float(v[0])
    wz = float(v[1]) * sr + float(v[2]) * cr
    new_pitch = math.atan2(wz * float(u[0]) - wx * float(u[2]), float(u[0]) * wx + float(u[2]) * wz)

    d_roll = math.atan2(math.sin(new_roll - cur_roll), math.cos(new_roll - cur_roll))
    d_pitch = math.atan2(math.sin(new_pitch - cur_pitch), math.cos(new_pitch - cur_pitch))

    # Reproject the same inliers with tilt removed so lever-arm pitch no longer masquerades as height offset.
    R_t_opt_fixed = R_torso_link @ rpy_to_rotmat_np(new_roll, new_pitch, cur_yaw) @ R_LINK_FROM_OPTICAL
    inl_pts_opt = pts_opt[cand_mask][best_inliers]
    fixed_z_gt = ((inl_pts_opt @ R_t_opt_fixed.T) + T_t_opt[:3, 3]) @ kin.R_g_torso[2]
    corrected_h_err = float(np.mean(fixed_z_gt)) - kin.z_floor_in_g_torso
    rec_deg = (
        round(math.degrees(new_roll), 4),
        round(math.degrees(new_pitch), 4),
        round(math.degrees(cur_yaw), 4),
    )

    return GroundCalibrationReport(
        valid=True,
        num_inliers=int(best_inliers.size),
        measured_floor_z_in_g_torso=meas_z,
        fk_floor_z_in_g_torso=kin.z_floor_in_g_torso,
        height_error_m=h_err,
        tilt_error_deg=tilt_err_deg,
        suggested_delta_roll_rad=float(d_roll),
        suggested_delta_pitch_rad=float(d_pitch),
        tilt_corrected_height_error_m=corrected_h_err,
        recommended_calib_delta_rpy_deg=rec_deg,
    )


# -----------------------------------------------------------------------------
# Pure-Depth 3D Box Estimator (Top-Face minAreaRect + L-Shape Fallback)
# -----------------------------------------------------------------------------

@dataclass
class BoxDetectionResult:
    valid: bool
    obj_pos_b: np.ndarray        # (3,) in `torso_link` at capture instant
    obj_quat_b: np.ndarray       # (4,) `wxyz` in `torso_link` at capture instant
    obj_ori_6d: np.ndarray       # (6,) SUGAR column-6D in `torso_link`
    confidence: float            # [0, 1]
    num_cluster_points: int
    mode: str                    # "top_rect" | "side_lshape" | "none"
    R_g_torso_at_capture: np.ndarray | None = None
    capture_sec: float | None = None
    side_rest_center_z_m: float | None = None
    roi_fraction: float = 1.0  # Fraction of pixels on an accepted local search, 1 for full-frame.


def _cluster_2d_points(xy: np.ndarray, radius_m: float = 0.045, min_pts: int = 25) -> list[np.ndarray]:
    """Fast C-level 2D connected-component Euclidean clustering via `cKDTree.sparse_distance_matrix`."""
    n = xy.shape[0]
    if n < min_pts:
        return []
    if n > 1200:
        step = max(1, n // 1200)
        xy = xy[::step]

    tree = cKDTree(xy)
    adj = tree.sparse_distance_matrix(tree, max_distance=float(radius_m), output_type="coo_matrix")
    n_comp, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels, minlength=n_comp)
    return [xy[labels == cid] for cid in np.flatnonzero(counts >= min_pts)]


def _ordered_labels(labels: np.ndarray) -> np.ndarray:
    """Stable cluster scoring needs consecutive IDs in order of first appearance."""
    _, first, ids = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[ids]


def _neighbor_distances_sq(points: np.ndarray) -> np.ndarray:
    # Match the KD-tree's x, y, z summation order, even at exactly 55 mm.
    delta = np.diff(points, axis=0)
    x2, y2, z2 = np.square(delta).T
    return x2 + y2 + z2


def _radius_labels(points: np.ndarray) -> np.ndarray:
    """Exact 55 mm components, in first-point order, for raster-ordered depth samples."""
    radius = 0.055
    native = depth_native.label(points, radius)
    if native is not None:
        return native
    max_breaks = 384  # bound the adjacency matrices used for chains

    def find_breaks(p):
        return np.flatnonzero(_neighbor_distances_sq(p) > radius**2) + 1

    breaks = find_breaks(points)
    if len(breaks) <= max_breaks:
        return _chain_labels(points, breaks, radius)

    # Interleaved surfaces: group points by 31.25 mm cells (diagonal < 55 mm).
    # Only their traversal order changes. Do not replace any point by a centroid.
    order = np.lexsort(np.floor(points.T * 32.0))
    ordered = points[order]
    breaks = find_breaks(ordered)
    if len(breaks) <= max_breaks:
        labels = np.empty(len(points), dtype=np.int32)
        labels[order] = _chain_labels(ordered, breaks, radius)
        return _ordered_labels(labels)

    # Highly scattered points: retain the original sparse radius graph.
    tree = cKDTree(points)
    graph = tree.sparse_distance_matrix(tree, max_distance=radius, output_type="coo_matrix")
    return connected_components(graph, directed=False)[1]


def _chain_labels(points: np.ndarray, breaks: np.ndarray, radius: float) -> np.ndarray:
    """Contract connected chains, retaining every point for possible interior links."""
    r2 = radius * radius
    n = len(points)
    if not len(breaks):
        return np.zeros(n, dtype=np.int32)
    starts = np.r_[0, breaks]
    stops = np.r_[breaks, n]
    first, last = points[starts], points[stops - 1]
    # A continuous surface usually links each scanline to the next.
    if np.all((_neighbor_distances_sq(first) <= r2) | (_neighbor_distances_sq(last) <= r2)):
        return np.zeros(n, dtype=np.int32)
    edges = cdist(first, first, "sqeuclidean") <= r2
    edges |= cdist(last, last, "sqeuclidean") <= r2
    count, labels = connected_components(csr_matrix(edges), directed=False)
    if count == 1:
        return np.zeros(n, dtype=np.int32)

    # Endpoints alone cannot exclude a contact. Skip a pair only if already
    # joined or if its bounding boxes are separated along at least one axis.
    lo = np.minimum.reduceat(points, starts, axis=0)
    hi = np.maximum.reduceat(points, starts, axis=0)
    possible = labels[:, None] != labels
    for k in range(3):
        close = lo[:, k, None] - hi[:, k] <= radius
        possible &= close & close.T
    left, right = np.nonzero(np.triu(possible, 1))
    for i, j in zip(left, right):
        if labels[i] == labels[j]:
            continue
        a = points[starts[i]:stops[i]]
        b = points[starts[j]:stops[j]]
        if np.min(cdist(a, b, "sqeuclidean")) <= r2:
            labels[labels == labels[j]] = labels[i]
    if len(left):
        labels = _ordered_labels(labels)
    return np.repeat(labels, stops - starts)


class DepthBoxEstimator:
    """Zero-tag pure-depth box pose estimator directly in `torso_link` frame (no LIO round-trip)."""

    MAX_LOCK_STEP_M = 0.12  # Reject jumps to a different object after semantic pickup acquisition.

    def __init__(
        self,
        box_dims_xyz: tuple[float, float, float] = (0.34, 0.30, 0.28),
        T_torso_from_opt: np.ndarray | None = None,
        *,
        stride: int = 2,
        arm_filter_radius_m: float = 0.088,
        work_x_range: tuple[float, float] = (0.18, 2.05),
        work_y_limit: float = 0.95,
    ) -> None:
        self.lx = float(box_dims_xyz[0])
        self.ly = float(box_dims_xyz[1])
        self.lz = float(box_dims_xyz[2])
        self.T_torso_opt = build_d435_optical_to_torso() if T_torso_from_opt is None else np.asarray(T_torso_from_opt, dtype=np.float64)
        self.stride = int(stride)
        # Allow rotation, a full accepted one-frame motion and a cluster-radius halo.
        pad = self.MAX_LOCK_STEP_M + 0.055
        xy = math.hypot(self.lx, self.ly) / 2 + pad
        z = self.lz / 2 + pad
        self._roi_offsets = np.array([(i, j, k) for i in (-xy, xy) for j in (-xy, xy)
                                      for k in (-z, z)], dtype=np.float64)
        self.arm_filter_radius_sq = float(arm_filter_radius_m) ** 2
        self.work_x_range = (float(work_x_range[0]), float(work_x_range[1]))
        self.work_y_limit = float(work_y_limit)

    def side_rest_center_z(self, top_height: float, face_xy: np.ndarray) -> float | None:
        """Check both the exposed face and the height before inferring a box on its side."""
        for height, width in ((self.lx, self.ly), (self.ly, self.lx)):
            if abs(top_height - height) > 0.012 or abs(height - self.lz) < 0.015:
                continue
            spans = sorted(cv2.minAreaRect(face_xy.astype(np.float32))[1])
            if max(abs(a - b) for a, b in zip(spans, sorted((width, self.lz)))) <= 0.018:
                return top_height - 0.5 * height
        return None

    def _filter_self_arms_in_torso(self, pts_torso: np.ndarray, arm_spheres_torso: np.ndarray) -> np.ndarray:
        """Remove points belonging to the robot's own arms/wrists/rubber hands + torso chest column."""
        if pts_torso.shape[0] == 0:
            return pts_torso
        # 1. Core torso/pelvis cylinder exclusion (`x < 0.13m` and `|y| < 0.17m`)
        keep = ~((pts_torso[:, 0] < 0.13) & (np.abs(pts_torso[:, 1]) < 0.17))
        if arm_spheres_torso.shape[0] == 0:
            return pts_torso[keep]

        # 2. Sphere + forearm segment midpoint exclusion around all arm FK joints/palms
        # Interpolate midpoints along left (0..3, 8) and right (4..7, 9) kinematic chains so forearms don't leak
        centers = [arm_spheres_torso]
        if arm_spheres_torso.shape[0] >= 10:
            l_chain = arm_spheres_torso[[0, 1, 2, 3, 8]]
            r_chain = arm_spheres_torso[[4, 5, 6, 7, 9]]
            centers.append(0.5 * (l_chain[:-1] + l_chain[1:]))
            centers.append(0.5 * (r_chain[:-1] + r_chain[1:]))
        all_c = np.vstack(centers)  # (M, 3)
        if not np.isfinite(all_c).all():
            return pts_torso[:0]

        # Reject only points inside a sphere. Bound the exact distance work to
        # their combined envelope, preserving the original order and radius.
        radius = math.sqrt(self.arm_filter_radius_sq) + 1e-12  # conservative bounds, exact test below
        lo, hi = all_c.min(axis=0) - radius, all_c.max(axis=0) + radius
        x, y, z = pts_torso.T
        near = (keep & (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
                & (z >= lo[2]) & (z <= hi[2]))
        if near.any():
            dist_sq = cdist(all_c, pts_torso[near], "sqeuclidean")
            keep[near] = dist_sq.min(axis=0) > self.arm_filter_radius_sq
        return pts_torso[keep]

    def _fit_known_box_xy(
        self,
        xy: np.ndarray,
        cam_xy_gt: np.ndarray,
        *,
        is_top_face: bool,
        bottom_clipped: bool = False,
        prior_yaw_gt: float | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Fit known `(lx, ly)` rectangle in gravity-aligned XY plane, compensating partial/frustum occlusion.

        Returns `(center_xy, yaw_rad, score_in_0_1)`.
        """
        pts32 = xy.astype(np.float32)
        (cx_r, cy_r), (w_r, h_r), angle_deg = cv2.minAreaRect(pts32)
        w_max = max(float(w_r), float(h_r))
        w_min = min(float(w_r), float(h_r))

        # Fast path: complete top rectangle cleanly visible (tight +/-3.5cm tolerance around true box dims
        # so arm-occluded or border-clipped tops NEVER bypass boundary completion and jump toward robot!)
        nom_max = max(self.lx, self.ly)
        nom_min = min(self.lx, self.ly)
        if (
            is_top_face
            and (not bottom_clipped)
            and (abs(w_max - nom_max) <= 0.035)
            and (abs(w_min - nom_min) <= 0.035)
        ):
            th_base = math.radians(float(angle_deg))
            # OpenCV `minAreaRect`: `w_r` corresponds to axis `[cos(th), sin(th)]`, `h_r` to `[-sin(th), cos(th)]`
            yaw = th_base if w_r >= h_r else (th_base + 0.5 * math.pi)
            # Refine center with symmetric p2/p98 quantiles along `yaw` so single edge outliers cannot shift center
            c, s = math.cos(yaw), math.sin(yaw)
            u = c * xy[:, 0] + s * xy[:, 1]
            v = -s * xy[:, 0] + c * xy[:, 1]
            u_lo, u_hi = np.percentile(u, [2., 98.], overwrite_input=True)
            v_lo, v_hi = np.percentile(v, [2., 98.], overwrite_input=True)
            uc = 0.5 * float(u_lo + u_hi)
            vc = 0.5 * float(v_lo + v_hi)
            xc = c * uc - s * vc
            yc = s * uc + c * vc
            size_err = abs(w_max - nom_max) + abs(w_min - nom_min)
            conf = max(0.55, min(1.0, 1.0 - 2.5 * size_err))
            return np.array([xc, yc], dtype=np.float64), yaw, conf

        # Vectorized L-shape / camera-facing boundary inward half-extent search over theta in [0, pi/2)
        thetas = np.linspace(0.0, 0.5 * math.pi, 45, endpoint=False)
        cos_t = np.cos(thetas)  # (K,)
        sin_t = np.sin(thetas)  # (K,)
        U = np.outer(cos_t, xy[:, 0]) + np.outer(sin_t, xy[:, 1])   # (K, N)
        V = np.outer(-sin_t, xy[:, 0]) + np.outer(cos_t, xy[:, 1])  # (K, N)

        use_far_edge = is_top_face and bottom_clipped
        if use_far_edge:
            u_lo, u_hi = np.percentile(U, [2., 98.], axis=1)
            v_lo, v_hi = np.percentile(V, [2., 98.], axis=1)
            ray = np.mean(xy, axis=0) - cam_xy_gt
            ray /= max(float(np.linalg.norm(ray)), 1e-6)
            u_fwd = np.abs(cos_t * ray[0] + sin_t * ray[1])
            v_fwd = np.abs(-sin_t * ray[0] + cos_t * ray[1])
            w_lat_u = np.maximum(0.0, 1.0 - 2.0 * u_fwd)
            w_lat_v = np.maximum(0.0, 1.0 - 2.0 * v_fwd)
        else:
            u_lo, u_hi = np.percentile(U, [3., 97.], axis=1)
            v_lo, v_hi = np.percentile(V, [3., 97.], axis=1)
        span_u = u_hi - u_lo
        span_v = v_hi - v_lo

        u_cam = cos_t * cam_xy_gt[0] + sin_t * cam_xy_gt[1]
        v_cam = -sin_t * cam_xy_gt[0] + cos_t * cam_xy_gt[1]
        u_mid = 0.5 * (u_lo + u_hi)
        v_mid = 0.5 * (v_lo + v_hi)

        best_loss = 1e9
        best_center = np.array([cx_r, cy_r], dtype=np.float64)
        best_yaw = 0.0

        for assign_idx, (Lu, Lv, yaw_offset) in enumerate(
            ((self.lx, self.ly, 0.0), (self.ly, self.lx, 0.5 * math.pi))
        ):
            # Penalize spans exceeding physical box dimensions + 5cm margin
            over_pen = np.maximum(0.0, span_u - (Lu + 0.045)) + np.maximum(0.0, span_v - (Lv + 0.045))

            # A clipped top loses its camera-facing edge at the image boundary.
            if use_far_edge:
                uc_from_edge = np.where(u_cam <= u_mid, u_hi - 0.5 * Lu, u_lo + 0.5 * Lu)
                vc_from_edge = np.where(v_cam <= v_mid, v_hi - 0.5 * Lv, v_lo + 0.5 * Lv)
                uc = np.where((span_u >= 0.94 * Lu) | (u_fwd <= 0.25), u_mid, uc_from_edge)
                vc = np.where((span_v >= 0.94 * Lv) | (v_fwd <= 0.25), v_mid, vc_from_edge)
            else:
                uc_from_edge = np.where(u_cam <= u_mid, u_lo + 0.5 * Lu, u_hi - 0.5 * Lu)
                vc_from_edge = np.where(v_cam <= v_mid, v_lo + 0.5 * Lv, v_hi - 0.5 * Lv)
                uc = np.where(span_u >= 0.86 * Lu, u_mid, uc_from_edge)
                vc = np.where(span_v >= 0.86 * Lv, v_mid, vc_from_edge)

            if is_top_face:
                # Top-face points lie INSIDE rectangle `|U - uc| <= Lu/2, |V - vc| <= Lv/2` with sharp boundary fit
                out_u = np.maximum(0.0, np.abs(U - uc[:, None]) - 0.5 * Lu)
                out_v = np.maximum(0.0, np.abs(V - vc[:, None]) - 0.5 * Lv)
                loss = np.mean(out_u + out_v, axis=1) + 0.20 * (span_u + span_v) * 0.0 + 2.0 * over_pen
                # Prefer tight bounding area among valid orientations
                loss = loss + 0.15 * (np.maximum(span_u, Lu) * np.maximum(span_v, Lv))
                if use_far_edge:
                    # The visible lateral width distinguishes the two axis assignments.
                    loss += 0.25 * (w_lat_u * np.abs(span_u - Lu) + w_lat_v * np.abs(span_v - Lv))
                    if prior_yaw_gt is not None:
                        loss += 0.06 * (1.0 - np.cos(2.0 * ((thetas + yaw_offset) - prior_yaw_gt)))
                    else:
                        loss += 0.05 * (span_u + span_v)
            else:
                # Side-face points lie ON the perimeter `max(|U-uc|-Lu/2, |V-vc|-Lv/2) == 0`
                du = np.abs(np.abs(U - uc[:, None]) - 0.5 * Lu)
                dv = np.abs(np.abs(V - vc[:, None]) - 0.5 * Lv)
                on_u_wall = np.abs(V - vc[:, None]) <= (0.5 * Lv + 0.03)
                on_v_wall = np.abs(U - uc[:, None]) <= (0.5 * Lu + 0.03)
                d_edge = np.minimum(
                    np.where(on_u_wall, du, du + 0.2),
                    np.where(on_v_wall, dv, dv + 0.2),
                )
                # Disambiguate `0.34 vs 0.30` when a full side width is visible
                span_match = np.minimum(np.abs(span_u - Lu), np.abs(span_v - Lv))
                loss = np.mean(d_edge, axis=1) + 0.25 * span_match + 2.0 * over_pen

            k_best = int(np.argmin(loss))
            if float(loss[k_best]) < best_loss:
                best_loss = float(loss[k_best])
                th = float(thetas[k_best])
                c, s = math.cos(th), math.sin(th)
                best_center = np.array(
                    [c * float(uc[k_best]) - s * float(vc[k_best]), s * float(uc[k_best]) + c * float(vc[k_best])],
                    dtype=np.float64,
                )
                best_yaw = th + yaw_offset

        conf = max(0.0, min(0.92, 1.0 - 4.0 * best_loss))
        return best_center, best_yaw, conf

    def _tracking_window(self, intr, kin, center):
        """Project the gravity-aligned search volume; retain full-frame pixel phase."""
        rot, origin = self.T_torso_opt[:3, :3], self.T_torso_opt[:3, 3]
        corners = (self._roi_offsets @ kin.R_g_torso + (center - origin)) @ rot
        if not np.isfinite(corners).all() or corners[:, 2].min() <= 0.01:
            return None
        uv = corners[:, :2] / corners[:, 2:3]
        uv *= (intr.fx, intr.fy)
        uv += (intr.cx, intr.cy)
        # detect() crops three border pixels. Round the origin down to an exact
        # stride multiple and extend both edges so this crop loses no ROI samples.
        stride = max(1, self.stride)
        lo = np.maximum(0, np.floor((uv.min(0)-4)/stride)*stride)
        hi = np.minimum((intr.width, intr.height), np.ceil(uv.max(0)+5))
        if (hi <= lo).any() or np.prod(hi-lo) >= 0.9*intr.width*intr.height:
            return None
        return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])

    def track(self, depth_m, intr, kin, focus, prev_obj_pos_b=None):
        """Only after semantic confirmation. Never accept an unconstrained recovery."""
        center = focus.obj_pos_b if prev_obj_pos_b is None else prev_obj_pos_b
        R_gt_f = kin.R_g_torso @ quat_to_rotmat_np(focus.obj_quat_b)
        prior_yaw = math.atan2(float(R_gt_f[1, 0]), float(R_gt_f[0, 0]))
        roi = self._tracking_window(intr, kin, center)
        if roi is not None:
            x0, y0, x1, y1 = roi
            local = DepthIntrinsics(x1-x0, y1-y0, intr.fx, intr.fy, intr.cx-x0, intr.cy-y0)
            det = self.detect(
                depth_m[y0:y1, x0:x1], local, kin, prev_obj_pos_b=prev_obj_pos_b,
                full_bottom_margin_px=int(depth_m.shape[0] - y1),
                prior_yaw_gt=prior_yaw,
            )
            if (det.valid and det.confidence >= 0.35
                    and np.linalg.norm(det.obj_pos_b-center) <= self.MAX_LOCK_STEP_M):
                det.roi_fraction = (x1 - x0) * (y1 - y0) / depth_m.size
                return det
        # Original search for out-of-view, clipped, ambiguous or lost targets.
        det = self.detect(depth_m, intr, kin, prev_obj_pos_b=prev_obj_pos_b, prior_yaw_gt=prior_yaw)
        if det.valid and np.linalg.norm(det.obj_pos_b-center) <= self.MAX_LOCK_STEP_M:
            return det
        return self.detect(depth_m, intr, kin, prev_obj_pos_b=prev_obj_pos_b,
                           locked_box=focus, prior_yaw_gt=prior_yaw)

    def detect(
        self,
        depth_m: np.ndarray,
        intr: DepthIntrinsics,
        kin: OnboardKinematicsState,
        *,
        prev_obj_pos_b: np.ndarray | None = None,
        locked_box: BoxDetectionResult | None = None,
        full_bottom_margin_px: int = 0,
        prior_yaw_gt: float | None = None,
    ) -> BoxDetectionResult:
        """Estimate `(obj_pos_b, obj_quat_b, obj_ori_6d)` directly in `torso_link` from a single depth frame."""
        empty = BoxDetectionResult(
            valid=False,
            obj_pos_b=np.zeros(3, dtype=np.float64),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            confidence=0.0,
            num_cluster_points=0,
            mode="none",
        )

        prev_gt = (kin.R_g_torso @ np.asarray(prev_obj_pos_b, dtype=np.float64)) if prev_obj_pos_b is not None else None
        prev_xy_gt = prev_gt[:2] if prev_gt is not None else None
        floor_hi = self.lz + 0.08
        z_lo, z_hi = 0.045, floor_hi
        if prev_gt is not None:
            expected = max(0.5 * self.lz, float(prev_gt[2] - kin.z_floor_in_g_torso))
            z_lo = max(0.045, expected - 0.5 * self.lz - 0.12)
            z_hi = min(1.05, expected + 0.5 * self.lz + 0.14)

        rot, trans = self.T_torso_opt[:3, :3], self.T_torso_opt[:3, 3]
        up = kin.R_g_torso[2]
        cam_height = float(up @ trans) - kin.z_floor_in_g_torso
        band = (up @ rot, 0.045 - cam_height, max(floor_hi, z_hi) - cam_height)
        pts_opt = deproject_depth_to_optical_points(depth_m, intr, stride=self.stride, height_band=band)
        if len(pts_opt) < 30:
            return empty
        arms = kin.arm_sphere_centers_torso
        pts_torso = self._filter_self_arms_in_torso(pts_opt @ rot.T + trans, arms)
        if len(pts_torso) < 30:
            return empty
        if pts_torso.shape[0] < 35:
            # The original 35-point validity gate counts even off-height points.
            full = deproject_depth_to_optical_points(depth_m, intr, stride=self.stride)
            if len(self._filter_self_arms_in_torso(full @ rot.T + trans, arms)) < 35:
                return empty

        # Transform into 500Hz gravity-aligned torso frame (+Z strictly vertical up) & compute height above floor
        pts_gt = pts_torso @ kin.R_g_torso.T
        z_above = pts_gt[:, 2] - kin.z_floor_in_g_torso

        in_work = (
            (pts_gt[:, 0] >= self.work_x_range[0])
            & (pts_gt[:, 0] <= self.work_x_range[1])
            & (np.abs(pts_gt[:, 1]) <= self.work_y_limit)
        )
        if locked_box is not None:
            # Crop before clustering: nearby cartons can be closer than the 55 mm cluster radius.
            focus_gt = kin.R_g_torso @ (locked_box.obj_pos_b if prev_obj_pos_b is None else prev_obj_pos_b)
            axes = kin.R_g_torso @ quat_to_rotmat_np(locked_box.obj_quat_b)
            local_xy = (pts_gt[:, :2] - focus_gt[:2]) @ axes[:2, :2]
            in_work &= (np.abs(local_xy[:, 0]) <= self.lx / 2 + 0.01) & (np.abs(local_xy[:, 1]) <= self.ly / 2 + 0.01)
        pts_gt = pts_gt[in_work]
        z_above = z_above[in_work]
        if pts_gt.shape[0] < 30:
            return empty

        # Robot body origin in gravity-aligned torso XY is `(0, 0)` (always behind the front box face even when head pitches 80° over box!)
        ref_origin_xy = np.zeros(2, dtype=np.float64)

        def _pick_best_cluster_3d(pts_sub: np.ndarray, min_pts: int = 30, max_span: float = 0.52) -> np.ndarray | None:
            if pts_sub.shape[0] < min_pts:
                return None
            if pts_sub.shape[0] > 1400:
                step = max(1, pts_sub.shape[0] // 1400)
                pts_sub = pts_sub[::step]
            labels = _radius_labels(pts_sub)
            counts = np.bincount(labels)
            clusters_idx = [pts_sub[labels == cid] for cid in np.flatnonzero(counts >= min_pts)]

            valid_c: list[tuple[float, np.ndarray]] = []
            for cl in clusters_idx:
                ext_xy = np.ptp(cl[:, :2], axis=0)
                if float(np.max(ext_xy)) > max_span or float(np.max(ext_xy)) < 0.09:
                    continue
                cen_xy = np.mean(cl[:, :2], axis=0)
                if prev_xy_gt is not None:
                    dist_cost = float(np.linalg.norm(cen_xy - prev_xy_gt))
                    if dist_cost > 0.42:
                        continue
                    score = -dist_cost + 0.0005 * cl.shape[0]
                else:
                    score = float(cl.shape[0]) - 0.15 * float(np.linalg.norm(cen_xy))
                valid_c.append((score, cl))
            if not valid_c:
                return None
            valid_c.sort(key=lambda item: item[0], reverse=True)
            return valid_c[0][1]

        cand_pts = pts_gt[(z_above >= z_lo) & (z_above <= z_hi)]
        box_3d = _pick_best_cluster_3d(cand_pts, min_pts=30)
        if box_3d is None and prev_gt is not None:
            # Wide recovery window if box dropped back to floor
            cand_pts = pts_gt[(z_above >= 0.045) & (z_above <= floor_hi)]
            box_3d = _pick_best_cluster_3d(cand_pts, min_pts=30)
        if box_3d is None:
            return empty

        z_top_95 = float(np.percentile(box_3d[:, 2], 95.0))
        top_slice = box_3d[box_3d[:, 2] >= (z_top_95 - 0.045)]
        if top_slice.shape[0] >= 28:
            is_top = True
            fit_xy = top_slice[:, :2]
            z_center_gt = float(np.median(top_slice[:, 2])) - 0.5 * self.lz
        else:
            is_top = False
            fit_xy = box_3d[:, :2]
            z_center_gt = max(kin.z_floor_in_g_torso + 0.5 * self.lz, z_top_95 - 0.5 * self.lz)

        if prev_gt is None:
            # Startup requires positive evidence for a full grounded box.
            spans = sorted(cv2.minAreaRect(fit_xy.astype(np.float32))[1])
            if (not is_top or abs(z_center_gt - kin.z_floor_in_g_torso - 0.5 * self.lz) > 0.045
                    or max(abs(a - b) for a, b in zip(spans, sorted((self.lx, self.ly)))) > 0.065):
                return empty
        bottom_clipped = False
        if is_top and prev_gt is not None:
            pts_t = top_slice @ kin.R_g_torso
            pts_opt = (pts_t - trans) @ rot
            vs_px = pts_opt[:, 1] / np.maximum(pts_opt[:, 2], 1e-6) * intr.fy + intr.cy
            v_full_bottom = (intr.height - 1) + max(0, int(full_bottom_margin_px))
            s = max(1, self.stride)
            # Allow for the three-pixel projection border and sampling phase.
            bottom_clipped = bool(
                float(np.max(vs_px)) >= v_full_bottom - (3 + s + 2)
                and float(np.min(vs_px)) > (3 + s + 4)
            )
        center_xy_gt, yaw_gt, conf = self._fit_known_box_xy(
            fit_xy, ref_origin_xy, is_top_face=is_top, bottom_clipped=bottom_clipped,
            prior_yaw_gt=prior_yaw_gt,
        )
        center_gt = np.array([center_xy_gt[0], center_xy_gt[1], z_center_gt], dtype=np.float64)
        if locked_box is not None and np.linalg.norm(center_gt - focus_gt) > self.MAX_LOCK_STEP_M:
            return empty
        R_gt_box = rpy_to_rotmat_np(0.0, 0.0, yaw_gt)

        pos_b = kin.R_g_torso.T @ center_gt
        R_b_box = kin.R_g_torso.T @ R_gt_box
        quat_b = rotmat_to_quat_np(R_b_box)
        ori_6d = sugar_rot6d_from_rotmat_np(R_b_box)

        return BoxDetectionResult(
            valid=True,
            obj_pos_b=pos_b,
            obj_quat_b=quat_b,
            obj_ori_6d=ori_6d,
            confidence=conf,
            num_cluster_points=int(fit_xy.shape[0]),
            mode="top_rect" if is_top else "side_lshape",
            R_g_torso_at_capture=kin.R_g_torso.copy(),
            side_rest_center_z_m=(
                self.side_rest_center_z(z_center_gt + 0.5 * self.lz - kin.z_floor_in_g_torso, fit_xy)
                if is_top and prev_gt is not None else None
            ),
        )


# -----------------------------------------------------------------------------
# Mid-360 / FAST-LIO2 World Coordinate Chain & Self-Point Cropping (Section 3.3)
# -----------------------------------------------------------------------------

class Mid360WorldMapper:
    """Complete `FAST-LIO2` raw frame -> upright ground world `W` (`z_W=0`) -> `torso_link` mapper."""

    def __init__(self, inverted_roll_pi: bool = True) -> None:
        self.inverted_roll_pi = bool(inverted_roll_pi)
        self.T_torso_mid_raw = T_TORSO_MID360_RAW_INVERTED if self.inverted_roll_pi else T_TORSO_MID360_LINK
        self.T_mid_raw_torso = invert_se3(self.T_torso_mid_raw)
        self.T_W_from_Wlio = np.eye(4, dtype=np.float64)
        self.is_calibrated = False
        self.livox_imu_ext_t = LIVOX_MID360_EXT_T_IMU.copy()

    @staticmethod
    def check_raw_pointcloud_upside_down(points_mid_raw: np.ndarray) -> dict[str, Any]:
        """Verify physical upside-down (`Roll=180°`) mounting and report ground-plane pitch tilt in `mid_raw`."""
        pts = np.asarray(points_mid_raw, dtype=np.float64)
        far = pts[np.linalg.norm(pts[:, :2], axis=1) > 1.1]
        if far.shape[0] < 30:
            return {"valid": False, "is_inverted": False, "dominant_ground_z_m": 0.0}
        z_p90 = float(np.percentile(far[:, 2], 90.0))
        z_p10 = float(np.percentile(far[:, 2], 10.0))
        is_inv = (z_p90 > 0.85) and (abs(z_p90) > abs(z_p10) or z_p10 > -0.60)
        dom_z = z_p90 if is_inv else z_p10
        out: dict[str, Any] = {
            "valid": True,
            "is_inverted": bool(is_inv),
            "dominant_ground_z_m": dom_z,
        }
        # Estimate ground plane normal (pointing toward robot +Z_up) to verify +2.3 deg vs -2.3 deg mount tilt on site.
        gnd = far[np.abs(far[:, 2] - dom_z) <= 0.12]
        if gnd.shape[0] >= 30:
            centered = gnd[:, :3] - np.mean(gnd[:, :3], axis=0)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            n_raw = vh[-1].copy()
            if is_inv and n_raw[2] > 0.0:
                n_raw = -n_raw
            elif (not is_inv) and n_raw[2] < 0.0:
                n_raw = -n_raw
            # Under `T_TORSO_MID360_RAW_INVERTED = Ry(+theta) @ Rx(pi)`, world +Z maps to `[-sin(theta), 0, -cos(theta)]`.
            if is_inv:
                pitch_urdf_deg = math.degrees(math.atan2(-float(n_raw[0]), -float(n_raw[2])))
                roll_urdf_deg = math.degrees(math.atan2(float(n_raw[1]), -float(n_raw[2])))
                n_torso = T_TORSO_MID360_RAW_INVERTED[:3, :3] @ n_raw
            else:
                pitch_urdf_deg = math.degrees(math.atan2(-float(n_raw[0]), float(n_raw[2])))
                roll_urdf_deg = math.degrees(math.atan2(float(n_raw[1]), float(n_raw[2])))
                n_torso = T_TORSO_MID360_LINK[:3, :3] @ n_raw
            residual_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_torso[2])))))
            out.update(
                {
                    "ground_inliers": int(gnd.shape[0]),
                    "ground_normal_mid_raw": [round(float(v), 5) for v in n_raw],
                    "measured_pitch_urdf_deg": round(pitch_urdf_deg, 3),
                    "measured_roll_urdf_deg": round(roll_urdf_deg, 3),
                    "residual_tilt_vs_urdf_deg": round(residual_tilt_deg, 3),
                }
            )
        return out

    def calibrate_startup_world(
        self,
        gravity_vec_in_wlio: np.ndarray,
        kin_init: OnboardKinematicsState,
        T_wlio_mid_raw_init: np.ndarray | None = None,
    ) -> np.ndarray:
        """Align `W_lio` (initial IMU frame at ~1.22m height) to level ground world `W` (`+Z_W` up, `z_W=0`, `+X_W` torso fwd)."""
        T_init = np.eye(4, dtype=np.float64) if T_wlio_mid_raw_init is None else np.asarray(T_wlio_mid_raw_init, dtype=np.float64)
        g_lio = np.asarray(gravity_vec_in_wlio, dtype=np.float64).reshape(3)
        up_in_wlio = -g_lio  # World +Z expressed in W_lio

        # Project initial `torso_link` +X forward axis into W_lio so +X_W faces initial robot heading
        T_wlio_torso0 = T_init @ self.T_mid_raw_torso
        torso_fwd_in_wlio = T_wlio_torso0[:3, :3] @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        R_align = gravity_alignment_rotmat(up_in_wlio, forward_hint_in_frame=torso_fwd_in_wlio)

        # Determine initial LiDAR origin height `h_0` above support foot sole via leg/waist FK
        p_torso0_w = R_align @ T_wlio_torso0[:3, 3]
        torso_height_above_floor = -float(kin_init.z_floor_in_g_torso)
        offset_w = np.array(
            [-p_torso0_w[0], -p_torso0_w[1], torso_height_above_floor - p_torso0_w[2]],
            dtype=np.float64,
        )
        self.T_W_from_Wlio = make_se3(R_align, offset_w)
        self.is_calibrated = True
        return self.T_W_from_Wlio.copy()

    def map_lio_pose_to_torso_world(self, T_wlio_from_mid_raw: np.ndarray) -> np.ndarray:
        """Convert 10Hz `FAST-LIO2` raw odometry `T_{W_lio <- mid_raw}` into `T_{W <- torso}`."""
        return self.T_W_from_Wlio @ np.asarray(T_wlio_from_mid_raw, dtype=np.float64) @ self.T_mid_raw_torso

    @staticmethod
    def project_world_target_to_torso(
        T_W_torso: np.ndarray,
        target_pos_w: Sequence[float] | np.ndarray,
        target_quat_w_wxyz: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project fixed world goal `(target_pos_w, target_quat_w)` into `torso_link` `(target_obj_pos_b, target_obj_ori_b)`."""
        torso_pos_w = T_W_torso[:3, 3]
        torso_quat_w = rotmat_to_quat_np(T_W_torso[:3, :3])
        return subtract_frame_transforms_np(
            torso_pos_w,
            torso_quat_w,
            np.asarray(target_pos_w, dtype=np.float64),
            np.asarray(target_quat_w_wxyz, dtype=np.float64),
        )

    def crop_self_and_box_points(
        self,
        points_mid_raw: np.ndarray,
        kin: OnboardKinematicsState | None = None,
        *,
        blind_radius_m: float = 0.55,
        holding_box: bool = False,
    ) -> np.ndarray:
        """Filter out near-field body (`blind >= 0.5m`), robot arms, and held box from Mid-360 scans before LIO."""
        pts = np.asarray(points_mid_raw, dtype=np.float64)
        if pts.shape[0] == 0:
            return pts
        r2 = np.sum(pts[:, :3] ** 2, axis=1)
        keep = r2 >= (float(blind_radius_m) ** 2)
        pts = pts[keep]
        if pts.shape[0] == 0:
            return pts

        # Transform remaining points to `torso_link` to crop lower body/arms/held box envelope
        pts_t = (pts[:, :3] @ self.T_torso_mid_raw[:3, :3].T) + self.T_torso_mid_raw[:3, 3]
        # Exclude robot torso/arms & front carried-box corridor (`x in [-0.25, 0.65], |y| < 0.38, z in [-0.68, 0.35]`)
        # while preserving surrounding floor points (`z_torso ~ -0.79m`) for FAST-LIO2 vertical Z constraint!
        x_max_crop = 0.65 if holding_box else 0.38
        in_self_box = (
            (pts_t[:, 0] >= -0.25)
            & (pts_t[:, 0] <= x_max_crop)
            & (np.abs(pts_t[:, 1]) <= 0.38)
            & (pts_t[:, 2] >= -0.68)
            & (pts_t[:, 2] <= 0.35)
        )
        keep_t = ~in_self_box

        if kin is not None and np.any(keep_t):
            rem_t = pts_t[keep_t]
            diff = rem_t[:, None, :] - kin.arm_sphere_centers_torso[None, :, :]
            arm_hit = np.min(np.sum(diff * diff, axis=-1), axis=1) < (0.11 ** 2)
            idx_kept = np.flatnonzero(keep_t)
            keep_t[idx_kept[arm_hit]] = False

        return pts[keep_t]
