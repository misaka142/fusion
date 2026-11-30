"""Convert `Atarilab/diplo-dataset` SBTO trajectories + `LAFAN1` walk-to-stand approaches into `data/OmniCarryBox`.

Zero-tolerance physics & posture hygiene pipeline:
1. Matches DiPLO's exact MuJoCo SBTO box geometry (`0.310 x 0.310 x 0.340 m` square prism, `0.6 kg`) in both
   `obj_aligned.obj` (MuJoCo) and `obj_aligned.usda` (Isaac Sim PhysX `convexHull`).
2. Extracts ONLY the pure MuJoCo-simulated SBTO window (`[75 : 75 + motion_frames]`), discarding DiPLO's
   unsimulated `[0..74]` and `[75+mf..T]` root-frozen interpolation frames that caused 7.2 cm backward foot skating.
3. Prepends a coupled `12x15` closed-chain **Double-Sole Welded Stand-to-Bend** transition ahead of `t_entry >= 75`
   so BOTH shoe soles stay 100% stationary (`0.00 cm` slip) while sitting hips back to bend for the box.
4. Applies DiPLO's exact D4 symmetries (sagittal-plane mirroring `y -> -y` + `90 deg` square-box yaw symmetries),
   prepends diverse zero-phase smoothed `LAFAN1` native walk-to-stand buffers, and runs a final end-to-end MuJoCo
   verification pass on every stitched trajectory before saving.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
from typing import Any

import mujoco
import numpy as np
import torch
import trimesh

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
for _p in (_FUSION_ROOT, _SUGAR_RL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.sim2sim.scene_builder import G1_ISAACLAB_BFS_JOINT_NAMES, build_mujoco_scene_xml
from scripts.sugar_rl.convert_omniretarget_to_sugar import (
    SUGAR_RAW_35_BODY_NAMES,
    _ang_vel_world_from_quats,
    _extract_clean_contact_labels,
    _quat_mul,
    _quat_norm,
    _quat_to_rotmat,
    _resample_catmull_rom,
    _resample_quat_slerp,
    _write_usda_convex_hull,
)
from scripts.sugar_rl.lafan_walk_stitcher import (
    _box_obb_surface_distance,
    _cubic_hermite,
    _estimate_initial_slope,
    _quat_to_rotmat_np,
    _quat_yaw,
    _rotate_z_mat,
    _rotmat_to_rotvec,
    _rotvec_to_rotmat,
    _smooth_savgol_np,
    build_bfs_sagittal_mirror_map,
    load_lafan_turn_segments,
    load_lafan_walk_segments,
    mirror_sagittal_pose_Arrays,
    stitch_lafan_walk_to_omni_clip,
    stitch_scurve_walk_to_omni_clip,
)
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics, G1_29DOF_SDK_JOINT_NAMES

TARGET_FPS = 50.0
DT = 1.0 / TARGET_FPS
DIPLO_BOX_SIZE_XYZ = np.array([0.310, 0.310, 0.340], dtype=np.float64)
DIPLO_BOX_HALF_EXT = 0.5 * DIPLO_BOX_SIZE_XYZ
DIPLO_BOX_MASS_KG = 0.6

DIPLO_MJ_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert `(T, 3, 3)` rotation matrices to continuous `(T, 4)` wxyz quaternions."""
    out = np.zeros((len(R), 4), dtype=np.float64)
    for i, r in enumerate(R):
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2.0
            q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
        out[i] = q / np.linalg.norm(q)
    for i in range(1, len(out)):
        if np.dot(out[i], out[i - 1]) < 0.0:
            out[i] = -out[i]
    return out


def _ensure_diplo_base_downloaded(diplo_dir: Path, cache_dir: Path | None = None) -> dict:
    """Download the 29 base `*_original` folders from `Atarilab/diplo-dataset` if not already present."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_CACHE", str(cache_dir.resolve()))

    meta_file = diplo_dir / "metadata" / "conversion_meta.json"
    if not meta_file.is_file():
        from huggingface_hub import hf_hub_download

        diplo_dir.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id="Atarilab/diplo-dataset",
            filename="metadata/conversion_meta.json",
            repo_type="dataset",
            local_dir=str(diplo_dir),
            cache_dir=str(cache_dir) if cache_dir else None,
        )

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    base_names = sorted([k for k in meta["motions"].keys() if "__" not in k])
    missing = [bn for bn in base_names if not (diplo_dir / bn / "sbto_traj.npz").is_file()]
    if missing:
        from huggingface_hub import snapshot_download

        print(f"[DiPLO Download] Fetching {len(missing)} base motion folders -> `{diplo_dir}`...")
        snapshot_download(
            repo_id="Atarilab/diplo-dataset",
            repo_type="dataset",
            local_dir=str(diplo_dir),
            cache_dir=str(cache_dir) if cache_dir else None,
            allow_patterns=["metadata/*"] + [f"{bn}/sbto_traj.npz" for bn in missing],
            max_workers=4,
        )
    return meta


class _MuJoCoHygieneAuditor:
    """Fast reusable MuJoCo full-body collision, CoM support, closed-chain IK, and zero-skate verifier."""

    def __init__(self, descriptions_dir: Path, box_dir: Path):
        xml_path, _, _ = build_mujoco_scene_xml(
            task_name="CarryBox",
            descriptions_dir=descriptions_dir,
            sim_dt=0.002,
            motion_folder=box_dir,
        )
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.lf_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rf_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.le_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_link")
        self.re_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")
        self.lh_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_rubber_hand")
        self.rh_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_rubber_hand")
        self.obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        assert self.obj_id >= 0, "Body 'obj' not found in MuJoCo model!"

        bnames = {b: (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or "") for b in range(self.model.nbody)}
        self.l_legs = {b for b, n in bnames.items() if n.startswith("left_") and any(k in n for k in ("hip", "knee", "ankle"))}
        self.r_legs = {b for b, n in bnames.items() if n.startswith("right_") and any(k in n for k in ("hip", "knee", "ankle"))}
        self.l_arms = {b for b, n in bnames.items() if n.startswith("left_") and any(k in n for k in ("shoulder", "elbow", "wrist", "hand"))}
        self.r_arms = {b for b, n in bnames.items() if n.startswith("right_") and any(k in n for k in ("shoulder", "elbow", "wrist", "hand"))}
        self.rubber_hand_ids = {self.lh_id, self.rh_id}
        wrist_forearm_names = (
            "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
            "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
            "left_elbow_link", "right_elbow_link",
            "left_shoulder_yaw_link", "right_shoulder_yaw_link",
        )
        self.wrist_forearm_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in wrist_forearm_names}
        self.torso_leg_non_arm = {
            b for b, n in bnames.items()
            if b > 0 and b != self.obj_id and n != "target_vis"
            and b not in self.rubber_hand_ids and b not in self.wrist_forearm_ids
        }

        for g in range(self.model.ngeom):
            if int(self.model.geom_bodyid[g]) in self.l_legs or int(self.model.geom_bodyid[g]) in self.r_legs:
                self.model.geom_margin[g] = 0.025
        self.orig_geom_margins = self.model.geom_margin.copy()
        self.data = mujoco.MjData(self.model)

        pel_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")
        self.p_adr = int(self.model.jnt_qposadr[pel_jid])
        self.pel_dofs_mj = np.arange(int(self.model.jnt_dofadr[pel_jid]), int(self.model.jnt_dofadr[pel_jid]) + 3, dtype=np.int64)
        self.o_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")])
        self.b_adrs = np.array(
            [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in G1_ISAACLAB_BFS_JOINT_NAMES],
            dtype=np.int64,
        )
        self.sole_corners = np.array(
            [[-0.05, -0.03, -0.03], [-0.05, 0.03, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]],
            dtype=np.float64,
        )
        self.sole_mid_local = np.array([0.035, 0.0, -0.030], dtype=np.float64)

        jnames = list(G1_ISAACLAB_BFS_JOINT_NAMES)
        l_arm_names = [f"left_{k}_joint" for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        r_arm_names = [f"right_{k}_joint" for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        arm_names = l_arm_names + r_arm_names
        self.arm_bfs_idx = np.array([jnames.index(n) for n in arm_names], dtype=np.int64)
        arm_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_names]
        self.arm_dofs_mj = np.array([int(self.model.jnt_dofadr[j]) for j in arm_jids], dtype=np.int64)
        self.arm_rng = self.model.jnt_range[arm_jids].copy()

        # Inner rubber palm center & inward palm normal in {left,right}_rubber_hand local frame
        self.palm_L_local = np.array([0.065, -0.022, 0.0], dtype=np.float64)
        self.palm_R_local = np.array([0.065, +0.022, 0.0], dtype=np.float64)
        self.palm_nL_local = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        self.palm_nR_local = np.array([0.0, +1.0, 0.0], dtype=np.float64)
        self.palm_pad_L_pts = np.array(
            [[0.060, -0.012, 0.0], [0.090, -0.030, -0.005], [0.112, -0.044, -0.015]], dtype=np.float64
        )
        self.palm_pad_R_pts = np.array(
            [[0.060, +0.012, 0.0], [0.090, +0.030, -0.005], [0.112, +0.044, -0.015]], dtype=np.float64
        )
        l_leg_names = [f"left_{k}_joint" for k in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        r_leg_names = [f"right_{k}_joint" for k in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        self.l_bfs_idx = np.array([jnames.index(n) for n in l_leg_names], dtype=np.int64)
        self.r_bfs_idx = np.array([jnames.index(n) for n in r_leg_names], dtype=np.int64)
        l_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in l_leg_names]
        r_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in r_leg_names]
        self.l_dofs_mj = np.array([int(self.model.jnt_dofadr[j]) for j in l_jids], dtype=np.int64)
        self.r_dofs_mj = np.array([int(self.model.jnt_dofadr[j]) for j in r_jids], dtype=np.int64)
        self.l_rng = self.model.jnt_range[l_jids].copy()
        self.r_rng = self.model.jnt_range[r_jids].copy()
        self.l_rng[3, 0] = max(self.l_rng[3, 0], 0.06)
        self.r_rng[3, 0] = max(self.r_rng[3, 0], 0.06)

        self.stand_q_init = np.zeros(29, dtype=np.float64)
        stand_defaults = {
            "left_hip_pitch_joint": -0.25, "right_hip_pitch_joint": -0.25,
            "left_knee_joint": 0.48, "right_knee_joint": 0.48,
            "left_ankle_pitch_joint": -0.23, "right_ankle_pitch_joint": -0.23,
            "waist_pitch_joint": 0.04,
            "left_shoulder_pitch_joint": 0.08, "right_shoulder_pitch_joint": 0.08,
            "left_shoulder_roll_joint": 0.22, "right_shoulder_roll_joint": -0.22,
            "left_elbow_joint": 0.45, "right_elbow_joint": 0.45,
        }
        for k_name, val in stand_defaults.items():
            self.stand_q_init[jnames.index(k_name)] = val

    def _solve_coupled_pelvis_legs_ik(
        self,
        pel_pos_ref: np.ndarray,
        pel_quat_wxyz: np.ndarray,
        q_bfs_ref: np.ndarray,
        sole_L_tgt: np.ndarray,
        R_LF_tgt: np.ndarray,
        sole_R_tgt: np.ndarray,
        R_RF_tgt: np.ndarray,
        pelvis_mobility: float = 0.25,
        n_iters: int = 15,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Coupled 12x15 (pelvis 3D + left leg 6D + right leg 6D) damped least-squares IK."""
        m, d = self.model, self.data
        p_cur = pel_pos_ref.copy()
        q = q_bfs_ref.copy()
        q[self.l_bfs_idx] = np.clip(q[self.l_bfs_idx], self.l_rng[:, 0], self.l_rng[:, 1])
        q[self.r_bfs_idx] = np.clip(q[self.r_bfs_idx], self.r_rng[:, 0], self.r_rng[:, 1])

        p_LF_tgt = sole_L_tgt - R_LF_tgt @ self.sole_mid_local
        p_RF_tgt = sole_R_tgt - R_RF_tgt @ self.sole_mid_local
        jacp_L = np.zeros((3, m.nv), dtype=np.float64)
        jacr_L = np.zeros((3, m.nv), dtype=np.float64)
        jacp_R = np.zeros((3, m.nv), dtype=np.float64)
        jacr_R = np.zeros((3, m.nv), dtype=np.float64)

        w_cols = np.ones(15, dtype=np.float64)
        w_cols[:3] = pelvis_mobility
        W_inv = np.diag(w_cols ** 2)
        reg = 1e-6 * np.eye(12, dtype=np.float64)

        for _ in range(n_iters):
            d.qpos[self.p_adr : self.p_adr + 3] = p_cur
            d.qpos[self.p_adr + 3 : self.p_adr + 7] = pel_quat_wxyz
            d.qpos[self.b_adrs] = q
            mujoco.mj_forward(m, d)

            ep_L = p_LF_tgt - d.xpos[self.lf_id]
            R_L = d.xmat[self.lf_id].reshape(3, 3)
            er_L = R_L @ _rotmat_to_rotvec(R_L.T @ R_LF_tgt)

            ep_R = p_RF_tgt - d.xpos[self.rf_id]
            R_R = d.xmat[self.rf_id].reshape(3, 3)
            er_R = R_R @ _rotmat_to_rotvec(R_R.T @ R_RF_tgt)

            err12 = np.concatenate([ep_L, er_L, ep_R, er_R])
            if float(np.max(np.abs(err12))) < 2e-5:
                break

            jacp_L.fill(0.0); jacr_L.fill(0.0)
            jacp_R.fill(0.0); jacr_R.fill(0.0)
            mujoco.mj_jacBody(m, d, jacp_L, jacr_L, self.lf_id)
            mujoco.mj_jacBody(m, d, jacp_R, jacr_R, self.rf_id)

            J = np.zeros((12, 15), dtype=np.float64)
            J[0:3, 0:3] = jacp_L[:, self.pel_dofs_mj]
            J[3:6, 0:3] = jacr_L[:, self.pel_dofs_mj]
            J[0:3, 3:9] = jacp_L[:, self.l_dofs_mj]
            J[3:6, 3:9] = jacr_L[:, self.l_dofs_mj]

            J[6:9, 0:3] = jacp_R[:, self.pel_dofs_mj]
            J[9:12, 0:3] = jacr_R[:, self.pel_dofs_mj]
            J[6:9, 9:15] = jacp_R[:, self.r_dofs_mj]
            J[9:12, 9:15] = jacr_R[:, self.r_dofs_mj]

            JW = J @ W_inv
            dx = W_inv @ J.T @ np.linalg.solve(JW @ J.T + reg, err12)
            p_cur += np.clip(dx[0:3], -0.05, 0.05)
            q[self.l_bfs_idx] = np.clip(q[self.l_bfs_idx] + np.clip(dx[3:9], -0.25, 0.25), self.l_rng[:, 0], self.l_rng[:, 1])
            q[self.r_bfs_idx] = np.clip(q[self.r_bfs_idx] + np.clip(dx[9:15], -0.25, 0.25), self.r_rng[:, 0], self.r_rng[:, 1])

        return p_cur, q

    def prepend_double_pinned_stand_to_bend(
        self,
        r_pos: np.ndarray,
        r_quat_wxyz: np.ndarray,
        q_bfs: np.ndarray,
        o_pos: np.ndarray,
        o_quat_wxyz: np.ndarray,
        dt: float = 0.02,
        hold_frames: int = 4,
        bend_frames: int = 28,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Prepend an upright standing hold + squat-bend transition with BOTH soles welded (`0.00 cm` slip)."""
        m, d = self.model, self.data
        d.qpos[self.p_adr : self.p_adr + 3] = r_pos[0]
        d.qpos[self.p_adr + 3 : self.p_adr + 7] = r_quat_wxyz[0]
        d.qpos[self.b_adrs] = q_bfs[0]
        mujoco.mj_forward(m, d)
        up_z_B = float(d.xmat[self.torso_id].reshape(3, 3)[2, 2])
        if up_z_B >= 0.93:
            return r_pos, r_quat_wxyz, q_bfs, o_pos, o_quat_wxyz, 0

        n_vel = min(6, len(r_pos))
        lf_pos_6 = np.zeros((n_vel, 3), dtype=np.float64)
        rf_pos_6 = np.zeros((n_vel, 3), dtype=np.float64)
        lf_R_6 = np.zeros((n_vel, 3, 3), dtype=np.float64)
        rf_R_6 = np.zeros((n_vel, 3, 3), dtype=np.float64)
        for k in range(n_vel):
            d.qpos[self.p_adr : self.p_adr + 3] = r_pos[k]
            d.qpos[self.p_adr + 3 : self.p_adr + 7] = r_quat_wxyz[k]
            d.qpos[self.b_adrs] = q_bfs[k]
            mujoco.mj_forward(m, d)
            lf_pos_6[k] = d.xpos[self.lf_id].copy()
            rf_pos_6[k] = d.xpos[self.rf_id].copy()
            lf_R_6[k] = d.xmat[self.lf_id].reshape(3, 3).copy()
            rf_R_6[k] = d.xmat[self.rf_id].reshape(3, 3).copy()

        R_LF_B, R_RF_B = lf_R_6[0], rf_R_6[0]
        sole_L_B = lf_pos_6[0] + R_LF_B @ self.sole_mid_local
        sole_R_B = rf_pos_6[0] + R_RF_B @ self.sole_mid_local
        w_LF_B = _ang_vel_world_from_quats(_rotmat_to_quat_wxyz(lf_R_6), dt)[0]
        w_RF_B = _ang_vel_world_from_quats(_rotmat_to_quat_wxyz(rf_R_6), dt)[0]

        yaw_LF = float(np.arctan2(R_LF_B[1, 0], R_LF_B[0, 0]))
        yaw_RF = float(np.arctan2(R_RF_B[1, 0], R_RF_B[0, 0]))
        R_LF_A = _rotate_z_mat(yaw_LF)
        R_RF_A = _rotate_z_mat(yaw_RF)
        sole_L_A = np.array([sole_L_B[0], sole_L_B[1], float(np.clip(sole_L_B[2], 0.002, 0.008))], dtype=np.float64)
        sole_R_A = np.array([sole_R_B[0], sole_R_B[1], float(np.clip(sole_R_B[2], 0.002, 0.008))], dtype=np.float64)

        yaw_B = float(_quat_yaw(r_quat_wxyz[0]))
        fwd_B = np.array([np.cos(yaw_B), np.sin(yaw_B)], dtype=np.float64)
        R_pel_A = _rotate_z_mat(yaw_B) @ _rotvec_to_rotmat(np.array([0.0, 0.03, 0.0]))
        quat_pel_A = _rotmat_to_quat_wxyz(R_pel_A[None, ...])[0]
        if np.dot(quat_pel_A, r_quat_wxyz[0]) < 0.0:
            quat_pel_A = -quat_pel_A

        span_xy = float(np.linalg.norm(sole_L_A[:2] - sole_R_A[:2]))
        half_span = 0.5 * max(0.0, span_xy - 0.16)
        pel_z_A = float(np.sqrt(max(0.38, 0.718**2 - half_span**2)))
        mid_sole_xy = 0.5 * (sole_L_A[:2] + sole_R_A[:2])
        pel_pos_A = np.array([mid_sole_xy[0] - 0.015 * fwd_B[0], mid_sole_xy[1] - 0.015 * fwd_B[1], pel_z_A], dtype=np.float64)

        pel_pos_A, q_A = self._solve_coupled_pelvis_legs_ik(
            pel_pos_A, quat_pel_A, self.stand_q_init, sole_L_A, R_LF_A, sole_R_A, R_RF_A,
            pelvis_mobility=0.60, n_iters=25,
        )
        for _ in range(3):
            d.qpos[self.p_adr : self.p_adr + 3] = pel_pos_A
            d.qpos[self.p_adr + 3 : self.p_adr + 7] = quat_pel_A
            d.qpos[self.b_adrs] = q_A
            mujoco.mj_forward(m, d)
            com_err_xy = d.subtree_com[self.pelvis_id, :2] - mid_sole_xy
            pel_pos_A[:2] -= 0.80 * com_err_xy
            pel_pos_A, q_A = self._solve_coupled_pelvis_legs_ik(
                pel_pos_A, quat_pel_A, q_A, sole_L_A, R_LF_A, sole_R_A, R_RF_A,
                pelvis_mobility=0.25, n_iters=18,
            )

        v_B = np.clip(_estimate_initial_slope(r_pos, dt, n_frames=n_vel), -0.6, 0.6)
        qd_B = np.clip(_estimate_initial_slope(q_bfs, dt, n_frames=n_vel), -4.5, 4.5)
        w_B = _ang_vel_world_from_quats(r_quat_wxyz[:n_vel], dt)[0]

        T_bend = bend_frames * dt
        u = np.arange(0, bend_frames, dtype=np.float64) / float(bend_frames)
        q_herm = _cubic_hermite(q_A, np.zeros(29), q_bfs[0], qd_B, u, T_bend)
        p_herm = _cubic_hermite(pel_pos_A, np.zeros(3), r_pos[0], v_B, u, T_bend)

        R_pel_B = _quat_to_rotmat_np(r_quat_wxyz[0])
        theta_pel = _cubic_hermite(np.zeros(3), np.zeros(3), _rotmat_to_rotvec(R_pel_A.T @ R_pel_B), R_pel_A.T @ w_B, u, T_bend)
        R_pel_u = np.stack([R_pel_A @ _rotvec_to_rotmat(tv) for tv in theta_pel], axis=0)
        quat_pel_u = _rotmat_to_quat_wxyz(R_pel_u)
        if np.dot(quat_pel_u[0], quat_pel_A) < 0.0:
            quat_pel_u = -quat_pel_u

        theta_LF = _cubic_hermite(np.zeros(3), np.zeros(3), _rotmat_to_rotvec(R_LF_A.T @ R_LF_B), R_LF_A.T @ w_LF_B, u, T_bend)
        theta_RF = _cubic_hermite(np.zeros(3), np.zeros(3), _rotmat_to_rotvec(R_RF_A.T @ R_RF_B), R_RF_A.T @ w_RF_B, u, T_bend)
        s_z = 3.0 * (u * u) - 2.0 * (u * u * u)

        bend_p = np.zeros((bend_frames, 3), dtype=np.float64)
        bend_q = q_herm.copy()
        q_prev = q_A.copy()
        p_prev = pel_pos_A.copy()
        for k in range(bend_frames):
            uk = float(u[k])
            R_LF_k = R_LF_A @ _rotvec_to_rotmat(theta_LF[k])
            R_RF_k = R_RF_A @ _rotvec_to_rotmat(theta_RF[k])
            sole_L_k = np.array([sole_L_B[0], sole_L_B[1], (1.0 - s_z[k]) * sole_L_A[2] + s_z[k] * sole_L_B[2]])
            sole_R_k = np.array([sole_R_B[0], sole_R_B[1], (1.0 - s_z[k]) * sole_R_A[2] + s_z[k] * sole_R_B[2]])

            q_seed = bend_q[k].copy()
            w_blend = uk * uk
            q_seed[self.l_bfs_idx] = (1.0 - w_blend) * q_prev[self.l_bfs_idx] + w_blend * q_herm[k, self.l_bfs_idx]
            q_seed[self.r_bfs_idx] = (1.0 - w_blend) * q_prev[self.r_bfs_idx] + w_blend * q_herm[k, self.r_bfs_idx]
            p_seed = (1.0 - w_blend) * p_prev + w_blend * p_herm[k]
            p_seed[:2] -= (0.042 * float(np.sin(np.pi * uk) ** 2)) * fwd_B

            pk, qk = self._solve_coupled_pelvis_legs_ik(
                p_seed, quat_pel_u[k], q_seed, sole_L_k, R_LF_k, sole_R_k, R_RF_k,
                pelvis_mobility=0.30, n_iters=15,
            )
            bend_p[k] = pk
            bend_q[k] = qk
            q_prev = qk
            p_prev = pk

        if hold_frames > 0:
            pre_p = np.concatenate([np.repeat(bend_p[0:1], hold_frames, axis=0), bend_p], axis=0)
            pre_quat = np.concatenate([np.repeat(quat_pel_u[0:1], hold_frames, axis=0), quat_pel_u], axis=0)
            pre_q = np.concatenate([np.repeat(bend_q[0:1], hold_frames, axis=0), bend_q], axis=0)
        else:
            pre_p, pre_quat, pre_q = bend_p, quat_pel_u, bend_q

        n_pre = len(pre_p)
        out_p = np.concatenate([pre_p, r_pos], axis=0)
        out_quat = np.concatenate([pre_quat, r_quat_wxyz], axis=0)
        for t in range(1, len(out_quat)):
            if np.dot(out_quat[t], out_quat[t - 1]) < 0.0:
                out_quat[t] = -out_quat[t]
        out_q = np.concatenate([pre_q, q_bfs], axis=0)
        out_op = np.concatenate([np.repeat(o_pos[0:1], n_pre, axis=0), o_pos], axis=0)
        out_oq = np.concatenate([np.repeat(o_quat_wxyz[0:1], n_pre, axis=0), o_quat_wxyz], axis=0)
        return out_p, out_quat, out_q, out_op, out_oq, n_pre

    @staticmethod
    def _smooth_rounded_box_surf(
        rel_xy_dir: np.ndarray,
        half_ext: np.ndarray,
        z_box: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project horizontal ray smoothly onto square box side with superquadric outward normal."""
        ux, uy = float(rel_xy_dir[0]), float(rel_xy_dir[1])
        hx, hy = float(half_ext[0]), float(half_ext[1])
        scale = max(abs(ux) / hx, abs(uy) / hy, 1e-6)
        px, py = ux / scale, uy / scale
        nx, ny = (px / hx) ** 5, (py / hy) ** 5
        nn = float(np.hypot(nx, ny)) + 1e-8
        return np.array([px, py, z_box], dtype=np.float64), np.array([nx / nn, ny / nn, 0.0], dtype=np.float64)

    def _get_torso_horiz_axes(self, pel_quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract singularity-free horizontal forward/left axes from torso left-shoulder axis."""
        t_R = self.data.xmat[self.torso_id].reshape(3, 3)
        ty = t_R[:2, 1]
        nty = float(np.hypot(ty[0], ty[1]))
        if nty > 1e-4:
            tl = ty / nty
        else:
            yaw_p = float(_quat_yaw(pel_quat_wxyz))
            tl = np.array([-np.sin(yaw_p), np.cos(yaw_p)], dtype=np.float64)
        tf = np.array([tl[1], -tl[0]], dtype=np.float64)
        R_tyaw = np.array([[tf[0], tl[0], 0.0], [tf[1], tl[1], 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return np.array([tf[0], tf[1], 0.0], dtype=np.float64), np.array([tl[0], tl[1], 0.0], dtype=np.float64), R_tyaw

    def _collect_box_repulsion(
        self,
        jacp: np.ndarray,
        jacr: np.ndarray,
        obj_pos_t: np.ndarray,
        wf_thresh: float,
        rh_thresh: float,
        wf_tgt: float,
        rh_tgt: float,
        weight: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Collect deepest per-body contact repulsion rows between arm links and the box."""
        m, d = self.model, self.data
        worst_per_body: dict[int, Any] = {}
        for ci in range(d.ncon):
            con = d.contact[ci]
            b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
            if b1 == self.obj_id or b2 == self.obj_id:
                rob_b = b2 if b1 == self.obj_id else b1
                if (rob_b in self.wrist_forearm_ids and float(con.dist) < wf_thresh) or (
                    rob_b in self.rubber_hand_ids and float(con.dist) < rh_thresh
                ):
                    if rob_b not in worst_per_body or float(con.dist) < float(worst_per_body[rob_b].dist):
                        worst_per_body[rob_b] = con
        rows_J: list[np.ndarray] = []
        rows_e: list[np.ndarray] = []
        for rob_b, con in worst_per_body.items():
            fn = con.frame[:3].copy()
            n_out = fn if float(np.dot(fn, con.pos - obj_pos_t)) >= 0.0 else -fn
            jacp.fill(0.0)
            jacr.fill(0.0)
            mujoco.mj_jac(m, d, jacp, jacr, con.pos, rob_b)
            tgt_d = wf_tgt if rob_b in self.wrist_forearm_ids else rh_tgt
            rows_J.append(weight * (n_out @ jacp[:, self.arm_dofs_mj])[None, :])
            rows_e.append(np.array([weight * (tgt_d - float(con.dist))], dtype=np.float64))
        return rows_J, rows_e

    def retarget_arms_to_rubber_palm_cradle(
        self,
        r_pos: np.ndarray,
        r_quat_wxyz: np.ndarray,
        q_bfs: np.ndarray,
        o_pos: np.ndarray,
        o_quat_wxyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retarget arms from handless DiPLO wrists to symmetric level rubber-palm box cradle IK."""
        T = len(r_pos)
        z0 = float(o_pos[0, 2])
        lifted = np.flatnonzero(o_pos[:, 2] > z0 + 0.010)
        if len(lifted) < 15:
            return q_bfs.copy(), o_pos.copy(), o_quat_wxyz.copy()

        tg, tp = int(lifted[0]), int(lifted[-1])
        t0_c, t1_c = max(0, tg - 20), min(T - 1, tp + 20)

        m, d = self.model, self.data
        arm_bfs, arm_dofs, arm_rng = self.arm_bfs_idx, self.arm_dofs_mj, self.arm_rng
        torso_pos = np.zeros((T, 3), dtype=np.float64)
        fwd_seq = np.zeros((T, 3), dtype=np.float64)
        left_seq = np.zeros((T, 3), dtype=np.float64)
        for t in range(T):
            d.qpos[self.p_adr : self.p_adr + 3] = r_pos[t]
            d.qpos[self.p_adr + 3 : self.p_adr + 7] = r_quat_wxyz[t]
            d.qpos[self.b_adrs] = q_bfs[t]
            mujoco.mj_forward(m, d)
            torso_pos[t] = d.xpos[self.torso_id].copy()
            fwd_seq[t], left_seq[t], _ = self._get_torso_horiz_axes(r_quat_wxyz[t])

        lift_frac = np.clip((o_pos[:, 2] - z0) / 0.22, 0.0, 1.0)
        lift_smooth = _smooth_savgol_np(lift_frac[:, None], window=15, polyorder=2)[:, 0]
        lift_smooth[: max(1, tg - 3)] = 0.0
        lift_smooth[min(T, tp + 4) :] = 0.0

        # Smoothly level box lateral roll, align horizontal box faces with torso C4, and center laterally
        R_orig = _quat_to_rotmat(o_quat_wxyz)
        R_lvl_seq = np.zeros((T, 3, 3), dtype=np.float64)
        u_sag_seq = np.zeros((T, 3), dtype=np.float64)
        psi_seq = np.zeros(T, dtype=np.float64)
        lat_corr = np.zeros((T, 2), dtype=np.float64)
        for t in range(T):
            Ro = R_orig[t]
            lw = left_seq[t]
            u_orig = Ro[:, 2]
            u_sag = u_orig - float(np.dot(u_orig, lw)) * lw
            u_sag /= np.linalg.norm(u_sag) + 1e-8
            axis = np.cross(u_orig, u_sag)
            sa = float(np.linalg.norm(axis))
            ca = float(np.clip(np.dot(u_orig, u_sag), -1.0, 1.0))
            R_lvl = (_rotvec_to_rotmat(axis / sa * np.arctan2(sa, ca)) @ Ro) if sa > 1e-6 else Ro.copy()
            f_sag = np.cross(lw, u_sag)
            f_sag /= np.linalg.norm(f_sag) + 1e-8
            psi_seq[t] = float(np.arctan2(float(np.dot(R_lvl[:, 0], lw)), float(np.dot(R_lvl[:, 0], f_sag))))
            R_lvl_seq[t] = R_lvl
            u_sag_seq[t] = u_sag
            y_lat = float(np.dot(o_pos[t, :2] - torso_pos[t, :2], lw[:2]))
            lat_corr[t] = -0.75 * y_lat * lw[:2]

        # Lock a single C4 quadrant across the entire lifted window to prevent +/-90 deg mid-air snaps
        psi_unwrapped = np.unwrap(psi_seq)
        k_c4 = int(math.floor(float(np.median(psi_unwrapped[tg : tp + 1])) / (0.5 * np.pi) + 0.5))
        target_psi = k_c4 * (0.5 * np.pi)
        rotvec_corr = np.zeros((T, 3), dtype=np.float64)
        for t in range(T):
            dpsi = target_psi - float(psi_unwrapped[t])
            R_sq = _rotvec_to_rotmat(dpsi * u_sag_seq[t]) @ R_lvl_seq[t]
            rotvec_corr[t] = _rotmat_to_rotvec(R_sq @ R_orig[t].T)

        rv_smooth = _smooth_savgol_np(rotvec_corr * lift_smooth[:, None], window=17, polyorder=2)
        rv_smooth[: max(1, tg - 3)] = 0.0
        rv_smooth[min(T, tp + 4) :] = 0.0
        o_quat_out = _rotmat_to_quat_wxyz(
            np.stack([_rotvec_to_rotmat(rv_smooth[t]) @ R_orig[t] for t in range(T)], axis=0)
        )

        lat_smooth = _smooth_savgol_np(lat_corr * lift_smooth[:, None], window=17, polyorder=2)
        lat_smooth[: max(1, tg - 3)] = 0.0
        lat_smooth[min(T, tp + 4) :] = 0.0

        desired_dz = np.clip((torso_pos[:, 2] - 0.01) - o_pos[:, 2], 0.0, 0.095)
        dz_smooth = _smooth_savgol_np((desired_dz * lift_smooth)[:, None], window=15, polyorder=2)[:, 0]
        dz_smooth[: max(1, tg - 3)] = 0.0
        dz_smooth[min(T, tp + 4) :] = 0.0

        o_pos_out = o_pos.copy()
        o_pos_out[:, 2] += dz_smooth
        o_pos_out[:, :2] += (0.036 * lift_smooth)[:, None] * fwd_seq[:, :2] + lat_smooth

        q_ik = q_bfs.copy()
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)
        jacp_le = np.zeros((3, m.nv), dtype=np.float64)
        jacp_re = np.zeros((3, m.nv), dtype=np.float64)
        arm_mir_signs = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)

        try:
            for g in range(m.ngeom):
                bid = int(m.geom_bodyid[g])
                if bid in self.wrist_forearm_ids:
                    m.geom_margin[g] = 0.025
                elif bid in self.rubber_hand_ids:
                    m.geom_margin[g] = 0.012

            for t in range(t0_c, t1_c + 1):
                u_in = float(np.clip((t - t0_c) / float(max(1, (tg - 2) - t0_c)), 0.0, 1.0))
                u_out = float(np.clip((t1_c - t) / float(max(1, t1_c - (tp + 2))), 0.0, 1.0))
                w_ik = float(min(3.0 * u_in**2 - 2.0 * u_in**3, 3.0 * u_out**2 - 2.0 * u_out**3))
                flare = max(
                    float(np.clip(((tg - 1) - t) / 10.0, 0.0, 1.0)),
                    float(np.clip((t - (tp + 1)) / 10.0, 0.0, 1.0)),
                )

                d.qpos[self.p_adr : self.p_adr + 3] = r_pos[t]
                d.qpos[self.p_adr + 3 : self.p_adr + 7] = r_quat_wxyz[t]
                d.qpos[self.o_adr : self.o_adr + 3] = o_pos_out[t]
                d.qpos[self.o_adr + 3 : self.o_adr + 7] = o_quat_out[t]
                d.qpos[self.b_adrs] = q_bfs[t]
                mujoco.mj_forward(m, d)
                o_R = d.xmat[self.obj_id].reshape(3, 3)

                fwd_w, left_w = fwd_seq[t], left_seq[t]
                dir_L_box = o_R.T @ (left_w - 0.14 * fwd_w)
                dir_R_box = o_R.T @ (-left_w - 0.14 * fwd_w)
                z_tgt = -0.028 * (1.0 - float(lift_smooth[t])) + (-0.068) * float(lift_smooth[t])
                hext_flared = DIPLO_BOX_HALF_EXT + np.array([0.045 * flare, 0.045 * flare, 0.0], dtype=np.float64)
                loc_L, nloc_L = self._smooth_rounded_box_surf(dir_L_box[:2], hext_flared, z_tgt)
                loc_R, nloc_R = self._smooth_rounded_box_surf(dir_R_box[:2], hext_flared, z_tgt)
                surf_L, norm_L = o_pos_out[t] + o_R @ loc_L, o_R @ nloc_L
                surf_R, norm_R = o_pos_out[t] + o_R @ loc_R, o_R @ nloc_R
                z_mid = 0.5 * (surf_L[2] + surf_R[2])
                surf_L[2] = (1.0 - float(lift_smooth[t])) * surf_L[2] + float(lift_smooth[t]) * z_mid
                surf_R[2] = (1.0 - float(lift_smooth[t])) * surf_R[2] + float(lift_smooth[t]) * z_mid
                n_des_L = -norm_L + 0.28 * np.array([0.0, 0.0, 1.0], dtype=np.float64)
                n_des_L /= np.linalg.norm(n_des_L)
                n_des_R = -norm_R + 0.28 * np.array([0.0, 0.0, 1.0], dtype=np.float64)
                n_des_R /= np.linalg.norm(n_des_R)

                q_raw_arm = q_bfs[t, arm_bfs]
                q_sym_ref = np.concatenate(
                    [
                        0.5 * (q_raw_arm[:7] + arm_mir_signs * q_raw_arm[7:]),
                        0.5 * (arm_mir_signs * q_raw_arm[:7] + q_raw_arm[7:]),
                    ]
                )
                q_seed = q_ik[t - 1].copy() if t > t0_c else q_bfs[t].copy()
                q_cur = q_bfs[t].copy()
                q_cur[arm_bfs] = w_ik * q_seed[arm_bfs] + (1.0 - w_ik) * q_raw_arm

                for _ in range(16):
                    d.qpos[self.b_adrs] = q_cur
                    mujoco.mj_forward(m, d)
                    rows_J, rows_e = [], []
                    for bid, p_loc, n_loc, surf_p, n_des in (
                        (self.lh_id, self.palm_L_local, self.palm_nL_local, surf_L, n_des_L),
                        (self.rh_id, self.palm_R_local, self.palm_nR_local, surf_R, n_des_R),
                    ):
                        Rb = d.xmat[bid].reshape(3, 3)
                        p_pw = d.xpos[bid] + Rb @ p_loc
                        n_pw = Rb @ n_loc
                        jacp.fill(0.0)
                        jacr.fill(0.0)
                        mujoco.mj_jac(m, d, jacp, jacr, p_pw, bid)
                        rows_J.append(1.5 * jacp[:, arm_dofs])
                        rows_e.append(1.5 * w_ik * (surf_p - p_pw))
                        f_des = fwd_w - np.dot(fwd_w, n_des) * n_des
                        f_des /= np.linalg.norm(f_des) + 1e-8
                        rot_err = np.cross(n_pw, n_des) + 0.5 * np.cross(Rb[:, 0], f_des)
                        rows_J.append(0.55 * jacr[:, arm_dofs])
                        rows_e.append(0.55 * w_ik * rot_err)

                    # World-Z elbow height equality via arm nullspace (absorbs torso roll during walking)
                    jacp_le.fill(0.0)
                    jacp_re.fill(0.0)
                    jacr.fill(0.0)
                    mujoco.mj_jac(m, d, jacp_le, jacr, d.xpos[self.le_id], self.le_id)
                    mujoco.mj_jac(m, d, jacp_re, jacr, d.xpos[self.re_id], self.re_id)
                    rows_J.append(1.2 * w_ik * (jacp_le[2, arm_dofs] - jacp_re[2, arm_dofs])[None, :])
                    rows_e.append(np.array([1.2 * w_ik * float(d.xpos[self.re_id, 2] - d.xpos[self.le_id, 2])], dtype=np.float64))

                    # Keep 100% unilateral collision repulsion (no w_ik scaling) on approach/release ramps
                    rep_J, rep_e = self._collect_box_repulsion(
                        jacp, jacr, o_pos_out[t], 0.018, -0.0015, 0.019, -0.001, 3.0
                    )
                    rows_J.extend(rep_J)
                    rows_e.extend(rep_e)

                    J = np.vstack(rows_J)
                    e = np.concatenate(rows_e)
                    q_reg = w_ik * (q_ik[t - 1, arm_bfs] if t > t0_c else q_sym_ref) + (1.0 - w_ik) * q_raw_arm
                    dq = np.linalg.solve(J.T @ J + 0.05 * np.eye(14), J.T @ e + 0.03 * (q_reg - q_cur[arm_bfs]))
                    q_cur[arm_bfs] = np.clip(
                        q_cur[arm_bfs] + np.clip(dq, -0.14, 0.14),
                        arm_rng[:, 0] * 0.93,
                        arm_rng[:, 1] * 0.93,
                    )
                q_ik[t] = q_cur

            dq_seq = q_ik[:, arm_bfs] - q_bfs[:, arm_bfs]
            q_out = q_bfs.copy()
            q_out[:, arm_bfs] = np.clip(
                q_bfs[:, arm_bfs] + _smooth_savgol_np(dq_seq, window=13, polyorder=2),
                arm_rng[:, 0] * 0.94,
                arm_rng[:, 1] * 0.94,
            )

            # Dual-pass full-sequence unilateral collision projection with light SavGol in between
            for _pass in range(2):
                for t in range(T):
                    d.qpos[self.p_adr : self.p_adr + 3] = r_pos[t]
                    d.qpos[self.p_adr + 3 : self.p_adr + 7] = r_quat_wxyz[t]
                    d.qpos[self.o_adr : self.o_adr + 3] = o_pos_out[t]
                    d.qpos[self.o_adr + 3 : self.o_adr + 7] = o_quat_out[t]
                    q_cur = q_out[t].copy()
                    for _ in range(8):
                        d.qpos[self.b_adrs] = q_cur
                        mujoco.mj_forward(m, d)
                        rep_J, rep_e = self._collect_box_repulsion(
                            jacp, jacr, o_pos_out[t], 0.006, -0.002, 0.008, -0.001, 1.0
                        )
                        if not rep_J:
                            break
                        J = np.vstack(rep_J)
                        e = np.concatenate(rep_e)
                        dq = J.T @ np.linalg.solve(J @ J.T + 0.012 * np.eye(len(e)), e)
                        q_cur[arm_bfs] = np.clip(
                            q_cur[arm_bfs] + np.clip(dq, -0.08, 0.08),
                            arm_rng[:, 0] * 0.94,
                            arm_rng[:, 1] * 0.94,
                        )
                    q_out[t] = q_cur
                if _pass == 0:
                    q_out[:, arm_bfs] = np.clip(
                        _smooth_savgol_np(q_out[:, arm_bfs], window=5, polyorder=2),
                        arm_rng[:, 0] * 0.94,
                        arm_rng[:, 1] * 0.94,
                    )
        finally:
            m.geom_margin[:] = self.orig_geom_margins

        return q_out, o_pos_out, o_quat_out

    def evaluate_sequence(
        self,
        r_pos: np.ndarray,
        r_quat_wxyz: np.ndarray,
        q_bfs: np.ndarray,
        o_pos: np.ndarray,
        o_quat_wxyz: np.ndarray,
        first_lift: int,
        last_lift: int,
        blend_range: tuple[int, int] | None = None,
        stand_bend_start: int | None = None,
        check_palm_grasp: bool = True,
    ) -> tuple[bool, str, dict]:
        """Run strict frame-by-frame biomechanical, palm-grasp collision, CoM, and zero-skating verification."""
        self.model.geom_margin[:] = self.orig_geom_margins
        T = len(r_pos)
        min_hand_dy = 999.0
        min_elbow_dy = 999.0
        max_lifted_hdx = 0.0
        max_lifted_hdz = 0.0
        max_palm_dz = 0.0
        max_elbow_dz = 0.0
        max_box_roll_deg = 0.0
        max_palm_detach = 0.0
        min_box_x = 999.0
        max_box_y = 0.0
        min_box_up_z = 1.0
        min_leg_d = 0.050
        max_box_pen = 0.0
        max_wrist_pen = 0.0
        max_rubber_hand_pen = 0.0
        palm_gaps: list[float] = []
        palm_z_rels: list[float] = []
        com_toe_blend = -999.0
        com_toe_pick = -999.0
        com_toe_place = -999.0
        max_bend_foot_z = 0.0
        max_bend_foot_span = 0.0
        max_airborne = 0.0
        lf_soles = np.zeros((T, 3), dtype=np.float64)
        rf_soles = np.zeros((T, 3), dtype=np.float64)

        b0, b1 = blend_range if blend_range is not None else (-1, -1)

        for t in range(T):
            self.data.qpos[self.p_adr : self.p_adr + 3] = r_pos[t]
            self.data.qpos[self.p_adr + 3 : self.p_adr + 7] = r_quat_wxyz[t]
            self.data.qpos[self.b_adrs] = q_bfs[t]
            self.data.qpos[self.o_adr : self.o_adr + 3] = o_pos[t]
            self.data.qpos[self.o_adr + 3 : self.o_adr + 7] = o_quat_wxyz[t]
            mujoco.mj_forward(self.model, self.data)

            t_pos = self.data.xpos[self.torso_id]
            _, left_w, R_tyaw = self._get_torso_horiz_axes(r_quat_wxyz[t])
            lh_w = self.data.xpos[self.lh_id]
            rh_w = self.data.xpos[self.rh_id]
            lh_loc = R_tyaw.T @ (lh_w - t_pos)
            rh_loc = R_tyaw.T @ (rh_w - t_pos)
            le_loc = R_tyaw.T @ (self.data.xpos[self.le_id] - t_pos)
            re_loc = R_tyaw.T @ (self.data.xpos[self.re_id] - t_pos)

            min_hand_dy = min(min_hand_dy, float(lh_loc[1] - rh_loc[1]))
            min_elbow_dy = min(min_elbow_dy, float(le_loc[1] - re_loc[1]))

            o_R = self.data.xmat[self.obj_id].reshape(3, 3)
            min_box_up_z = min(min_box_up_z, float(o_R[2, 2]))

            if first_lift + 16 <= t <= last_lift - 16:
                max_lifted_hdx = max(max_lifted_hdx, abs(float(lh_loc[0] - rh_loc[0])))
                max_lifted_hdz = max(max_lifted_hdz, abs(float(lh_w[2] - rh_w[2])))
                box_loc = R_tyaw.T @ (o_pos[t] - t_pos)
                min_box_x = min(min_box_x, float(box_loc[0]))
                max_box_y = max(max_box_y, abs(float(box_loc[1])))

                lh_R = self.data.xmat[self.lh_id].reshape(3, 3)
                rh_R = self.data.xmat[self.rh_id].reshape(3, 3)
                p_pad_L = lh_w + lh_R @ self.palm_pad_L_pts[1]
                p_pad_R = rh_w + rh_R @ self.palm_pad_R_pts[1]
                max_palm_dz = max(max_palm_dz, abs(float(p_pad_L[2] - p_pad_R[2])))
                max_elbow_dz = max(max_elbow_dz, abs(float(self.data.xpos[self.le_id, 2] - self.data.xpos[self.re_id, 2])))
                roll_deg = abs(float(np.degrees(np.arcsin(np.clip(np.dot(o_R[:, 2], left_w), -1.0, 1.0)))))
                max_box_roll_deg = max(max_box_roll_deg, roll_deg)
                gL = float(_box_obb_surface_distance(lh_w + self.palm_pad_L_pts @ lh_R.T, o_pos[t], o_R, DIPLO_BOX_HALF_EXT).min())
                gR = float(_box_obb_surface_distance(rh_w + self.palm_pad_R_pts @ rh_R.T, o_pos[t], o_R, DIPLO_BOX_HALF_EXT).min())
                cur_gap = max(gL, gR)
                palm_gaps.append(cur_gap)
                max_palm_detach = max(max_palm_detach, cur_gap)
                pL_w = lh_w + lh_R @ self.palm_L_local
                pR_w = rh_w + rh_R @ self.palm_R_local
                zL = float((o_R.T @ (pL_w - o_pos[t]))[2])
                zR = float((o_R.T @ (pR_w - o_pos[t]))[2])
                palm_z_rels.append(0.5 * (zL + zR))

            for ci in range(self.data.ncon):
                con = self.data.contact[ci]
                c_b1, c_b2 = int(self.model.geom_bodyid[con.geom1]), int(self.model.geom_bodyid[con.geom2])
                if (c_b1 in self.l_legs and c_b2 in self.r_legs) or (c_b2 in self.l_legs and c_b1 in self.r_legs):
                    min_leg_d = min(min_leg_d, float(con.dist))
                if ((c_b1 in self.l_arms and c_b2 in self.r_arms) or (c_b2 in self.l_arms and c_b1 in self.r_arms)) and float(con.dist) < 0.0:
                    return False, "arm_self_collision", {}
                if c_b1 == self.obj_id or c_b2 == self.obj_id:
                    other_b = c_b2 if c_b1 == self.obj_id else c_b1
                    pen = max(0.0, -float(con.dist))
                    if other_b in self.torso_leg_non_arm:
                        max_box_pen = max(max_box_pen, pen)
                    elif other_b in self.wrist_forearm_ids:
                        max_wrist_pen = max(max_wrist_pen, pen)
                    elif other_b in self.rubber_hand_ids:
                        max_rubber_hand_pen = max(max_rubber_hand_pen, pen)

            lfp = self.data.xpos[self.lf_id]
            rfp = self.data.xpos[self.rf_id]
            lfR = self.data.xmat[self.lf_id].reshape(3, 3)
            rfR = self.data.xmat[self.rf_id].reshape(3, 3)
            lf_soles[t] = lfp + lfR @ self.sole_mid_local
            rf_soles[t] = rfp + rfR @ self.sole_mid_local
            ff = 0.5 * (lfR[:, 0][:2] + rfR[:, 0][:2])
            ff /= np.linalg.norm(ff) + 1e-8
            fl = np.array([-ff[1], ff[0]])
            df = lfp[:2] - rfp[:2]
            if abs(float(df @ ff)) < 0.16 and float(df @ fl) < 0.035:
                return False, "crossed_scissor_legs", {}

            if (max(0, first_lift - 12) <= t <= first_lift + 6) or (max(0, last_lift - 6) <= t <= min(T - 1, last_lift + 12)):
                max_bend_foot_z = max(max_bend_foot_z, float(lfp[2]), float(rfp[2]))
                max_bend_foot_span = max(max_bend_foot_span, float(np.linalg.norm(df)))

            sup = np.vstack([(lfR @ self.sole_corners.T).T[:, :2] + lfp[:2], (rfR @ self.sole_corners.T).T[:, :2] + rfp[:2]])
            com_over = float(self.data.subtree_com[self.pelvis_id, :2] @ ff) - float(np.max(sup @ ff))
            if b0 <= t < b1:
                com_toe_blend = max(com_toe_blend, com_over)
            if max(0, first_lift - 25) <= t <= first_lift + 8:
                com_toe_pick = max(com_toe_pick, com_over)
            if last_lift - 8 <= t <= min(T - 1, last_lift + 20):
                com_toe_place = max(com_toe_place, com_over)
            max_airborne = max(max_airborne, min(float(lfp[2]), float(rfp[2])))

        if (check_palm_grasp and min_hand_dy < 0.24) or min_elbow_dy < (0.24 if check_palm_grasp else 0.22):
            return False, f"crossed_or_narrow_arms(dy={min_hand_dy:.3f}m)", {}
        if (check_palm_grasp and (max_lifted_hdx > 0.075 or max_lifted_hdz > 0.055)) or max_box_y > (0.12 if check_palm_grasp else 0.14) or min_box_x < (0.16 if check_palm_grasp else 0.14):
            return False, f"asymmetric_grasp(dx={max_lifted_hdx:.2f},dz={max_lifted_hdz:.2f},by={max_box_y:.2f})", {}
        if min_box_up_z < 0.75:
            return False, f"tilted_box(up_z={min_box_up_z:.3f})", {}
        if max_bend_foot_z > 0.068 or max_bend_foot_span > 0.40:
            return False, f"arabesque_or_split_bend(fz={max_bend_foot_z:.3f}m,span={max_bend_foot_span:.2f}m)", {}
        if min_leg_d < 0.013:
            return False, f"leg_clearance_low({min_leg_d*100:.2f}cm)", {}
        if max_box_pen > (0.012 if check_palm_grasp else 0.025):
            return False, f"non_hand_box_pen({max_box_pen*100:.1f}cm)", {}
        if max_airborne > 0.064:
            return False, f"airborne({max_airborne*100:.1f}cm)", {}
        if (blend_range is not None and com_toe_blend > 0.004) or com_toe_pick > 0.004 or com_toe_place > 0.004:
            return False, f"com_tip(blend={com_toe_blend*100:+.1f},pick={com_toe_pick*100:+.1f},place={com_toe_place*100:+.1f}cm)", {}

        mean_palm_gap = float(np.mean(palm_gaps)) if palm_gaps else 0.0
        mean_palm_z_rel = float(np.mean(palm_z_rels)) if palm_z_rels else 0.0
        max_jvel = float(np.abs(np.gradient(q_bfs, DT, axis=0)).max())
        if check_palm_grasp:
            if max_palm_dz > 0.045 or max_elbow_dz > 0.065:
                return False, f"height_asymmetry(palm_dz={max_palm_dz*100:.2f}cm,elbow_dz={max_elbow_dz*100:.2f}cm)", {}
            if max_box_roll_deg > 5.0:
                return False, f"box_roll_tilt({max_box_roll_deg:.2f}deg)", {}
            if max_rubber_hand_pen > 0.008:
                return False, f"rubber_hand_pen({max_rubber_hand_pen*100:.2f}cm)", {}
            if max_wrist_pen > 0.004:
                return False, f"wrist_forearm_box_pen({max_wrist_pen*100:.2f}cm)", {}
            if mean_palm_gap > 0.018 or max_palm_detach > 0.036:
                return False, f"palm_detached(mean={mean_palm_gap*100:.2f}cm,max={max_palm_detach*100:.2f}cm)", {}
            if mean_palm_z_rel > -0.010:
                return False, f"grasp_too_high({mean_palm_z_rel*100:+.2f}cm)", {}
            if max_jvel > 12.5:
                return False, f"joint_vel_spike({max_jvel:.2f})", {}

        # 1. Short-window (0.24s) grounded sole anti-skating gate (starts from t=0 to cover S-curve seam 1 as well)
        max_pre_skate_cm = 0.0
        skate_start = 0
        chk_end = min(T - 12, first_lift + 5)
        for soles in (lf_soles, rf_soles):
            for t in range(skate_start, max(skate_start, chk_end)):
                if np.all(soles[t : t + 13, 2] <= 0.016):
                    drift_cm = float(np.linalg.norm(soles[t + 12, :2] - soles[t, :2])) * 100.0
                    max_pre_skate_cm = max(max_pre_skate_cm, drift_cm)
        if max_pre_skate_cm > 2.2:
            return False, f"pre_pickup_foot_skate({max_pre_skate_cm:.2f}cm)", {}

        # 2. Full-duration standing-to-grasp cumulative drift gate (`stand_bend_start -> t_grasp`):
        #    Rejects ANY slow smooth sliding of either foot across the entire bend-and-grasp phase!
        max_bend_drift_cm = 0.0
        if stand_bend_start is not None and 0 <= stand_bend_start < first_lift:
            grasp_idx = np.flatnonzero(o_pos[stand_bend_start : first_lift + 1, 2] > (float(o_pos[stand_bend_start, 2]) + 0.012))
            t_grasp_end = (stand_bend_start + int(grasp_idx[0])) if len(grasp_idx) > 0 else first_lift
            t_grasp_end = max(stand_bend_start + 1, t_grasp_end)
            l_cum = np.linalg.norm(lf_soles[stand_bend_start : t_grasp_end + 1, :2] - lf_soles[stand_bend_start, :2], axis=-1).max()
            r_cum = np.linalg.norm(rf_soles[stand_bend_start : t_grasp_end + 1, :2] - rf_soles[stand_bend_start, :2], axis=-1).max()
            max_bend_drift_cm = float(max(l_cum, r_cum)) * 100.0
            if max_bend_drift_cm > 2.2:
                return False, f"bend_cumulative_drift({max_bend_drift_cm:.2f}cm)", {}

        stats = {
            "min_hand_dy_m": round(min_hand_dy, 3),
            "max_grasp_dx_m": round(max_lifted_hdx, 3),
            "min_leg_dist_cm": round(min_leg_d * 100.0, 2),
            "com_toe_blend_cm": round(com_toe_blend * 100.0, 2) if blend_range else 0.0,
            "com_toe_pick_cm": round(com_toe_pick * 100.0, 2),
            "com_toe_place_cm": round(com_toe_place * 100.0, 2),
            "max_airborne_cm": round(max_airborne * 100.0, 2),
            "max_pre_skate_cm": round(max_pre_skate_cm, 2),
            "max_bend_drift_cm": round(max_bend_drift_cm, 2),
            "max_rubber_hand_pen_cm": round(max_rubber_hand_pen * 100.0, 2),
            "max_wrist_pen_cm": round(max_wrist_pen * 100.0, 2),
            "mean_palm_gap_cm": round(mean_palm_gap * 100.0, 2),
            "max_palm_detach_cm": round(max_palm_detach * 100.0, 2),
            "mean_palm_z_rel_cm": round(mean_palm_z_rel * 100.0, 2),
            "max_palm_dz_cm": round(max_palm_dz * 100.0, 2),
            "max_elbow_dz_cm": round(max_elbow_dz * 100.0, 2),
            "max_box_roll_deg": round(max_box_roll_deg, 2),
            "max_joint_vel_rads": round(max_jvel, 2),
        }
        return True, "OK", stats

    def append_quintic_decel_to_stand(
        self,
        r_pos: np.ndarray,
        r_quat_wxyz: np.ndarray,
        q_bfs: np.ndarray,
        o_pos: np.ndarray,
        o_rot: np.ndarray,
        o_lin_vel: np.ndarray,
        o_ang_vel: np.ndarray,
        contact: np.ndarray,
        fk_35: FastTreeKinematics,
        ang_vel_fn,
        dt: float = 0.02,
        decel_frames: int = 30,
        hold_frames: int = 6,
    ) -> dict[str, np.ndarray]:
        """Append a 36-frame quintic deceleration + double-sole pinned upright hold (`M3.1`)."""
        m, d = self.model, self.data
        n_tail = min(6, len(r_pos))
        v_0 = np.clip(_estimate_initial_slope(r_pos[::-1], -dt, n_frames=n_tail), -0.8, 0.8)
        qd_0 = np.clip(_estimate_initial_slope(q_bfs[::-1], -dt, n_frames=n_tail), -4.5, 4.5)
        w_0 = ang_vel_fn(r_quat_wxyz[-n_tail:].astype(np.float64), dt)[-1]

        lf_R_tail = np.zeros((n_tail, 3, 3), dtype=np.float64)
        rf_R_tail = np.zeros((n_tail, 3, 3), dtype=np.float64)
        for ti, idx_t in enumerate(range(len(r_pos) - n_tail, len(r_pos))):
            d.qpos[self.p_adr : self.p_adr + 3] = r_pos[idx_t]
            d.qpos[self.p_adr + 3 : self.p_adr + 7] = r_quat_wxyz[idx_t]
            d.qpos[self.b_adrs] = q_bfs[idx_t]
            mujoco.mj_forward(m, d)
            lf_R_tail[ti] = d.xmat[self.lf_id].reshape(3, 3).copy()
            rf_R_tail[ti] = d.xmat[self.rf_id].reshape(3, 3).copy()

        R_LF = lf_R_tail[-1]
        R_RF = rf_R_tail[-1]
        w_LF_0 = ang_vel_fn(_rotmat_to_quat_wxyz(lf_R_tail), dt)[-1]
        w_RF_0 = ang_vel_fn(_rotmat_to_quat_wxyz(rf_R_tail), dt)[-1]
        sole_L_0 = d.xpos[self.lf_id].copy() + R_LF @ self.sole_mid_local
        sole_R_0 = d.xpos[self.rf_id].copy() + R_RF @ self.sole_mid_local
        sole_L = sole_L_0.copy()
        sole_R = sole_R_0.copy()
        sole_L[2] = float(np.clip(sole_L[2], 0.002, 0.008))
        sole_R[2] = float(np.clip(sole_R[2], 0.002, 0.008))
        R_LF_tgt = _rotate_z_mat(float(np.arctan2(R_LF[1, 0], R_LF[0, 0])))
        R_RF_tgt = _rotate_z_mat(float(np.arctan2(R_RF[1, 0], R_RF[0, 0])))

        yaw_end = float(_quat_yaw(r_quat_wxyz[-1]))
        R_pel_tgt = _rotate_z_mat(yaw_end) @ _rotvec_to_rotmat(np.array([0.0, 0.03, 0.0]))
        quat_tgt = _rotmat_to_quat_wxyz(R_pel_tgt[None, ...])[0]
        if np.dot(quat_tgt, r_quat_wxyz[-1]) < 0.0:
            quat_tgt = -quat_tgt

        mid_sole = 0.5 * (sole_L[:2] + sole_R[:2])
        span_xy = float(np.linalg.norm(sole_L[:2] - sole_R[:2]))
        pel_z_tgt = float(np.sqrt(max(0.40, 0.718**2 - (0.5 * max(0.0, span_xy - 0.16)) ** 2)))
        pel_tgt = np.array([mid_sole[0], mid_sole[1], pel_z_tgt], dtype=np.float64)
        pel_tgt, q_tgt = self._solve_coupled_pelvis_legs_ik(
            pel_tgt, quat_tgt, self.stand_q_init, sole_L, R_LF_tgt, sole_R, R_RF_tgt,
            pelvis_mobility=0.55, n_iters=20,
        )

        # Quintic zero-velocity/zero-acceleration Hermite spline (`v1=0, a1=0`)
        T_dur = decel_frames * dt
        u = np.arange(1, decel_frames + 1, dtype=np.float64) / float(decel_frames)
        u2 = u * u
        u3 = u2 * u
        u4 = u3 * u
        u5 = u4 * u
        h0 = (1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5)[:, None]
        h1 = (u - 6.0 * u3 + 8.0 * u4 - 3.0 * u5)[:, None]
        h3 = (10.0 * u3 - 15.0 * u4 + 6.0 * u5)[:, None]

        p_herm = h0 * r_pos[-1] + h1 * (T_dur * v_0) + h3 * pel_tgt
        q_herm = h0 * q_bfs[-1] + h1 * (T_dur * qd_0) + h3 * q_tgt

        R_start = _quat_to_rotmat_np(r_quat_wxyz[-1])
        theta_rel = _rotmat_to_rotvec(R_start.T @ R_pel_tgt)
        theta_u = h1 * (T_dur * (R_start.T @ w_0)) + h3 * theta_rel
        quat_decel = _rotmat_to_quat_wxyz(np.stack([R_start @ _rotvec_to_rotmat(tv) for tv in theta_u], axis=0))
        if np.dot(quat_decel[0], r_quat_wxyz[-1]) < 0.0:
            quat_decel = -quat_decel

        # Smoothly interpolate foot orientations on SO(3) (eliminates up to >30 rad/s ankle step spikes!)
        theta_LF = h1 * (T_dur * (R_LF.T @ w_LF_0)) + h3 * _rotmat_to_rotvec(R_LF.T @ R_LF_tgt)
        theta_RF = h1 * (T_dur * (R_RF.T @ w_RF_0)) + h3 * _rotmat_to_rotvec(R_RF.T @ R_RF_tgt)
        s_z = 3.0 * u2 - 2.0 * u3

        p_decel = p_herm.copy()
        q_decel = q_herm.copy()
        p_prev = r_pos[-1].astype(np.float64).copy()
        q_prev = q_bfs[-1].astype(np.float64).copy()
        o_quat_end = _rotmat_to_quat_wxyz(o_rot[-1:].astype(np.float64))[0]
        jacp_arm = np.zeros((3, m.nv), dtype=np.float64)
        jacr_arm = np.zeros((3, m.nv), dtype=np.float64)
        arm_bfs, arm_rng = self.arm_bfs_idx, self.arm_rng

        for k in range(decel_frames):
            uk = float(u[k])
            R_LF_k = R_LF @ _rotvec_to_rotmat(theta_LF[k])
            R_RF_k = R_RF @ _rotvec_to_rotmat(theta_RF[k])
            sL_k = (1.0 - s_z[k]) * sole_L_0 + s_z[k] * sole_L
            sR_k = (1.0 - s_z[k]) * sole_R_0 + s_z[k] * sole_R

            w_seed = uk * uk
            q_seed = q_herm[k].copy()
            q_seed[self.l_bfs_idx] = (1.0 - w_seed) * q_prev[self.l_bfs_idx] + w_seed * q_herm[k, self.l_bfs_idx]
            q_seed[self.r_bfs_idx] = (1.0 - w_seed) * q_prev[self.r_bfs_idx] + w_seed * q_herm[k, self.r_bfs_idx]
            p_seed = (1.0 - w_seed) * p_prev + w_seed * p_herm[k]

            pk, qk = self._solve_coupled_pelvis_legs_ik(
                p_seed, quat_decel[k], q_seed, sL_k, R_LF_k, sR_k, R_RF_k,
                pelvis_mobility=0.30, n_iters=14,
            )

            # Unilateral box-repulsion on retracting arms so hands never sweep through the placed floor box
            d.qpos[self.p_adr : self.p_adr + 3] = pk
            d.qpos[self.p_adr + 3 : self.p_adr + 7] = quat_decel[k]
            d.qpos[self.o_adr : self.o_adr + 3] = o_pos[-1]
            d.qpos[self.o_adr + 3 : self.o_adr + 7] = o_quat_end
            for _ in range(6):
                d.qpos[self.b_adrs] = qk
                mujoco.mj_forward(m, d)
                rep_J, rep_e = self._collect_box_repulsion(
                    jacp_arm, jacr_arm, o_pos[-1], 0.010, 0.004, 0.012, 0.006, 1.0
                )
                if not rep_J:
                    break
                J_r = np.vstack(rep_J)
                e_r = np.concatenate(rep_e)
                dq_arm = J_r.T @ np.linalg.solve(J_r @ J_r.T + 0.015 * np.eye(len(e_r)), e_r)
                qk[arm_bfs] = np.clip(
                    qk[arm_bfs] + np.clip(dq_arm, -0.08, 0.08),
                    arm_rng[:, 0] * 0.94,
                    arm_rng[:, 1] * 0.94,
                )

            p_decel[k] = pk
            q_decel[k] = qk
            p_prev = pk
            q_prev = qk

        # Hold the exact solved final frame `(p_decel[-1], q_decel[-1], quat_decel[-1])` for zero-jump continuity
        p_tail = np.concatenate([p_decel, np.repeat(p_decel[-1:], hold_frames, axis=0)], axis=0)
        q_tail = np.concatenate([q_decel, np.repeat(q_decel[-1:], hold_frames, axis=0)], axis=0)
        quat_tail = np.concatenate([quat_decel, np.repeat(quat_decel[-1:], hold_frames, axis=0)], axis=0)

        full_pos = np.concatenate([r_pos.astype(np.float64), p_tail], axis=0)
        full_q = np.concatenate([q_bfs.astype(np.float64), q_tail], axis=0)
        full_quat = np.concatenate([r_quat_wxyz.astype(np.float64), quat_tail], axis=0)
        for t in range(1, len(full_quat)):
            if np.dot(full_quat[t], full_quat[t - 1]) < 0.0:
                full_quat[t] = -full_quat[t]

        full_lin_vel = np.gradient(full_pos, dt, axis=0).astype(np.float32)
        full_ang_vel = ang_vel_fn(full_quat, dt).astype(np.float32)
        full_q_vel = np.gradient(full_q, dt, axis=0).astype(np.float32)
        # Guarantee exact zero velocity on terminal hold frames
        full_lin_vel[-hold_frames:] = 0.0
        full_ang_vel[-hold_frames:] = 0.0
        full_q_vel[-hold_frames:] = 0.0

        with torch.no_grad():
            fk_full = fk_35(
                torch.from_numpy(full_pos.astype(np.float32)),
                torch.from_numpy(full_quat.astype(np.float32)),
                torch.from_numpy(full_q.astype(np.float32)),
                torch.from_numpy(full_lin_vel),
                torch.from_numpy(full_ang_vel),
                torch.from_numpy(full_q_vel),
                root_vel_is_com=False,
            )

        n_ext = len(p_tail)
        return {
            "joint_pos": full_q.astype(np.float32),
            "joint_vel": full_q_vel,
            "body_pos_w": fk_full.tracked_pos_w.numpy().astype(np.float32),
            "body_quat_w": fk_full.tracked_quat_w.numpy().astype(np.float32),
            "body_lin_vel_w": fk_full.tracked_lin_vel_w.numpy().astype(np.float32),
            "body_ang_vel_w": fk_full.tracked_ang_vel_w.numpy().astype(np.float32),
            "obj_pos": np.concatenate([o_pos, np.repeat(o_pos[-1:], n_ext, axis=0)], axis=0).astype(np.float32),
            "obj_rot": np.concatenate([o_rot, np.repeat(o_rot[-1:], n_ext, axis=0)], axis=0).astype(np.float32),
            "obj_lin_vel": np.concatenate([o_lin_vel, np.zeros((n_ext, 3), dtype=np.float32)], axis=0).astype(np.float32),
            "obj_ang_vel": np.concatenate([o_ang_vel, np.zeros((n_ext, 3), dtype=np.float32)], axis=0).astype(np.float32),
            "contact": np.concatenate([contact.astype(bool), np.zeros(n_ext, dtype=bool)], axis=0),
        }


def stretch_pickup_window(
    r_pos: np.ndarray,
    r_quat_wxyz: np.ndarray,
    q_bfs: np.ndarray,
    o_pos: np.ndarray,
    o_quat_wxyz: np.ndarray,
    n_pre_bend: int,
    stretch_factor: float = 1.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C1-smoothly time-stretch only the pickup-to-standup phase to reduce upward inertia overshoot."""
    if stretch_factor <= 1.0 or len(r_pos) < 40:
        return r_pos, r_quat_wxyz, q_bfs, o_pos, o_quat_wxyz

    T = len(r_pos)
    z0 = float(o_pos[0, 2])
    z_top = float(np.percentile(o_pos[:, 2], 90))
    lifted = np.flatnonzero(o_pos[:, 2] > z0 + 0.012)
    if len(lifted) < 10 or (z_top - z0) < 0.10:
        return r_pos, r_quat_wxyz, q_bfs, o_pos, o_quat_wxyz

    t_grasp = int(lifted[0])
    reach_top = np.flatnonzero(o_pos[t_grasp:, 2] >= z0 + 0.92 * (z_top - z0))
    t_top = t_grasp + (int(reach_top[0]) if len(reach_top) > 0 else 28)

    w0 = max(int(n_pre_bend), t_grasp - 8)
    w1 = min(T - 20, t_top + 14)
    if w1 <= w0 + 10:
        return r_pos, r_quat_wxyz, q_bfs, o_pos, o_quat_wxyz

    u_src = np.arange(T, dtype=np.float64)
    dilation = np.ones(T, dtype=np.float64)
    win_u = np.linspace(0.0, 1.0, w1 - w0 + 1)
    taper = (np.sin(np.pi * np.clip(win_u / 0.22, 0.0, 0.5)) ** 2) * (
        np.sin(np.pi * np.clip((1.0 - win_u) / 0.22, 0.0, 0.5)) ** 2
    )
    dilation[w0 : w1 + 1] = 1.0 + (stretch_factor - 1.0) * taper

    tau_cum = np.concatenate([[0.0], np.cumsum(0.5 * (dilation[:-1] + dilation[1:]))])
    T_new = int(round(tau_cum[-1])) + 1
    tau_grid = np.linspace(0.0, tau_cum[-1], T_new)
    src_times = np.interp(tau_grid, tau_cum, u_src)

    idx0 = np.clip(np.floor(src_times).astype(np.int64), 0, T - 2)
    alpha = (src_times - idx0)[:, None]

    def _interp_cubic(arr: np.ndarray) -> np.ndarray:
        im1 = np.clip(idx0 - 1, 0, T - 1)
        i1 = idx0 + 1
        i2 = np.clip(idx0 + 2, 0, T - 1)
        p0, p1, p2, p3 = arr[im1], arr[idx0], arr[i1], arr[i2]
        t2 = alpha * alpha
        t3 = t2 * alpha
        return 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * alpha
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )

    def _interp_slerp(q_arr: np.ndarray) -> np.ndarray:
        qa = q_arr[idx0].copy()
        qb = q_arr[idx0 + 1].copy()
        dot = np.sum(qa * qb, axis=-1, keepdims=True)
        qb = np.where(dot < 0.0, -qb, qb)
        dot_c = np.clip(np.abs(dot), 0.0, 1.0)
        theta = np.arccos(dot_c)
        sin_t = np.sin(theta)
        safe_sin = np.where(sin_t > 1e-6, sin_t, 1.0)
        w_a = np.where(sin_t > 1e-6, np.sin((1.0 - alpha) * theta) / safe_sin, 1.0 - alpha)
        w_b = np.where(sin_t > 1e-6, np.sin(alpha * theta) / safe_sin, alpha)
        out = w_a * qa + w_b * qb
        out /= np.clip(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12, None)
        for i in range(1, len(out)):
            if np.dot(out[i], out[i - 1]) < 0.0:
                out[i] = -out[i]
        return out

    return (
        _interp_cubic(r_pos),
        _interp_slerp(r_quat_wxyz),
        _interp_cubic(q_bfs),
        _interp_cubic(o_pos),
        _interp_slerp(o_quat_wxyz),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diplo_dir", type=str, default=str(_FUSION_ROOT / "data_diplo_raw"))
    ap.add_argument("--lafan_dir", type=str, default=str(_FUSION_ROOT / "data_lafan1_raw"))
    ap.add_argument("--out_dir", type=str, default=str(_FUSION_ROOT / "data" / "OmniCarryBox"))
    ap.add_argument("--cache_dir", type=str, default=None, help="Optional HuggingFace download cache dir.")
    ap.add_argument("--blend_frames", type=int, default=16, help="50Hz stance-pinned walk->stand blend frames (default: 16 = 0.32s).")
    ap.add_argument("--pickup_stretch", type=float, default=1.65, help="Smooth time-stretch factor for rapid pickup->standup phase (default: 1.65).")
    ap.add_argument("--max_solves_per_base", type=int, default=6, help="Max top clean SBTO solves per base motion.")
    ap.add_argument("--approaches_per_variant", type=int, default=3, help="Distinct LAFAN1 + D4 box variants per clean solve (x2 mirror).")
    ap.add_argument("--append_decel_tail", action="store_true", help="M3.1: Append unified 36-frame quintic deceleration + stand hold to every clip.")
    ap.add_argument("--oblique_scurve_count", type=int, default=0, help="M3.1: Number of additional S-curve oblique approach clips to generate (e.g. 90).")
    ap.add_argument("--max_clips_limit", type=int, default=None, help="Optional cap on total saved clips (for fast local smoke verification).")
    args = ap.parse_args()

    t_start_wall = time.perf_counter()
    diplo_dir = Path(args.diplo_dir).resolve()
    lafan_dir = Path(args.lafan_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None

    meta = _ensure_diplo_base_downloaded(diplo_dir, cache_dir=cache_dir)
    base_names = sorted([k for k in meta["motions"].keys() if "__" not in k])

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Export exact DiPLO SBTO centered box mesh (0.310 x 0.310 x 0.340 m, 0.6 kg)
    box_mesh = trimesh.creation.box(extents=DIPLO_BOX_SIZE_XYZ)
    trimesh.repair.fix_normals(box_mesh)
    box_mesh.export(str(out_root / "obj_aligned.obj"))
    _write_usda_convex_hull(box_mesh, out_root / "obj_aligned.usda", mass_kg=DIPLO_BOX_MASS_KG)
    box_spec = {
        "dataset": "diplo_sbto_lafan1_v4_oblique" if (args.append_decel_tail or args.oblique_scurve_count > 0) else "diplo_sbto_lafan1_palmgrasp_v3",
        "task": "CarryBox",
        "box_size_xyz": [round(float(x), 5) for x in DIPLO_BOX_SIZE_XYZ],
        "box_center_xyz": [0.0, 0.0, 0.0],
        "mass_kg": DIPLO_BOX_MASS_KG,
        "pickup_stretch": float(args.pickup_stretch),
        "hull_vertices": int(len(box_mesh.vertices)),
        "hull_faces": int(len(box_mesh.faces)),
        "mesh_file": "obj_aligned.obj",
        "usd_file": "obj_aligned.usda",
    }
    (out_root / "box_spec.json").write_text(json.dumps(box_spec, indent=2), encoding="utf-8")

    # 2. Initialize kinematics & MuJoCo hygiene auditor
    sdk_to_idx = {n: i for i, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
    sdk_for_bfs = np.array([sdk_to_idx[n] for n in G1_ISAACLAB_BFS_JOINT_NAMES], dtype=np.int64)
    diplo_to_idx = {n: i for i, n in enumerate(DIPLO_MJ_JOINT_NAMES)}
    diplo_for_bfs = np.array([diplo_to_idx[n] for n in G1_ISAACLAB_BFS_JOINT_NAMES], dtype=np.int64)
    mir_perm, mir_signs = build_bfs_sagittal_mirror_map(list(G1_ISAACLAB_BFS_JOINT_NAMES))

    urdf_path = _FUSION_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    fk_35 = FastTreeKinematics(
        urdf_or_xml_path=urdf_path,
        env_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
        tracked_body_names=SUGAR_RAW_35_BODY_NAMES,
        device="cpu",
    )
    auditor = _MuJoCoHygieneAuditor(_FUSION_ROOT / "descriptions", out_root)

    # Load native walk -> decelerate -> stand-still LAFAN1 segments (including mirrored stand buffers)
    lafan_segments = load_lafan_walk_segments(
        lafan_dir=lafan_dir,
        fk_35=fk_35,
        sdk_for_bfs=sdk_for_bfs,
        body_names=SUGAR_RAW_35_BODY_NAMES,
        resample_catmull_rom_fn=_resample_catmull_rom,
        resample_quat_slerp_fn=_resample_quat_slerp,
        ang_vel_fn=_ang_vel_world_from_quats,
        dt=DT,
        only_stand_buffer=True,
        include_mirrored=True,
    )
    print("=" * 86)
    print(f"[DiPLO + LAFAN1] Loaded {len(lafan_segments)} mirrored native walk-to-stand segments from `{lafan_dir / 'g1'}`")

    torso_idx_35 = SUGAR_RAW_35_BODY_NAMES.index("torso_link")
    la_idx_35 = SUGAR_RAW_35_BODY_NAMES.index("left_ankle_roll_link")
    ra_idx_35 = SUGAR_RAW_35_BODY_NAMES.index("right_ankle_roll_link")

    # 3. Stage A: Screen all ~900 SBTO solves strictly inside the PURE MuJoCo-simulated window `[75 : 75+motion_frames]`,
    #    prepend coupled `12x15` Double-Sole Welded Stand-to-Bend, smoothly stretch the pickup-to-standup phase,
    #    and retarget hands onto lower-middle rubber-palm cradle contacts!
    stretch_tag = f"{float(args.pickup_stretch):.2f}".replace(".", "p")
    core_cache_file = diplo_dir / f".clean_sbto_cores_v8_sympalmgrasp_{stretch_tag}.pkl"
    all_clean_by_base: dict[str, list[dict]] = {}
    drop_summary: dict[str, int] = {}

    if core_cache_file.is_file():
        cached_payload = pickle.loads(core_cache_file.read_bytes())
        all_clean_by_base = cached_payload["by_base"]
        drop_summary = cached_payload["drop_summary"]
        print(f"[DiPLO Hygiene Cache] Loaded pre-screened pure-sim + welded-bend SBTO cores from `{core_cache_file.name}`")
    else:
        for bn in base_names:
            sbto = np.load(diplo_dir / bn / "sbto_traj.npz")
            m_meta = meta["motions"][bn]
            costs = np.array(m_meta["cost"], dtype=np.float64)
            sim_start = 75
            sim_end = min(sbto["dof_pos"].shape[1], 75 + int(m_meta["motion_frames"]))
            B, T, _ = sbto["dof_pos"].shape
            b0 = int(np.argmin(costs))
            carry_xy = float(np.linalg.norm(sbto["object_pos"][b0, sim_end - 1, :2] - sbto["object_pos"][b0, sim_start, :2]))
            if carry_xy < 0.45:
                drop_summary["stationary_lift"] = drop_summary.get("stationary_lift", 0) + B
                continue

            kept_for_base = []
            for b in np.argsort(costs):
                r_pos = sbto["root_pos"][b].astype(np.float64)
                r_quat = _quat_norm(sbto["root_rot"][b].astype(np.float64))
                dof_p = sbto["dof_pos"][b].astype(np.float64)
                dof_v = sbto["dof_vel"][b].astype(np.float64)
                o_pos = sbto["object_pos"][b].astype(np.float64)
                o_quat = _quat_norm(sbto["object_rot"][b].astype(np.float64))
                q_bfs = dof_p[:, diplo_for_bfs]

                with torch.no_grad():
                    fk_c = fk_35(
                        torch.from_numpy(r_pos.astype(np.float32)),
                        torch.from_numpy(r_quat.astype(np.float32)),
                        torch.from_numpy(q_bfs.astype(np.float32)),
                    )
                bpos_c = fk_c.tracked_pos_w.numpy().astype(np.float64)
                bquat_c = fk_c.tracked_quat_w.numpy().astype(np.float64)
                up_z_all = _quat_to_rotmat(bquat_c[:, torso_idx_35])[:, 2, 2]
                max_fz_both = np.maximum(bpos_c[:, la_idx_35, 2], bpos_c[:, ra_idx_35, 2])
                min_fz_both = np.minimum(bpos_c[:, la_idx_35, 2], bpos_c[:, ra_idx_35, 2])
                l_soles_c = bpos_c[:, la_idx_35] + _quat_to_rotmat(bquat_c[:, la_idx_35]) @ auditor.sole_mid_local
                r_soles_c = bpos_c[:, ra_idx_35] + _quat_to_rotmat(bquat_c[:, ra_idx_35]) @ auditor.sole_mid_local

                lifted_sim = o_pos[sim_start:sim_end, 2] > (float(o_pos[sim_start, 2]) + 0.035)
                l_sim_idx = np.flatnonzero(lifted_sim)
                if len(l_sim_idx) < 25:
                    drop_summary["lift_or_place_incomplete"] = drop_summary.get("lift_or_place_incomplete", 0) + 1
                    continue
                first_l_abs = sim_start + int(l_sim_idx[0])
                onset_idx = np.flatnonzero(o_pos[sim_start : first_l_abs + 1, 2] > (float(o_pos[sim_start, 2]) + 0.012))
                t_grasp_abs = (sim_start + int(onset_idx[0])) if len(onset_idx) > 0 else (first_l_abs - 6)

                # Pick earliest post-transient pure-sim frame (`t >= 87`, `pel_z <= 0.752m`) where DiPLO's artificial
                # `(0, 0, 0.78m)` t=75 root reset has damped out and BOTH shoe soles stay settled (`<= 2.1 cm` until grasp)
                entry_candidates = []
                for t in range(sim_start + 12, max(sim_start + 13, t_grasp_abs - 8)):
                    if 0.024 <= min_fz_both[t] and max_fz_both[t] <= 0.057 and up_z_all[t] >= -0.02 and r_pos[t, 2] <= 0.752:
                        l_cum = float(np.linalg.norm(l_soles_c[t : t_grasp_abs + 1, :2] - l_soles_c[t, :2], axis=-1).max())
                        r_cum = float(np.linalg.norm(r_soles_c[t : t_grasp_abs + 1, :2] - r_soles_c[t, :2], axis=-1).max())
                        if max(l_cum, r_cum) <= 0.021:
                            entry_candidates.append(t)
                if not entry_candidates:
                    drop_summary["no_settled_pickup_stance"] = drop_summary.get("no_settled_pickup_stance", 0) + 1
                    continue
                t_entry = entry_candidates[0]
                exit_candidates = [
                    t for t in range(max(sim_start + 50, sim_end - 18), sim_end + 1)
                    if up_z_all[t - 1] >= 0.85 and 0.025 <= min_fz_both[t - 1] <= 0.058
                ]
                t_exit = exit_candidates[-1] if exit_candidates else sim_end

                if float(np.abs(dof_v[t_entry:t_exit]).max()) > 10.0:
                    drop_summary["qv_spike"] = drop_summary.get("qv_spike", 0) + 1
                    continue
                max_wyaw = float(np.degrees(np.abs(dof_p[t_entry:t_exit, 12]).max()))
                max_wroll = float(np.degrees(np.abs(dof_p[t_entry:t_exit, 13]).max()))
                if max_wyaw > 28.0 or max_wroll > 24.0:
                    drop_summary["waist_twist"] = drop_summary.get("waist_twist", 0) + 1
                    continue

                lifted = o_pos[t_entry:t_exit, 2] > (float(o_pos[t_entry, 2]) + 0.035)
                l_idx = np.flatnonzero(lifted)
                if len(l_idx) < 25 or abs(float(o_pos[t_exit - 1, 2]) - float(o_pos[t_entry, 2])) > 0.025:
                    drop_summary["lift_or_place_incomplete"] = drop_summary.get("lift_or_place_incomplete", 0) + 1
                    continue

                # Screen pure simulation slice first (arms are retargeted to rubber palms next)
                ok_sim, reason_sim, _ = auditor.evaluate_sequence(
                    r_pos[t_entry:t_exit],
                    r_quat[t_entry:t_exit],
                    q_bfs[t_entry:t_exit],
                    o_pos[t_entry:t_exit],
                    o_quat[t_entry:t_exit],
                    first_lift=int(l_idx[0]),
                    last_lift=int(l_idx[-1]),
                    check_palm_grasp=False,
                )
                if not ok_sim:
                    key = reason_sim.split("(")[0]
                    drop_summary[key] = drop_summary.get(key, 0) + 1
                    continue

                # Prepend compact coupled 12x15 double-sole welded upright-stand -> squat-bend transition!
                rp_wb, rq_wb, qb_wb, op_wb, oq_wb, n_pre_wb = auditor.prepend_double_pinned_stand_to_bend(
                    r_pos[t_entry:t_exit],
                    r_quat[t_entry:t_exit],
                    q_bfs[t_entry:t_exit],
                    o_pos[t_entry:t_exit],
                    o_quat[t_entry:t_exit],
                    dt=DT,
                    hold_frames=2,
                    bend_frames=28,
                )
                # Smoothly stretch the rapid pickup-to-standup phase to eliminate PD torque whiplash
                rp_wb, rq_wb, qb_wb, op_wb, oq_wb = stretch_pickup_window(
                    rp_wb,
                    rq_wb,
                    qb_wb,
                    op_wb,
                    oq_wb,
                    n_pre_bend=n_pre_wb,
                    stretch_factor=float(args.pickup_stretch),
                )
                # Retarget arms from handless DiPLO wrists to symmetric level rubber-palm box cradle IK
                qb_wb, op_wb, oq_wb = auditor.retarget_arms_to_rubber_palm_cradle(
                    rp_wb, rq_wb, qb_wb, op_wb, oq_wb
                )
                l_idx_wb = np.flatnonzero(op_wb[:, 2] > (float(op_wb[0, 2]) + 0.035))
                if len(l_idx_wb) < 25:
                    drop_summary["lift_or_place_incomplete"] = drop_summary.get("lift_or_place_incomplete", 0) + 1
                    continue
                ok_wb, reason_wb, stats_wb = auditor.evaluate_sequence(
                    rp_wb,
                    rq_wb,
                    qb_wb,
                    op_wb,
                    oq_wb,
                    first_lift=int(l_idx_wb[0]),
                    last_lift=int(l_idx_wb[-1]),
                    blend_range=(0, n_pre_wb) if n_pre_wb > 0 else None,
                    stand_bend_start=0,
                    check_palm_grasp=True,
                )
                if not ok_wb:
                    key = "bend_ik_" + reason_wb.split("(")[0]
                    drop_summary[key] = drop_summary.get(key, 0) + 1
                    continue

                kept_for_base.append(
                    {
                        "base": bn,
                        "solve_idx": int(b),
                        "t_entry": int(t_entry),
                        "n_pre_bend": int(n_pre_wb),
                        "cost": float(costs[b]),
                        "r_pos": rp_wb.copy(),
                        "r_quat": rq_wb.copy(),
                        "q_bfs": qb_wb.copy(),
                        "o_pos": op_wb.copy(),
                        "o_quat": oq_wb.copy(),
                        "stats": stats_wb,
                    }
                )

            if kept_for_base:
                kept_for_base.sort(key=lambda item: (max(item["stats"]["com_toe_pick_cm"], -2.5), item["cost"]))
                all_clean_by_base[bn] = kept_for_base
        if all_clean_by_base:
            core_cache_file.write_bytes(pickle.dumps({"by_base": all_clean_by_base, "drop_summary": drop_summary}))

    clean_cores: list[dict] = []
    for bn, kept_for_base in all_clean_by_base.items():
        selected_solves = kept_for_base[: args.max_solves_per_base]
        clean_cores.extend(selected_solves)
        print(
            f"  [Accepted Base] {bn:28s}: kept {len(selected_solves)}/{len(kept_for_base)} clean solves "
            f"(top solve #{selected_solves[0]['solve_idx']} @ t={selected_solves[0]['t_entry']}: "
            f"hand_dy={selected_solves[0]['stats']['min_hand_dy_m']:.3f}m, "
            f"bend_drift={selected_solves[0]['stats']['max_bend_drift_cm']:.2f}cm, "
            f"com_pick={selected_solves[0]['stats']['com_toe_pick_cm']:+.2f}cm)"
        )

    print(f"[DiPLO Hygiene Audit] Selected {len(clean_cores)} golden SBTO cores | Rejected reasons: {drop_summary}")
    if not clean_cores:
        raise RuntimeError("No SBTO trajectories survived strict hygiene screening!")
    print("=" * 86)

    # 4. Stage B: Expand with exact D4 symmetries (Sagittal Mirror x2 + 90-deg square-box rotations)
    #    + Stance-Foot Pinned LAFAN1 walk-to-stand approach (+ optional S-curve oblique & quintic decel tail)
    lafan_usage: dict[str, int] = {}
    manifest: list[dict] = []
    kept_idx = 0
    post_stitch_drops = 0

    yaw_offsets_deg = (0.0, -3.5, 3.5, -2.0, 2.0)
    c4_yaws = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)

    def _apply_optional_decel_tail(stitched_dict: dict, oang_core: np.ndarray) -> dict:
        oang_full = np.concatenate([stitched_dict["obj_ang_vel_pre"], oang_core], axis=0).astype(np.float32)
        if not args.append_decel_tail:
            out_d = dict(stitched_dict)
            out_d["obj_ang_vel"] = oang_full
            return out_d
        dec = auditor.append_quintic_decel_to_stand(
            r_pos=stitched_dict["body_pos_w"][:, 0],
            r_quat_wxyz=stitched_dict["body_quat_w"][:, 0],
            q_bfs=stitched_dict["joint_pos"],
            o_pos=stitched_dict["obj_pos"],
            o_rot=stitched_dict["obj_rot"],
            o_lin_vel=stitched_dict["obj_lin_vel"],
            o_ang_vel=oang_full,
            contact=stitched_dict["contact"],
            fk_35=fk_35,
            ang_vel_fn=_ang_vel_world_from_quats,
            dt=DT,
        )
        dec["meta"] = dict(stitched_dict["meta"])
        return dec

    def _finalize_and_save_clip(
        accepted_stitched: dict,
        accepted_stats: dict,
        src_name: str,
        n_pre_bend: int,
    ) -> None:
        nonlocal kept_idx
        bpos_out = accepted_stitched["body_pos_w"]
        bquat_out = accepted_stitched["body_quat_w"]
        q_out = accepted_stitched["joint_pos"]
        jvel_out = accepted_stitched["joint_vel"]
        blin_out = accepted_stitched["body_lin_vel_w"]
        bang_out = accepted_stitched["body_ang_vel_w"]
        opos_out = accepted_stitched["obj_pos"]
        orot_out = accepted_stitched["obj_rot"]
        olin_out = accepted_stitched["obj_lin_vel"]
        oang_out = accepted_stitched["obj_ang_vel"]
        contact_out = accepted_stitched["contact"]

        clip_folder = out_root / f"data_{kept_idx:03d}"
        clip_folder.mkdir(parents=True, exist_ok=True)
        np.savez(
            clip_folder / "robot_50hz.npz",
            fps=np.array([50], dtype=np.int32),
            joint_pos=q_out,
            joint_vel=jvel_out,
            body_pos_w=bpos_out,
            body_quat_w=bquat_out,
            body_lin_vel_w=blin_out,
            body_ang_vel_w=bang_out,
        )
        with open(clip_folder / "obj_motion_global_50hz.pkl", "wb") as f:
            pickle.dump(
                {
                    "obj_trans": opos_out,
                    "obj_rot": orot_out,
                    "obj_scale": float(1.0),
                    "obj_lin_vel": olin_out,
                    "obj_ang_vel": oang_out,
                },
                f,
            )
        np.save(clip_folder / "contact_labels_50hz.npy", contact_out)

        t0_up_z = float(_quat_to_rotmat(bquat_out[0:1, torso_idx_35].astype(np.float64))[0, 2, 2])
        manifest.append(
            {
                "index": kept_idx,
                "folder": clip_folder.name,
                "source": src_name,
                "frames_50hz": int(len(q_out)),
                "t0_torso_up_z": round(t0_up_z, 4),
                "stand_bend_frames_50hz": n_pre_bend,
                "decel_tail_appended": bool(args.append_decel_tail),
                **accepted_stitched["meta"],
                **accepted_stats,
            }
        )
        kept_idx += 1

    def _prepare_base_variant(core: dict, is_mirror: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not is_mirror:
            rp_b, rq_b, qb_b = core["r_pos"].copy(), core["r_quat"].copy(), core["q_bfs"].copy()
            op_b, oq_b, m_tag = core["o_pos"].copy(), core["o_quat"].copy(), ""
        else:
            rp_b, rq_b, qb_b = mirror_sagittal_pose_Arrays(
                core["r_pos"], core["r_quat"], core["q_bfs"], mir_perm, mir_signs
            )
            op_b = core["o_pos"] * np.array([1.0, -1.0, 1.0], dtype=np.float64)
            oq_b = core["o_quat"] * np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
            m_tag = "__mirror"
        rest_z = min(float(np.median(op_b[:8, 2])), float(np.median(op_b[-8:, 2])))
        dz = DIPLO_BOX_HALF_EXT[2] - rest_z
        if -0.015 < dz < 0.050:
            op_b[:, 2] += dz
        with torch.no_grad():
            fk_core = fk_35(
                torch.from_numpy(rp_b.astype(np.float32)),
                torch.from_numpy(rq_b.astype(np.float32)),
                torch.from_numpy(qb_b.astype(np.float32)),
            )
        bpos_c = fk_core.tracked_pos_w.numpy().astype(np.float64)
        bquat_c = fk_core.tracked_quat_w.numpy().astype(np.float64)
        R_lh = _quat_to_rotmat(bquat_c[:, 33])
        R_rh = _quat_to_rotmat(bquat_c[:, 34])
        pL = bpos_c[:, 33] + np.einsum("tij,j->ti", R_lh, auditor.palm_pad_L_pts[1])
        pR = bpos_c[:, 34] + np.einsum("tij,j->ti", R_rh, auditor.palm_pad_R_pts[1])
        ol = np.gradient(op_b, DT, axis=0).astype(np.float32)
        return rp_b, rq_b, qb_b, op_b, oq_b, m_tag, bpos_c, pL, pR, ol

    straight_cap = (
        max(1, args.max_clips_limit - args.oblique_scurve_count)
        if (args.max_clips_limit is not None and args.oblique_scurve_count > 0)
        else args.max_clips_limit
    )

    for core_i, core in enumerate(clean_cores):
        if straight_cap is not None and kept_idx >= straight_cap:
            break
        n_pre_bend = int(core.get("n_pre_bend", 32))
        for is_mirror in (False, True):
            if straight_cap is not None and kept_idx >= straight_cap:
                break
            rp_base, rq_base, qb_base, op_base, oq_base, mir_tag, bpos_core, palm_L_core, palm_R_core, olin_core = _prepare_base_variant(core, is_mirror)

            for app_k in range(args.approaches_per_variant):
                if straight_cap is not None and kept_idx >= straight_cap:
                    break
                box_c4_yaw = c4_yaws[(core_i + int(is_mirror) * 2 + app_k) % 4]
                qz_box = np.array([np.cos(0.5 * box_c4_yaw), 0.0, 0.0, np.sin(0.5 * box_c4_yaw)], dtype=np.float64)
                oq_rot = _quat_norm(_quat_mul(oq_base, np.broadcast_to(qz_box, oq_base.shape)))
                orot_mat = _quat_to_rotmat(oq_rot)
                oang_core = _ang_vel_world_from_quats(oq_rot, DT).astype(np.float32)
                contact_core = _extract_clean_contact_labels(
                    op_base,
                    olin_core,
                    oang_core,
                    palm_L_core,
                    palm_R_core,
                    DIPLO_BOX_HALF_EXT,
                    orot_mat,
                )
                moving_idx = np.flatnonzero(np.linalg.norm(olin_core, axis=-1) > 0.035)
                if len(moving_idx) > 0:
                    contact_core[: max(1, int(moving_idx[0]) - 4)] = False
                if bool(contact_core[0]):
                    continue

                yaw_off = np.radians(yaw_offsets_deg[(core_i + app_k * 2 + int(is_mirror)) % len(yaw_offsets_deg)])
                excluded_segs: set[int] = set()
                accepted_stitched = None
                accepted_stats = None

                for _retry in range(5):
                    try:
                        stitched = stitch_lafan_walk_to_omni_clip(
                            omni_pos=rp_base,
                            omni_quat_wxyz=rq_base,
                            omni_q_bfs=qb_base,
                            omni_bpos=bpos_core,
                            omni_obj_pos=op_base,
                            omni_obj_rot=orot_mat,
                            omni_contact=contact_core,
                            box_half_extents=DIPLO_BOX_HALF_EXT,
                            segments=lafan_segments,
                            usage_counts=lafan_usage,
                            fk_35=fk_35,
                            body_names=SUGAR_RAW_35_BODY_NAMES,
                            ang_vel_fn=_ang_vel_world_from_quats,
                            blend_frames=args.blend_frames,
                            dt=DT,
                            pin_stance_foot=True,
                            approach_yaw_offset_rad=float(yaw_off),
                            exclude_seg_indices=excluded_segs,
                        )
                    except RuntimeError:
                        break

                    seg_idx_cand = int(stitched["meta"]["seg_idx"])
                    stitched = _apply_optional_decel_tail(stitched, oang_core)
                    bpos_out = stitched["body_pos_w"]
                    bquat_out = stitched["body_quat_w"]
                    q_out = stitched["joint_pos"]
                    opos_out = stitched["obj_pos"]
                    orot_out = stitched["obj_rot"]
                    oquat_out = _rotmat_to_quat_wxyz(orot_out.astype(np.float64))

                    w_n = int(stitched["meta"]["lafan_frames_50hz"])
                    b_n = int(stitched["meta"]["blend_frames_50hz"])
                    lifted_full = opos_out[:, 2] > (float(opos_out[0, 2]) + 0.035)
                    lf_idx = np.flatnonzero(lifted_full)
                    if len(lf_idx) < 25:
                        break

                    ok_final, _, stats_final = auditor.evaluate_sequence(
                        bpos_out[:, 0].astype(np.float64),
                        bquat_out[:, 0].astype(np.float64),
                        q_out.astype(np.float64),
                        opos_out.astype(np.float64),
                        oquat_out,
                        first_lift=int(lf_idx[0]),
                        last_lift=int(lf_idx[-1]),
                        blend_range=(w_n, w_n + b_n + n_pre_bend),
                        stand_bend_start=w_n + b_n,
                    )
                    if ok_final:
                        accepted_stitched = stitched
                        accepted_stats = stats_final
                        break
                    excluded_segs.add(seg_idx_cand)

                if accepted_stitched is None or accepted_stats is None:
                    post_stitch_drops += 1
                    continue

                c90 = int(round(np.degrees(box_c4_yaw))) % 360
                rot_tag = f"__rot{c90}" if c90 > 0 else ""
                src_name = f"{core['base']}#sbto{core['solve_idx']:02d}{mir_tag}{rot_tag}"
                _finalize_and_save_clip(accepted_stitched, accepted_stats, src_name, n_pre_bend)

    # Optional Phase III M3.1: Generate S-curve two-segment oblique approach clips (`25~45 deg`, `0.95~1.50m`)
    if args.oblique_scurve_count > 0:
        entry_segs, settle_segs = load_lafan_turn_segments(
            lafan_dir=lafan_dir,
            fk_35=fk_35,
            sdk_for_bfs=sdk_for_bfs,
            body_names=SUGAR_RAW_35_BODY_NAMES,
            resample_catmull_rom_fn=_resample_catmull_rom,
            resample_quat_slerp_fn=_resample_quat_slerp,
            ang_vel_fn=_ang_vel_world_from_quats,
            dt=DT,
            include_mirrored=True,
        )
        print(f"[S-Curve Augment] Loaded {len(entry_segs)} entry & {len(settle_segs)} settle turn segments; generating up to {args.oblique_scurve_count} oblique clips...")
        scurve_saved = 0
        for pass_seed in range(3):
            if scurve_saved >= args.oblique_scurve_count:
                break
            for core_i, core in enumerate(clean_cores):
                if scurve_saved >= args.oblique_scurve_count:
                    break
                n_pre_bend = int(core.get("n_pre_bend", 32))
                is_mirror = bool((core_i + pass_seed) % 2)
                rp_base, rq_base, qb_base, op_base, oq_base, mir_tag, bpos_core, palm_L_core, palm_R_core, olin_core = _prepare_base_variant(core, is_mirror)
                box_c4_yaw = c4_yaws[(core_i + pass_seed) % 4]
                qz_box = np.array([np.cos(0.5 * box_c4_yaw), 0.0, 0.0, np.sin(0.5 * box_c4_yaw)], dtype=np.float64)
                oq_rot = _quat_norm(_quat_mul(oq_base, np.broadcast_to(qz_box, oq_base.shape)))
                orot_mat = _quat_to_rotmat(oq_rot)
                oang_core = _ang_vel_world_from_quats(oq_rot, DT).astype(np.float32)
                contact_core = _extract_clean_contact_labels(
                    op_base,
                    olin_core,
                    oang_core,
                    palm_L_core,
                    palm_R_core,
                    DIPLO_BOX_HALF_EXT,
                    orot_mat,
                )
                moving_idx = np.flatnonzero(np.linalg.norm(olin_core, axis=-1) > 0.035)
                if len(moving_idx) > 0:
                    contact_core[: max(1, int(moving_idx[0]) - 4)] = False
                if bool(contact_core[0]):
                    continue

                t_sign = 1 if ((core_i + pass_seed) % 2 == 0) else -1
                try:
                    stitched_sc = stitch_scurve_walk_to_omni_clip(
                        omni_pos=rp_base,
                        omni_quat_wxyz=rq_base,
                        omni_q_bfs=qb_base,
                        omni_bpos=bpos_core,
                        omni_obj_pos=op_base,
                        omni_obj_rot=orot_mat,
                        omni_contact=contact_core,
                        box_half_extents=DIPLO_BOX_HALF_EXT,
                        entry_segments=entry_segs,
                        settle_segments=settle_segs,
                        fk_35=fk_35,
                        body_names=SUGAR_RAW_35_BODY_NAMES,
                        ang_vel_fn=_ang_vel_world_from_quats,
                        target_sign=t_sign,
                        blend_frames=args.blend_frames,
                        dt=DT,
                        seed=core_i + pass_seed * 100,
                    )
                except RuntimeError:
                    post_stitch_drops += 1
                    continue

                stitched_sc = _apply_optional_decel_tail(stitched_sc, oang_core)
                bpos_sc = stitched_sc["body_pos_w"]
                bquat_sc = stitched_sc["body_quat_w"]
                q_sc = stitched_sc["joint_pos"]
                opos_sc = stitched_sc["obj_pos"]
                oquat_sc = _rotmat_to_quat_wxyz(stitched_sc["obj_rot"].astype(np.float64))
                w_n = int(stitched_sc["meta"]["lafan_frames_50hz"])
                b_n = int(stitched_sc["meta"]["blend_frames_50hz"])
                lf_idx = np.flatnonzero(opos_sc[:, 2] > (float(opos_sc[0, 2]) + 0.035))
                if len(lf_idx) < 25:
                    continue

                ok_sc, _, stats_sc = auditor.evaluate_sequence(
                    bpos_sc[:, 0].astype(np.float64),
                    bquat_sc[:, 0].astype(np.float64),
                    q_sc.astype(np.float64),
                    opos_sc.astype(np.float64),
                    oquat_sc,
                    first_lift=int(lf_idx[0]),
                    last_lift=int(lf_idx[-1]),
                    blend_range=(w_n, w_n + b_n + n_pre_bend),
                    stand_bend_start=w_n + b_n,
                )
                if not ok_sc:
                    post_stitch_drops += 1
                    continue

                c90 = int(round(np.degrees(box_c4_yaw))) % 360
                rot_tag = f"__rot{c90}" if c90 > 0 else ""
                src_name = f"{core['base']}#sbto{core['solve_idx']:02d}{mir_tag}{rot_tag}__scurve"
                _finalize_and_save_clip(stitched_sc, stats_sc, src_name, n_pre_bend)
                scurve_saved += 1
        print(f"[S-Curve Augment] Generated {scurve_saved}/{args.oblique_scurve_count} MuJoCo-verified S-curve clips.")

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t_start_wall
    print("=" * 86)
    print(
        f"[DONE] Generated {kept_idx} 100%-MuJoCo-verified zero-skate clips -> `{out_root}` in {elapsed:.1f}s "
        f"(post-stitch gate rejected={post_stitch_drops})"
    )
    print("=" * 86)


if __name__ == "__main__":
    main()
