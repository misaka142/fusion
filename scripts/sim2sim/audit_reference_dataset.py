"""Training-Free MuJoCo Physical Feasibility Auditor for Reference Motion Datasets.

Audits every reference clip in `motion_folder` BEFORE expensive GPU RL training via two stages:
1. Kinematic & Static Support Audit (`mj_forward` across all frames):
   - Non-hand collision penetration depth between object and thighs/torso/pelvis
   - Single-support combined (Robot + Object) CoM horizontal distance to stance ankle center
   - Stance foot tilt angle (tiptoe detection) and terminal joint velocity norm (`end_qvel_norm`)
2. Free-Box Friction Pinch Trial (`free_box_trial` in 500Hz MuJoCo):
   - Robot pelvis follows reference pose while 29 joints track `q_ref` via compliant implicit PD torque
   - Object (`obj`) is a 100% unconstrained 6-DoF free rigid body supported ONLY by `rubber_hand` friction
   - Measures bilateral pinch contact ratio (`both hands >= 2.0 N`), friction-only lift success,
     mid-carry slip deviation, and post-release residual speed / placement error.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np
import torch

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
for _p in (str(_FUSION_ROOT), str(_SUGAR_RL_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.sim2sim.policy_runner import (  # noqa: E402
    MotionClipData,
    build_g1_actuator_params,
    load_single_motion_clip,
)
from scripts.sim2sim.scene_builder import (  # noqa: E402
    G1_ISAACLAB_BFS_JOINT_NAMES,
    SIM2SIM_TASK_SPECS,
    build_mujoco_scene_xml,
)
from sugar_rl.supermimic.rotations import quat_apply_inverse  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import G1_29DOF_SDK_JOINT_NAMES  # noqa: E402


class ReferenceDatasetAuditor:
    """500Hz CPU MuJoCo physical auditor for `raw_dataset` / `rl_dataset` folders."""

    def __init__(
        self,
        task_name: str = "CarryBox",
        motion_folder: str | Path = "data/CarryBox/raw_dataset",
        descriptions_dir: str | Path | None = None,
        sim_dt: float = 0.002,
        control_dt: float = 0.02,
    ) -> None:
        self.task_name = task_name
        self.motion_folder = Path(motion_folder).resolve()
        self.sim_dt = float(sim_dt)
        self.control_dt = float(control_dt)
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))
        self.joint_names = list(G1_29DOF_SDK_JOINT_NAMES)

        self.xml_path, self.spec, _ = build_mujoco_scene_xml(
            task_name=task_name,
            descriptions_dir=descriptions_dir,
            sim_dt=self.sim_dt,
            motion_folder=self.motion_folder,
        )
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.obj_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.lf_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rf_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.lh_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_rubber_hand")
        self.rh_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_rubber_hand")
        self.floor_geom_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._mj_data_ref = mujoco.MjData(self.mj_model)

        p_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")
        o_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
        self.pelvis_qpos_adr = int(self.mj_model.jnt_qposadr[p_jnt])
        self.pelvis_dof_adr = int(self.mj_model.jnt_dofadr[p_jnt])
        self.obj_qpos_adr = int(self.mj_model.jnt_qposadr[o_jnt])
        self.obj_dof_adr = int(self.mj_model.jnt_dofadr[o_jnt])

        # Classify body IDs for left hand, right hand, and object contact attribution
        self.left_hand_bodies: set[int] = set()
        self.right_hand_bodies: set[int] = set()
        for bid in range(self.mj_model.nbody):
            bname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if any(k in bname for k in ("left_rubber_hand", "left_wrist")):
                self.left_hand_bodies.add(bid)
            elif any(k in bname for k in ("right_rubber_hand", "right_wrist")):
                self.right_hand_bodies.add(bid)

        qpos_adrs, dof_adrs, ctrl_ids = [], [], []
        for n in self.joint_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            aid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            qpos_adrs.append(int(self.mj_model.jnt_qposadr[jid]))
            dof_adrs.append(int(self.mj_model.jnt_dofadr[jid]))
            ctrl_ids.append(int(aid))
        self.pol_qpos_adrs = np.asarray(qpos_adrs, dtype=np.int64)
        self.pol_dof_adrs = np.asarray(dof_adrs, dtype=np.int64)
        self.pol_ctrl_ids = np.asarray(ctrl_ids, dtype=np.int64)

        bfs_map = {n: i for i, n in enumerate(G1_ISAACLAB_BFS_JOINT_NAMES)}
        self.bfs_to_sdk = [bfs_map[n] for n in self.joint_names]

        act_params = build_g1_actuator_params(self.joint_names, device="cpu")
        kp_np = act_params.stiffness.numpy().astype(np.float64)
        kd_np = act_params.damping.numpy().astype(np.float64)
        eff_np = act_params.effort_limit.numpy().astype(np.float64)
        self.kp_sdk = kp_np.copy()
        self.max_dq_sdk = eff_np / np.maximum(1e-6, kp_np)
        for aid, kp, kd, eff in zip(self.pol_ctrl_ids, kp_np, kd_np, eff_np):
            self.mj_model.actuator_gainprm[aid, 0] = kp
            self.mj_model.actuator_biasprm[aid, 0] = 0.0
            self.mj_model.actuator_biasprm[aid, 1] = -kp
            self.mj_model.actuator_biasprm[aid, 2] = -kd
            self.mj_model.actuator_forcerange[aid, 0] = -eff
            self.mj_model.actuator_forcerange[aid, 1] = eff

        # Robot total mass vs object mass for combined CoM projection
        self.obj_mass = float(self.mj_model.body_subtreemass[self.obj_body_id])
        self.robot_mass = float(self.mj_model.body_subtreemass[self.pelvis_body_id])

    def _set_pose(
        self,
        r_pos: np.ndarray,
        r_quat: np.ndarray,
        q_sdk: np.ndarray,
        o_pos: np.ndarray | None = None,
        o_quat: np.ndarray | None = None,
    ) -> None:
        p_adr = self.pelvis_qpos_adr
        self.mj_data.qpos[p_adr : p_adr + 3] = r_pos
        self.mj_data.qpos[p_adr + 3 : p_adr + 7] = r_quat
        self.mj_data.qpos[self.pol_qpos_adrs] = q_sdk
        if o_pos is not None and o_quat is not None:
            o_adr = self.obj_qpos_adr
            self.mj_data.qpos[o_adr : o_adr + 3] = o_pos
            self.mj_data.qpos[o_adr + 3 : o_adr + 7] = o_quat

    def _measure_hand_forces_and_penetration(self) -> tuple[float, float, float, float]:
        """Return `(left_hand_obj_force_N, right_hand_obj_force_N, max_non_hand_pen_mm, max_hand_pen_mm)`."""
        f_left = 0.0
        f_right = 0.0
        max_non_hand_pen_mm = 0.0
        max_hand_pen_mm = 0.0
        c_force = np.zeros(6, dtype=np.float64)

        for ci in range(self.mj_data.ncon):
            con = self.mj_data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self.floor_geom_id or g2 == self.floor_geom_id:
                continue
            b1 = int(self.mj_model.geom_bodyid[g1])
            b2 = int(self.mj_model.geom_bodyid[g2])
            if b1 != self.obj_body_id and b2 != self.obj_body_id:
                continue
            other_b = b2 if b1 == self.obj_body_id else b1
            mujoco.mj_contactForce(self.mj_model, self.mj_data, ci, c_force)
            f_mag = float(np.linalg.norm(c_force[:3]))
            pen_mm = max(0.0, -float(con.dist) * 1000.0)
            if other_b in self.left_hand_bodies:
                f_left += f_mag
                max_hand_pen_mm = max(max_hand_pen_mm, pen_mm)
            elif other_b in self.right_hand_bodies:
                f_right += f_mag
                max_hand_pen_mm = max(max_hand_pen_mm, pen_mm)
            else:
                max_non_hand_pen_mm = max(max_non_hand_pen_mm, pen_mm)
        return f_left, f_right, max_non_hand_pen_mm, max_hand_pen_mm

    def _compute_compliant_pd_target(
        self,
        r_pos: np.ndarray,
        r_quat: np.ndarray,
        q_sdk: np.ndarray,
        in_contact: bool,
        pinch_force_n: float = 11.0,
    ) -> np.ndarray:
        """Compute quasi-static gravity-compensated PD setpoint `q_ctrl` for robot joints ONLY.

        The object remains a 100% unconstrained 6-DoF free rigid body in `mj_data`. Without robot
        arm gravity compensation (`3.52 kg` arm on `kp = 14.25 Nm/rad` actuator), a non-penetrating
        kinematic reference sags ~35 cm under its own arm weight unless the reference itself deeply
        penetrates the box. Evaluating exact `qfrc_bias + J^T F` static balance at `q_sdk` tests
        true physical grasp feasibility under motor torque limits.
        """
        d_ref = self._mj_data_ref
        mujoco.mj_resetData(self.mj_model, d_ref)
        p_adr, o_adr = self.pelvis_qpos_adr, self.obj_qpos_adr
        d_ref.qpos[p_adr : p_adr + 3] = r_pos
        d_ref.qpos[p_adr + 3 : p_adr + 7] = r_quat
        d_ref.qpos[self.pol_qpos_adrs] = q_sdk
        d_ref.qpos[o_adr : o_adr + 3] = np.array([10.0, 10.0, 0.14], dtype=np.float64)
        d_ref.qpos[o_adr + 3 : o_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        d_ref.qvel[:] = 0.0
        d_ref.qacc[:] = 0.0
        mujoco.mj_forward(self.mj_model, d_ref)
        # Pure gravity bias ONLY (`qfrc_bias` excludes ground/self-contact `qfrc_constraint` impulses!)
        tau_ff = d_ref.qfrc_bias[self.pol_dof_adrs].copy()

        if in_contact and self.lh_body_id >= 0 and self.rh_body_id >= 0:
            pt_l = d_ref.xpos[self.lh_body_id] + d_ref.xmat[self.lh_body_id].reshape(3, 3) @ np.array([0.075, -0.025, 0.0])
            pt_r = d_ref.xpos[self.rh_body_id] + d_ref.xmat[self.rh_body_id].reshape(3, 3) @ np.array([0.075, +0.025, 0.0])
            diff = pt_r - pt_l
            dir_lr = diff / max(1e-6, float(np.linalg.norm(diff)))
            up_w = np.array([0.0, 0.0, 0.50 * self.obj_mass * 9.81], dtype=np.float64)
            jl = np.zeros((3, self.mj_model.nv), dtype=np.float64)
            jr = np.zeros((3, self.mj_model.nv), dtype=np.float64)
            mujoco.mj_jac(self.mj_model, d_ref, jl, None, pt_l, self.lh_body_id)
            mujoco.mj_jac(self.mj_model, d_ref, jr, None, pt_r, self.rh_body_id)
            arm_dofs = self.pol_dof_adrs[15:29]
            tau_ff[15:29] += jl[:, arm_dofs].T @ (pinch_force_n * dir_lr + up_w)
            tau_ff[15:29] += jr[:, arm_dofs].T @ (-pinch_force_n * dir_lr + up_w)

        dq_ff = np.clip(tau_ff / np.maximum(1e-6, self.kp_sdk), -self.max_dq_sdk, self.max_dq_sdk)
        dq_ff[:15] = 0.0
        return q_sdk + dq_ff

    def audit_single_clip(self, clip: MotionClipData, run_free_box: bool = True) -> dict[str, Any]:
        T = clip.length
        r_pos_all = clip.root_pos_w.cpu().numpy().astype(np.float64)
        r_quat_all = clip.root_quat_w.cpu().numpy().astype(np.float64)
        r_lin_all = clip.root_lin_vel_w.cpu().numpy().astype(np.float64)
        r_ang_b_all = quat_apply_inverse(clip.root_quat_w, clip.root_ang_vel_w).cpu().numpy().astype(np.float64)
        q_sdk_all = clip.joint_pos_bfs[:, self.bfs_to_sdk].cpu().numpy().astype(np.float64)
        qd_sdk_all = clip.joint_vel_bfs[:, self.bfs_to_sdk].cpu().numpy().astype(np.float64)
        o_pos_all = clip.obj_pos_w.cpu().numpy().astype(np.float64)
        o_quat_all = clip.obj_quat_w.cpu().numpy().astype(np.float64)
        c_lbl_all = clip.contact_label.cpu().numpy().astype(np.float64)

        # ---- Stage A: Kinematic & Combined-CoM Static Support Audit ----
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        lf_z = np.zeros(T, dtype=np.float64)
        rf_z = np.zeros(T, dtype=np.float64)
        lf_xy = np.zeros((T, 2), dtype=np.float64)
        rf_xy = np.zeros((T, 2), dtype=np.float64)
        lf_tilt = np.zeros(T, dtype=np.float64)
        rf_tilt = np.zeros(T, dtype=np.float64)
        comb_com_xy = np.zeros((T, 2), dtype=np.float64)
        max_kin_pen_mm = 0.0
        max_hand_pen_mm = 0.0

        for t in range(T):
            self._set_pose(r_pos_all[t], r_quat_all[t], q_sdk_all[t], o_pos_all[t], o_quat_all[t])
            mujoco.mj_forward(self.mj_model, self.mj_data)
            _, _, pen_mm, h_pen_mm = self._measure_hand_forces_and_penetration()
            max_kin_pen_mm = max(max_kin_pen_mm, pen_mm)
            max_hand_pen_mm = max(max_hand_pen_mm, h_pen_mm)

            lf_p = self.mj_data.xpos[self.lf_body_id]
            rf_p = self.mj_data.xpos[self.rf_body_id]
            lf_z[t], rf_z[t] = float(lf_p[2]), float(rf_p[2])
            lf_xy[t], rf_xy[t] = lf_p[:2], rf_p[:2]
            lf_tilt[t] = math.degrees(math.acos(max(-1.0, min(1.0, float(self.mj_data.xmat[self.lf_body_id, 8])))))
            rf_tilt[t] = math.degrees(math.acos(max(-1.0, min(1.0, float(self.mj_data.xmat[self.rf_body_id, 8])))))

            rob_com = self.mj_data.subtree_com[self.pelvis_body_id, :2]
            obj_com = self.mj_data.xpos[self.obj_body_id, :2]
            comb_com_xy[t] = (self.robot_mass * rob_com + self.obj_mass * obj_com) / max(
                1e-6, self.robot_mass + self.obj_mass
            )

        ground_ank_z = float(min(np.percentile(lf_z, 5), np.percentile(rf_z, 5)))
        l_stance = lf_z <= (ground_ank_z + 0.025)
        r_stance = rf_z <= (ground_ank_z + 0.025)
        single_l = l_stance & (~r_stance)
        single_r = r_stance & (~l_stance)

        ss_dists: list[float] = []
        if np.any(single_l):
            ss_dists.extend(np.linalg.norm(comb_com_xy[single_l] - lf_xy[single_l], axis=-1).tolist())
        if np.any(single_r):
            ss_dists.extend(np.linalg.norm(comb_com_xy[single_r] - rf_xy[single_r], axis=-1).tolist())
        max_ss_com_dist = float(max(ss_dists)) if ss_dists else 0.0

        stance_tilts = np.concatenate([lf_tilt[l_stance], rf_tilt[r_stance]])
        p95_stance_tilt = float(np.percentile(stance_tilts, 95)) if stance_tilts.size > 0 else 0.0
        end_qvel_norm = float(np.linalg.norm(qd_sdk_all[-1]))

        # ---- Stage B: Free-Box Friction Pinch Trial (`free_box_trial`) ----
        rest_oz = float(o_pos_all[0, 2])
        ref_max_lift = float(np.max(o_pos_all[:, 2]) - rest_oz)
        pinch_frames = 0
        lift_win_pinch_frames = 0
        lift_win_total_frames = 0
        contact_ref_frames = 0
        max_free_oz = rest_oz
        max_carry_slip = 0.0
        free_place_err_xy = float("nan")
        release_speed = float("nan")

        if run_free_box:
            mujoco.mj_resetData(self.mj_model, self.mj_data)
            self._set_pose(r_pos_all[0], r_quat_all[0], q_sdk_all[0], o_pos_all[0], o_quat_all[0])
            self.mj_data.qvel[self.pelvis_dof_adr : self.pelvis_dof_adr + 3] = r_lin_all[0]
            self.mj_data.qvel[self.pelvis_dof_adr + 3 : self.pelvis_dof_adr + 6] = r_ang_b_all[0]
            self.mj_data.qvel[self.pol_dof_adrs] = qd_sdk_all[0]
            mujoco.mj_forward(self.mj_model, self.mj_data)

            p_adr, pv_adr = self.pelvis_qpos_adr, self.pelvis_dof_adr
            o_adr, ov_adr = self.obj_qpos_adr, self.obj_dof_adr

            for t in range(T):
                t_next = min(t + 1, T - 1)
                self.mj_data.ctrl[self.pol_ctrl_ids] = self._compute_compliant_pd_target(
                    r_pos_all[t_next],
                    r_quat_all[t_next],
                    q_sdk_all[t_next],
                    in_contact=bool(c_lbl_all[t] > 0.5 or c_lbl_all[t_next] > 0.5),
                )
                for sub in range(self.decimation):
                    alpha = float(sub + 1) / float(self.decimation)
                    # Anchor floating pelvis smoothly to reference trajectory while arms squeeze via compliant PD
                    self.mj_data.qpos[p_adr : p_adr + 3] = (1.0 - alpha) * r_pos_all[t] + alpha * r_pos_all[t_next]
                    q_interp = (1.0 - alpha) * r_quat_all[t] + alpha * r_quat_all[t_next]
                    self.mj_data.qpos[p_adr + 3 : p_adr + 7] = q_interp / max(1e-12, float(np.linalg.norm(q_interp)))
                    self.mj_data.qvel[pv_adr : pv_adr + 3] = r_lin_all[t_next]
                    self.mj_data.qvel[pv_adr + 3 : pv_adr + 6] = r_ang_b_all[t_next]
                    mujoco.mj_step(self.mj_model, self.mj_data)

                free_opos = self.mj_data.qpos[o_adr : o_adr + 3].copy()
                max_free_oz = max(max_free_oz, float(free_opos[2]))
                fl, fr, _, _ = self._measure_hand_forces_and_penetration()
                if c_lbl_all[t] > 0.5:
                    contact_ref_frames += 1
                    is_pinched = fl >= 2.0 and fr >= 2.0
                    if is_pinched:
                        pinch_frames += 1
                    if contact_ref_frames <= 100:
                        lift_win_total_frames += 1
                        if is_pinched:
                            lift_win_pinch_frames += 1
                    slip = float(np.linalg.norm(free_opos - o_pos_all[t_next]))
                    max_carry_slip = max(max_carry_slip, slip)

            end_free_pos = self.mj_data.qpos[o_adr : o_adr + 3]
            free_place_err_xy = float(np.linalg.norm(end_free_pos[:2] - o_pos_all[-1, :2]))
            release_speed = float(np.linalg.norm(self.mj_data.qvel[ov_adr : ov_adr + 3]))

        pinch_ratio = float(pinch_frames) / float(max(1, contact_ref_frames)) if contact_ref_frames > 0 else 1.0
        lift_win_pinch_ratio = (
            float(lift_win_pinch_frames) / float(max(1, lift_win_total_frames)) if lift_win_total_frames > 0 else 1.0
        )
        needs_lift = ref_max_lift >= 0.10
        free_lifted = (max_free_oz - rest_oz) >= 0.15 if needs_lift else True

        reasons: list[str] = []
        if max_kin_pen_mm > 35.0:
            reasons.append(f"non_hand_penetration={max_kin_pen_mm:.1f}mm>35mm")
        if max_hand_pen_mm > 15.0:
            reasons.append(f"deep_hand_penetration={max_hand_pen_mm:.1f}mm>15mm")
        if max_ss_com_dist > 0.34:
            reasons.append(f"single_support_com_dist={max_ss_com_dist:.3f}m>0.34m")
        if p95_stance_foot_tilt_deg > 18.0 if False else p95_stance_tilt > 18.0:
            reasons.append(f"stance_foot_tiptoe_p95={p95_stance_tilt:.1f}deg>18deg")
        if run_free_box and needs_lift and not free_lifted:
            reasons.append("free_box_not_lifted_by_friction")
        if run_free_box and lift_win_total_frames >= 10 and lift_win_pinch_ratio < 0.55:
            reasons.append(f"weak_lift_window_pinch={lift_win_pinch_ratio:.2f}<0.55")

        return {
            "clip": clip.clip_name,
            "length": T,
            "audit_pass": len(reasons) == 0,
            "reject_reasons": reasons,
            "max_non_hand_penetration_mm": round(max_kin_pen_mm, 2),
            "max_hand_penetration_mm": round(max_hand_pen_mm, 2),
            "max_single_support_com_dist_m": round(max_ss_com_dist, 4),
            "p95_stance_foot_tilt_deg": round(p95_stance_tilt, 2),
            "end_ref_qvel_norm_rads": round(end_qvel_norm, 4),
            "bilateral_pinch_ratio": round(pinch_ratio, 4),
            "lift_window_pinch_ratio": round(lift_win_pinch_ratio, 4),
            "free_box_lifted": bool(free_lifted),
            "free_box_max_lift_m": round(max(0.0, max_free_oz - rest_oz), 4),
            "max_carry_slip_m": round(max_carry_slip, 4),
            "free_box_place_err_xy_m": round(free_place_err_xy, 4) if np.isfinite(free_place_err_xy) else None,
            "release_box_speed_mps": round(release_speed, 4) if np.isfinite(release_speed) else None,
        }

    def audit_dataset(self, max_clips: int | None = None, run_free_box: bool = True) -> dict[str, Any]:
        sub_dirs = sorted([d for d in self.motion_folder.glob("data_*") if d.is_dir()])
        if not sub_dirs:
            raise FileNotFoundError(f"No `data_*` directories found in {self.motion_folder}")
        n_total = len(sub_dirs) if max_clips is None else min(len(sub_dirs), int(max_clips))

        rows: list[dict[str, Any]] = []
        for idx in range(n_total):
            clip = load_single_motion_clip(self.motion_folder, motion_index=idx, device="cpu")
            rows.append(self.audit_single_clip(clip, run_free_box=run_free_box))

        passed = [r for r in rows if r["audit_pass"]]
        blacklist = [r["clip"] for r in rows if not r["audit_pass"]]
        summary = {
            "task": self.task_name,
            "motion_folder": str(self.motion_folder),
            "n_clips": n_total,
            "audit_pass_count": len(passed),
            "audit_pass_rate": len(passed) / float(max(1, n_total)),
            "free_box_lift_rate": sum(int(r["free_box_lifted"]) for r in rows) / float(max(1, n_total)),
            "median_lift_window_pinch_ratio": float(np.median([r["lift_window_pinch_ratio"] for r in rows])),
            "median_bilateral_pinch_ratio": float(np.median([r["bilateral_pinch_ratio"] for r in rows])),
            "median_hand_penetration_mm": float(np.median([r["max_hand_penetration_mm"] for r in rows])),
            "max_hand_penetration_mm": float(np.max([r["max_hand_penetration_mm"] for r in rows])),
            "median_single_support_com_dist_m": float(np.median([r["max_single_support_com_dist_m"] for r in rows])),
            "median_p95_stance_foot_tilt_deg": float(np.median([r["p95_stance_foot_tilt_deg"] for r in rows])),
            "median_end_ref_qvel_norm_rads": float(np.median([r["end_ref_qvel_norm_rads"] for r in rows])),
            "recommended_blacklist_count": len(blacklist),
            "recommended_blacklist": blacklist,
        }
        return {"summary": summary, "per_clip": rows}


def main() -> None:
    p = argparse.ArgumentParser(description="Training-free 500Hz MuJoCo physical auditor for reference datasets.")
    p.add_argument("--task", type=str, default="CarryBox", choices=list(SIM2SIM_TASK_SPECS.keys()))
    p.add_argument("--motion_folder", type=str, required=True, help="Path to `raw_dataset` or `rl_dataset`.")
    p.add_argument("--max_clips", type=int, default=None, help="Optional cap on number of clips to audit.")
    p.add_argument("--kinematic_only", action="store_true", help="Skip 500Hz free-box friction trial.")
    p.add_argument("--out_json", type=str, default=None, help="Optional output path for JSON report.")
    args = p.parse_args()

    t0 = time.perf_counter()
    auditor = ReferenceDatasetAuditor(task_name=args.task, motion_folder=args.motion_folder)
    report = auditor.audit_dataset(max_clips=args.max_clips, run_free_box=not args.kinematic_only)

    print("\n=== Reference Dataset Physical Feasibility Audit ===")
    for k, v in report["summary"].items():
        if k == "recommended_blacklist":
            continue
        print(f"  {k:36s}: {v:.4f}" if isinstance(v, float) else f"  {k:36s}: {v}")
    print(f"  elapsed_s                           : {time.perf_counter() - t0:.1f}")

    if args.out_json:
        out_p = Path(args.out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Saved Audit JSON] -> {out_p}")


if __name__ == "__main__":
    main()
