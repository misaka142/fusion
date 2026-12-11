"""Local 500Hz MuJoCo Viewer & Benchmark for Stage 1 890-D SuperMimic `refiner.pt`.

Runs the 890-D Privileged Refiner Policy directly inside MuJoCo (zero Isaac Sim dependency)
by feeding exact 8-frame future reference windows from `data/<TASK>/data_xxx` through
`SugarHOITask.build_privileged_obs`.

Interactive `mujoco.viewer` shortcuts:
  - `Space` : Pause / Resume
  - `R`     : Restart current clip from frame 0
  - `N` / `P`: Next / Previous clip (`data_xxx`)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
for _p in (_FUSION_ROOT, _SUGAR_RL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco
import numpy as np
import torch
from torch import Tensor

from scripts.sim2sim.carry_stage_metrics import CarryStageTracker, summarize_stage_failures
from scripts.sim2sim.policy_runner import (
    MotionClipData,
    _infer_joint_order_from_default_pos,
    load_single_motion_clip,
)
from scripts.sim2sim.scene_builder import (
    G1_ISAACLAB_BFS_JOINT_NAMES,
    SIM2SIM_TASK_SPECS,
    build_mujoco_scene_xml,
)
from sugar_rl.supermimic.hoi_task import (
    FUTURE_FRAMES,
    PRIVILEGED_OBS_DIM,
    RefFutureWindow,
    SugarHOITask,
)
from sugar_rl.supermimic.rotations import quat_apply, quat_apply_inverse, quat_normalize
from sugar_rl.supermimic.trainer import load_supermimic_policy
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics, build_g1_actuator_params


class MuJoCoRefinerRunner:
    """50Hz 890-D Stage 1 Refiner + 500Hz MuJoCo physics runner."""

    def __init__(
        self,
        task_name: str,
        refiner_ckpt: str | Path,
        motion_folder: str | Path,
        descriptions_dir: str | Path | None = None,
        sim_dt: float = 0.002,
        control_dt: float = 0.02,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.sim_dt = float(sim_dt)
        self.control_dt = float(control_dt)
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))
        self.motion_folder = Path(motion_folder).resolve()

        self.policy = load_supermimic_policy(refiner_ckpt, device=self.device)
        if int(self.policy.obs_dim) != PRIVILEGED_OBS_DIM:
            raise ValueError(
                f"Expected an 890-D Stage 1 Refiner checkpoint, got obs_dim={self.policy.obs_dim}."
            )
        j_names = getattr(self.policy, "joint_names", None)
        if not j_names or len(j_names) != 29:
            j_names = _infer_joint_order_from_default_pos(self.policy.default_joint_pos)
        self.joint_names: list[str] = list(j_names)
        act_params = build_g1_actuator_params(self.joint_names, device=self.device)

        self.xml_path, self.spec, self.asset_report = build_mujoco_scene_xml(
            task_name=task_name,
            descriptions_dir=descriptions_dir,
            sim_dt=self.sim_dt,
            motion_folder=self.motion_folder,
        )
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        urdf_path = _FUSION_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
        self.fk = FastTreeKinematics(
            urdf_or_xml_path=str(urdf_path),
            env_joint_names=self.joint_names,
            device=self.device,
        )
        self.task = SugarHOITask(self.fk, task_name_or_id=task_name, step_dt=self.control_dt, stage="refiner")

        # MuJoCo indices & implicit PD alignment (identical to MuJoCoSim2SimRunner)
        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.obj_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.target_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_vis")
        self.left_ankle_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_ankle_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.target_mocap_id = int(self.mj_model.body_mocapid[self.target_body_id]) if self.target_body_id >= 0 else -1

        p_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")
        o_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
        self.pelvis_qpos_adr = int(self.mj_model.jnt_qposadr[p_jnt])
        self.pelvis_dof_adr = int(self.mj_model.jnt_dofadr[p_jnt])
        self.obj_qpos_adr = int(self.mj_model.jnt_qposadr[o_jnt])
        self.obj_dof_adr = int(self.mj_model.jnt_dofadr[o_jnt])

        qpos_adrs, dof_adrs, ctrl_ids = [], [], []
        for n in self.joint_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            aid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            if jid < 0 or aid < 0:
                raise RuntimeError(f"Joint or actuator '{n}' not found in MuJoCo model.")
            qpos_adrs.append(int(self.mj_model.jnt_qposadr[jid]))
            dof_adrs.append(int(self.mj_model.jnt_dofadr[jid]))
            ctrl_ids.append(int(aid))
        self.pol_qpos_adrs = np.asarray(qpos_adrs, dtype=np.int64)
        self.pol_dof_adrs = np.asarray(dof_adrs, dtype=np.int64)
        self.pol_ctrl_ids = np.asarray(ctrl_ids, dtype=np.int64)
        bfs_idx_map = {n: i for i, n in enumerate(G1_ISAACLAB_BFS_JOINT_NAMES)}
        self.bfs_to_pol_idx = torch.tensor([bfs_idx_map[n] for n in self.joint_names], dtype=torch.long, device=self.device)

        self.q_def_np = self.policy.default_joint_pos.detach().cpu().numpy().astype(np.float64)
        self.scale_np = self.policy.action_scale.detach().cpu().numpy().astype(np.float64)
        kp_np = act_params.stiffness.detach().cpu().numpy().astype(np.float64)
        kd_np = act_params.damping.detach().cpu().numpy().astype(np.float64)
        eff_np = act_params.effort_limit.detach().cpu().numpy().astype(np.float64)
        for aid, kp, kd, eff in zip(self.pol_ctrl_ids, kp_np, kd_np, eff_np):
            self.mj_model.actuator_gainprm[aid, 0] = kp
            self.mj_model.actuator_biasprm[aid, 0] = 0.0
            self.mj_model.actuator_biasprm[aid, 1] = -kp
            self.mj_model.actuator_biasprm[aid, 2] = -kd
            self.mj_model.actuator_forcerange[aid, 0] = -eff
            self.mj_model.actuator_forcerange[aid, 1] = eff

        iq = np.asarray(self.mj_model.body_iquat[self.obj_body_id], dtype=np.float64)
        iw, ix, iy, iz = iq[0], iq[1], iq[2], iq[3]
        R_iq = np.array(
            [
                [1.0 - 2.0 * (iy * iy + iz * iz), 2.0 * (ix * iy - iz * iw), 2.0 * (ix * iz + iy * iw)],
                [2.0 * (ix * iy + iz * iw), 1.0 - 2.0 * (ix * ix + iz * iz), 2.0 * (iy * iz - ix * iw)],
                [2.0 * (ix * iz - iy * iw), 2.0 * (iy * iz + ix * iw), 1.0 - 2.0 * (ix * ix + iy * iy)],
            ],
            dtype=np.float64,
        )
        I_diag = np.asarray(self.mj_model.body_inertia[self.obj_body_id], dtype=np.float64)
        self.obj_inertia_body_np = (R_iq * I_diag[None, :]) @ R_iq.T

        self.clip: MotionClipData | None = None
        self.clip_q_pol: Tensor | None = None
        self.clip_qd_pol: Tensor | None = None
        self.clip_anc_pos_w: Tensor | None = None
        self.clip_anc_quat_w: Tensor | None = None
        self.last_action = torch.zeros(1, 29, device=self.device)
        self.prev_action = torch.zeros(1, 29, device=self.device)
        self.step_count = 0

    def load_and_reset(self, motion_index: int) -> MotionClipData:
        clip = load_single_motion_clip(self.motion_folder, motion_index=motion_index, device=self.device)
        self.clip = clip
        self.clip_q_pol = clip.joint_pos_bfs[:, self.bfs_to_pol_idx]
        self.clip_qd_pol = clip.joint_vel_bfs[:, self.bfs_to_pol_idx]
        z3 = torch.zeros_like(clip.root_pos_w)
        z29 = torch.zeros_like(self.clip_q_pol)
        fk_clip = self.fk(clip.root_pos_w, clip.root_quat_w, self.clip_q_pol, z3, z3, z29, with_quat=True)
        self.clip_anc_pos_w = fk_clip.anchor_pos_w
        self.clip_anc_quat_w = fk_clip.anchor_quat_w

        mujoco.mj_resetData(self.mj_model, self.mj_data)
        p_adr, pv_adr = self.pelvis_qpos_adr, self.pelvis_dof_adr
        o_adr, ov_adr = self.obj_qpos_adr, self.obj_dof_adr

        self.mj_data.qpos[p_adr : p_adr + 3] = clip.root_pos_w[0].cpu().numpy()
        self.mj_data.qpos[p_adr + 3 : p_adr + 7] = clip.root_quat_w[0].cpu().numpy()
        self.mj_data.qvel[pv_adr : pv_adr + 3] = clip.root_lin_vel_w[0].cpu().numpy()
        w_pel_b = quat_apply_inverse(clip.root_quat_w[0:1], clip.root_ang_vel_w[0:1])[0].cpu().numpy()
        self.mj_data.qvel[pv_adr + 3 : pv_adr + 6] = w_pel_b

        self.mj_data.qpos[self.pol_qpos_adrs] = self.clip_q_pol[0].cpu().numpy()
        self.mj_data.qvel[self.pol_dof_adrs] = self.clip_qd_pol[0].cpu().numpy()

        self.mj_data.qpos[o_adr : o_adr + 3] = clip.obj_pos_w[0].cpu().numpy()
        self.mj_data.qpos[o_adr + 3 : o_adr + 7] = clip.obj_quat_w[0].cpu().numpy()
        self.mj_data.qvel[ov_adr : ov_adr + 3] = clip.obj_lin_vel_w[0].cpu().numpy()
        w_obj_b = quat_apply_inverse(clip.obj_quat_w[0:1], clip.obj_ang_vel_w[0:1])[0].cpu().numpy()
        self.mj_data.qvel[ov_adr + 3 : ov_adr + 6] = w_obj_b

        if self.target_mocap_id >= 0:
            self.mj_data.mocap_pos[self.target_mocap_id] = clip.obj_pos_w[-1].cpu().numpy()
            self.mj_data.mocap_quat[self.target_mocap_id] = clip.obj_quat_w[-1].cpu().numpy()

        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.last_action.zero_()
        self.prev_action.zero_()
        self.step_count = 0
        return clip

    def _read_state_flat(self) -> tuple[Tensor, float, float, float, float]:
        p_adr, pv_adr = self.pelvis_qpos_adr, self.pelvis_dof_adr
        o_adr, ov_adr = self.obj_qpos_adr, self.obj_dof_adr

        r_pos = torch.as_tensor(self.mj_data.qpos[p_adr : p_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        r_quat = quat_normalize(
            torch.as_tensor(self.mj_data.qpos[p_adr + 3 : p_adr + 7], dtype=torch.float32, device=self.device).view(1, 4)
        )
        r_lin = torch.as_tensor(self.mj_data.qvel[pv_adr : pv_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        r_ang_b = torch.as_tensor(self.mj_data.qvel[pv_adr + 3 : pv_adr + 6], dtype=torch.float32, device=self.device).view(1, 3)
        r_ang_w = quat_apply(r_quat, r_ang_b)

        q_pol = torch.as_tensor(self.mj_data.qpos[self.pol_qpos_adrs], dtype=torch.float32, device=self.device).view(1, 29)
        qd_pol = torch.as_tensor(self.mj_data.qvel[self.pol_dof_adrs], dtype=torch.float32, device=self.device).view(1, 29)

        o_pos = torch.as_tensor(self.mj_data.qpos[o_adr : o_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        o_quat = quat_normalize(
            torch.as_tensor(self.mj_data.qpos[o_adr + 3 : o_adr + 7], dtype=torch.float32, device=self.device).view(1, 4)
        )
        o_lin = torch.as_tensor(self.mj_data.qvel[ov_adr : ov_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        o_ang_b = torch.as_tensor(self.mj_data.qvel[ov_adr + 3 : ov_adr + 6], dtype=torch.float32, device=self.device).view(1, 3)
        o_ang_w = quat_apply(o_quat, o_ang_b)

        s_flat = self.task.pack_state(r_pos, r_quat, q_pol, r_lin, r_ang_w, qd_pol, o_pos, o_quat, o_lin, o_ang_w)
        pz = float(r_pos[0, 2].item())
        grav_b = quat_apply_inverse(r_quat, torch.tensor([[0.0, 0.0, -1.0]], device=self.device))
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-grav_b[0, 2].item())))))
        assert self.clip is not None and self.clip_q_pol is not None
        t_ref = min(self.step_count, self.clip.length - 1)
        ref_grav_b = quat_apply_inverse(self.clip.root_quat_w[t_ref : t_ref + 1], torch.tensor([[0.0, 0.0, -1.0]], device=self.device))
        ref_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-ref_grav_b[0, 2].item())))))
        j_rms = float(torch.sqrt(torch.mean((q_pol[0] - self.clip_q_pol[t_ref]) ** 2)).item())
        obj_xy_err = float(torch.norm(o_pos[0, :2] - self.clip.obj_pos_w[t_ref, :2]).item())
        return s_flat, pz, tilt_deg, ref_tilt_deg, j_rms, obj_xy_err

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        assert self.clip is not None and self.clip_q_pol is not None and self.clip_qd_pol is not None
        assert self.clip_anc_pos_w is not None and self.clip_anc_quat_w is not None

        s_flat, _, _, _, _, _ = self._read_state_flat()
        T = self.clip.length
        idx = torch.tensor(
            [min(self.step_count + k, T - 1) for k in range(FUTURE_FRAMES)],
            dtype=torch.long,
            device=self.device,
        )
        ref_fut = RefFutureWindow(
            joint_pos=self.clip_q_pol[idx].unsqueeze(0),
            joint_vel=self.clip_qd_pol[idx].unsqueeze(0),
            anchor_pos_w=self.clip_anc_pos_w[idx].unsqueeze(0),
            anchor_quat_w=self.clip_anc_quat_w[idx].unsqueeze(0),
            obj_pos_w=self.clip.obj_pos_w[idx].unsqueeze(0),
            obj_quat_w=self.clip.obj_quat_w[idx].unsqueeze(0),
            obj_lin_vel_w=self.clip.obj_lin_vel_w[idx].unsqueeze(0),
            obj_ang_vel_w=self.clip.obj_ang_vel_w[idx].unsqueeze(0),
        )
        obs_890 = self.task.build_privileged_obs(s_flat, self.last_action, ref_fut)
        raw_action = self.policy.act_inference(obs_890)
        q_target_np = self.q_def_np + self.scale_np * raw_action[0].detach().cpu().numpy().astype(np.float64)

        self.mj_data.ctrl[self.pol_ctrl_ids] = q_target_np
        ov_adr = self.obj_dof_adr
        ang_damp = float(self.spec.angular_damping)
        lin_damp = float(getattr(self.spec, "linear_damping", 0.0))
        obj_mass_val = float(self.mj_model.body_mass[self.obj_body_id]) if self.obj_body_id >= 0 else 0.0
        for _ in range(self.decimation):
            if lin_damp > 0.0 and obj_mass_val > 0.0:
                v_obj_w = self.mj_data.qvel[ov_adr : ov_adr + 3]
                self.mj_data.qfrc_applied[ov_adr : ov_adr + 3] = -lin_damp * obj_mass_val * v_obj_w
            if ang_damp > 0.0:
                w_obj_b = self.mj_data.qvel[ov_adr + 3 : ov_adr + 6]
                self.mj_data.qfrc_applied[ov_adr + 3 : ov_adr + 6] = -ang_damp * (self.obj_inertia_body_np @ w_obj_b)
            mujoco.mj_step(self.mj_model, self.mj_data)

        d2_rms = float(torch.sqrt(torch.mean((raw_action - 2.0 * self.last_action + self.prev_action) ** 2)).item()) if self.step_count >= 2 else float("nan")
        self.prev_action = self.last_action.clone()
        self.last_action = raw_action.clone()
        self.step_count += 1
        _, pz, tilt_deg, ref_tilt_deg, j_rms, obj_xy_err = self._read_state_flat()
        o_pos = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3]
        final_xy_err = float(np.linalg.norm(o_pos[:2] - self.clip.obj_pos_w[-1, :2].cpu().numpy()))
        qvel_norm = float(np.linalg.norm(self.mj_data.qvel[self.pol_dof_adrs]))
        l_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(self.mj_data.xmat[self.left_ankle_body_id, 8]))))) if self.left_ankle_body_id >= 0 else float("nan")
        r_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(self.mj_data.xmat[self.right_ankle_body_id, 8]))))) if self.right_ankle_body_id >= 0 else float("nan")
        return {
            "pelvis_z": pz,
            "pelvis_tilt_deg": tilt_deg,
            "tilt_excess_deg": abs(tilt_deg - ref_tilt_deg),
            "joint_err_rms_rad": j_rms,
            "obj_z": float(o_pos[2]),
            "obj_xy_err_m": obj_xy_err,
            "final_obj_err_xy_m": final_xy_err,
            "qvel_norm": qvel_norm,
            "action_d2_rms": d2_rms,
            "foot_tilt_deg": 0.5 * (l_tilt + r_tilt),
        }


def run_benchmark(
    runner: MuJoCoRefinerRunner,
    max_clips: int | None = None,
    post_stand_steps: int = 25,
) -> dict[str, Any]:
    sub_dirs = sorted([d for d in runner.motion_folder.glob("data_*") if d.is_dir()])
    n_total = len(sub_dirs) if max_clips is None else min(len(sub_dirs), int(max_clips))
    extra_stand = max(0, int(post_stand_steps))
    rows: list[dict[str, Any]] = []
    for idx in range(n_total):
        clip = runner.load_and_reset(idx)
        min_pz, max_tilt, max_tilt_exc, max_oz = 999.0, 0.0, 0.0, 0.0
        rest_oz = float(clip.obj_pos_w[0, 2].item())
        goal_pos_np = clip.obj_pos_w[-1].cpu().numpy()
        ref_end_upright = float(clip.root_pos_w[-1, 2].item()) >= 0.62
        total_eval_steps = clip.length + (extra_stand if ref_end_upright else 0)
        stage_trk = CarryStageTracker(
            rest_obj_z=rest_oz,
            goal_xy=goal_pos_np[:2],
            goal_z=float(goal_pos_np[2]),
            fall_pelvis_z=0.38,
            max_tilt_excess_deg=35.0,
        )
        ref_end_qv = float(torch.norm(clip.joint_vel_bfs[-1]).item())
        j_errs: list[float] = []
        d2_list: list[float] = []
        info: dict[str, float] = {}
        o_adr, ov_adr = runner.obj_qpos_adr, runner.obj_dof_adr
        for _ in range(total_eval_steps):
            info = runner.step()
            min_pz = min(min_pz, info["pelvis_z"])
            max_tilt = max(max_tilt, info["pelvis_tilt_deg"])
            max_tilt_exc = max(max_tilt_exc, info["tilt_excess_deg"])
            max_oz = max(max_oz, info["obj_z"])
            stage_trk.update(
                pelvis_z=info["pelvis_z"],
                pelvis_tilt_deg=info["pelvis_tilt_deg"],
                obj_pos=runner.mj_data.qpos[o_adr : o_adr + 3],
                obj_quat_wxyz=runner.mj_data.qpos[o_adr + 3 : o_adr + 7],
                obj_lin_vel=runner.mj_data.qvel[ov_adr : ov_adr + 3],
                tilt_excess_deg=info["tilt_excess_deg"],
            )
            j_errs.append(info["joint_err_rms_rad"])
            if not math.isnan(info["action_d2_rms"]):
                d2_list.append(info["action_d2_rms"])
            if info["pelvis_z"] < 0.35:
                break
        stage_info = stage_trk.finalize()
        end_upright_ok = bool(stage_info["end_upright_ok"]) if ref_end_upright else True
        no_fall = (min_pz >= 0.38) and (max_tilt_exc < 35.0) and end_upright_ok
        legacy_pz045 = min_pz >= 0.45
        lifted = max_oz > rest_oz + 0.12
        final_err = float(info.get("final_obj_err_xy_m", float("nan")))
        rows.append(
            {
                "clip": clip.clip_name,
                "length": clip.length,
                "steps_run": runner.step_count,
                "no_fall": no_fall,
                "legacy_pz045": legacy_pz045,
                "lifted": lifted,
                "min_pelvis_z": round(min_pz, 4),
                "max_tilt_deg": round(max_tilt, 1),
                "max_tilt_excess_deg": round(max_tilt_exc, 1),
                "final_obj_err_xy_m": round(final_err, 4),
                "joint_err_rms_rad": round(float(np.mean(j_errs)) if j_errs else float("nan"), 4),
                "action_d2_rms": round(float(np.mean(d2_list)) if d2_list else float("nan"), 4),
                "end_qvel_norm": round(float(info.get("qvel_norm", float("nan"))), 4),
                "ref_end_qvel_norm": round(ref_end_qv, 4),
                "end_foot_tilt_deg": round(float(info.get("foot_tilt_deg", float("nan"))), 2),
                **stage_info,
            }
        )
    ok_rows = [r for r in rows if r["no_fall"]]
    stage_summary = summarize_stage_failures(rows)
    summary = {
        "n_clips": n_total,
        "post_stand_steps": extra_stand,
        "no_fall_rate": len(ok_rows) / max(1, n_total),
        "no_fall_count": len(ok_rows),
        "full_success_rate": float(stage_summary["stage_release_pass_rate"]),
        "legacy_pz045_rate": sum(int(r["legacy_pz045"]) for r in rows) / max(1, n_total),
        "lift_rate": sum(int(r["lifted"]) for r in rows) / max(1, n_total),
        "obj_err_le_10cm_rate": sum(int(r["no_fall"] and r["final_obj_err_xy_m"] <= 0.10) for r in rows) / max(1, n_total),
        "obj_err_le_20cm_rate": sum(int(r["no_fall"] and r["final_obj_err_xy_m"] <= 0.20) for r in rows) / max(1, n_total),
        "median_final_obj_err_xy_m": float(np.nanmedian([r["final_obj_err_xy_m"] for r in rows])),
        "no_fall_median_obj_err_xy_m": float(np.nanmedian([r["final_obj_err_xy_m"] for r in ok_rows])) if ok_rows else float("nan"),
        "median_joint_err_rms_rad": float(np.nanmedian([r["joint_err_rms_rad"] for r in rows])),
        "no_fall_median_joint_err_rms_rad": float(np.nanmedian([r["joint_err_rms_rad"] for r in ok_rows])) if ok_rows else float("nan"),
        "no_fall_median_action_d2_rms": float(np.nanmedian([r["action_d2_rms"] for r in ok_rows])) if ok_rows else float("nan"),
        "no_fall_median_end_qvel_norm": float(np.nanmedian([r["end_qvel_norm"] for r in ok_rows])) if ok_rows else float("nan"),
        "median_ref_end_qvel_norm": float(np.nanmedian([r["ref_end_qvel_norm"] for r in rows])),
        "no_fall_median_end_foot_tilt_deg": float(np.nanmedian([r["end_foot_tilt_deg"] for r in ok_rows])) if ok_rows else float("nan"),
        **stage_summary,
    }
    return {"summary": summary, "per_clip": rows}


def main() -> None:
    p = argparse.ArgumentParser(description="500Hz MuJoCo Viewer & Benchmark for Stage 1 890-D Refiner.")
    p.add_argument("--task", type=str, default="CarryBox", choices=list(SIM2SIM_TASK_SPECS.keys()))
    p.add_argument("--refiner_ckpt", "--ckpt", dest="refiner_ckpt", type=str, required=True)
    p.add_argument("--motion_folder", type=str, default="data/OmniCarryBox")
    p.add_argument("--motion_index", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu", help="Torch device ('cpu' is fastest for B=1 MuJoCo rollout).")
    p.add_argument("--benchmark", action="store_true", help="Run headless MuJoCo benchmark across dataset clips.")
    p.add_argument("--max_clips", type=int, default=None, help="Optional cap on clips in --benchmark mode.")
    p.add_argument(
        "--post_stand_steps",
        type=int,
        default=25,
        help="Extra 50Hz hold steps after clip end to verify upright balance without falling (default 25 = 0.50s).",
    )
    p.add_argument("--out_json", type=str, default=None, help="Optional output path for benchmark JSON.")
    p.add_argument("--no_realtime", action="store_true", help="Do not sleep in viewer.")
    args = p.parse_args()

    runner = MuJoCoRefinerRunner(
        task_name=args.task,
        refiner_ckpt=args.refiner_ckpt,
        motion_folder=args.motion_folder,
        device=args.device,
    )

    if args.benchmark or args.max_clips is not None or args.out_json is not None:
        t0 = time.perf_counter()
        res = run_benchmark(runner, max_clips=args.max_clips, post_stand_steps=args.post_stand_steps)
        print("\n=== Stage 1 Refiner (890-D) 500Hz MuJoCo Benchmark ===")
        for k, v in res["summary"].items():
            print(f"  {k:34s}: {v:.4f}" if isinstance(v, float) else f"  {k:34s}: {v}")
        print(f"  elapsed_s                         : {time.perf_counter() - t0:.1f}")
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"[Saved] -> {out_p}")
        return

    import mujoco.viewer

    sub_dirs = sorted([d for d in runner.motion_folder.glob("data_*") if d.is_dir()])
    n_clips = max(1, len(sub_dirs))
    state = {"idx": int(args.motion_index) % n_clips, "paused": False, "reset": False}

    def on_key(keycode: int) -> None:
        if keycode == 32:  # Space
            state["paused"] = not state["paused"]
        elif keycode in (ord("R"), ord("r"), 259):
            state["reset"] = True
        elif keycode in (ord("N"), ord("n")):
            state["idx"] = (state["idx"] + 1) % n_clips
            state["reset"] = True
        elif keycode in (ord("P"), ord("p")):
            state["idx"] = (state["idx"] - 1) % n_clips
            state["reset"] = True

    clip = runner.load_and_reset(state["idx"])
    print(f"[Refiner Viewer] Loaded {clip.clip_name} ({clip.length} frames) | Keys: Space=Pause, R=Reset, N/P=Next/Prev")
    with mujoco.viewer.launch_passive(runner.mj_model, runner.mj_data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = [clip.root_pos_w[0, 0].item(), clip.root_pos_w[0, 1].item(), 0.65]
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -18.0
        while viewer.is_running():
            t_s = time.perf_counter()
            if state["reset"]:
                state["reset"] = False
                clip = runner.load_and_reset(state["idx"])
                print(f"[Refiner Viewer] Switched -> {clip.clip_name} ({clip.length} frames)")
            if not state["paused"]:
                info = runner.step()
                if runner.step_count % 50 == 0:
                    print(
                        f"  t={runner.step_count:3d}/{clip.length} | pz={info['pelvis_z']:.3f}m "
                        f"| tilt={info['pelvis_tilt_deg']:.1f}deg | j_rms={info['joint_err_rms_rad']:.3f}rad "
                        f"| obj_err={info['obj_xy_err_m']:.3f}m"
                    )
                extra_stand_v = max(0, int(args.post_stand_steps)) if float(clip.root_pos_w[-1, 2].item()) >= 0.62 else 0
                if runner.step_count >= clip.length + extra_stand_v or info["pelvis_z"] < 0.35:
                    print(
                        f"[End] {clip.clip_name} step={runner.step_count}/{clip.length}+{extra_stand_v} "
                        f"pz={info['pelvis_z']:.3f} tilt={info['pelvis_tilt_deg']:.1f}deg "
                        f"final_obj_err={info['final_obj_err_xy_m']:.3f}m (auto-restarting)"
                    )
                    clip = runner.load_and_reset(state["idx"])
            viewer.sync()
            if not args.no_realtime:
                dt = runner.control_dt - (time.perf_counter() - t_s)
                if dt > 0:
                    time.sleep(dt)


if __name__ == "__main__":
    main()
