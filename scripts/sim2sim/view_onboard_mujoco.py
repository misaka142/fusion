"""Interactive 3D MuJoCo Viewer for Onboard-Homologous CarryBox Deployment.

Directly drives `OnboardHomologousMuJoCoHarness` (exact onboard `PolicyRuntime` + `SafetyGuard`
+ `DepthBoxEstimator` + `BoxPoseFusionFSM` + `Mid360WorldMapper` + `g1edu_u2_v6_onboard.yaml`)
inside an interactive `mujoco.viewer` window so you can visually inspect:
  - `--variant modified` (default): Latest YAML (`grasp_x_offset_m=0.030`, `arm_gain_scale=1.25`, `fk_span=[0.21, 0.42]`)
  - `--variant baseline`: Pre-fix baseline (`grasp_x_offset_m=0.0`, `arm_gain_scale=1.0`, `fk_span=[0.26, 0.41]`)
  - `--physics degraded` (default): Real-robot degraded soft rubber fingers (`mu=0.45`, `+1.6Nm` arm lag)
  - `--physics nominal`: Nominal Stage-0 MuJoCo physics (`mu=1.20`, rigid default)
  - `--camera d435i|gemini335`: Virtual head RGB-D camera geometry

Controls inside MuJoCo 3D window:
  - `Space` : Pause / Resume
  - `R`     : Reset episode
  - Mouse drag / scroll : Orbit & zoom close to the rubber hands & box contact!
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

_FUSION_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_FUSION_ROOT), str(_FUSION_ROOT / "source" / "sugar_rl"), str(_FUSION_ROOT / "source" / "sugar_il")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mujoco
from mujoco import viewer as mj_viewer
import numpy as np
import torch

from scripts.sim2real.deploy_g1_onboard import (
    DEFAULT_CONFIG_YAML,
    compute_gravity_in_wlio,
    synchronize_target_quat_c4,
    valid_start_box,
)
from scripts.sim2real.depth_box_perception import BoxDetectionResult, DepthBoxEstimator, DepthIntrinsics
from scripts.sim2real.eval_stage0_onboard_mujoco import OnboardHomologousMuJoCoHarness
from scripts.sim2real.kinematics_np import (
    R_LINK_FROM_MUJOCO_CAM,
    T_TORSO_GEMINI_LINK,
    build_gemini_optical_to_torso,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
)
from scripts.sim2real.policy_runtime import RuntimeObservation


def _parse_args() -> argparse.Namespace:
    rel = _FUSION_ROOT / "outputs" / "releases" / "v6.0-carrybox-sim2real" / "ckpts"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["modified", "baseline"], default="modified",
                   help="modified: latest fix (dx=+3cm, arm_gain=1.25x); baseline: pre-fix (dx=0, arm_gain=1.0x)")
    p.add_argument("--physics", choices=["degraded", "nominal"], default="degraded",
                   help="degraded: soft rubber fingers + mu=0.45 + 1.6Nm arm lag; nominal: default Stage-0")
    p.add_argument("--camera", choices=["d435i", "gemini335"], default="d435i",
                   help="Virtual depth camera pose/intrinsics")
    p.add_argument("--obj_pos", type=float, nargs=3, default=[0.80, 0.0, 0.14], metavar=("X", "Y", "Z"))
    p.add_argument("--target_pos", type=float, nargs=3, default=[1.70, 0.0, 0.14], metavar=("X", "Y", "Z"))
    p.add_argument("--mass_kg", type=float, default=0.75)
    p.add_argument("--max_steps", type=int, default=900)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_ramp", action="store_true", help="Shorten 2.5s startup ramp to 0.4s for quicker viewing")
    p.add_argument("--headless", action="store_true", help="Run without opening GUI window (for smoke check)")
    p.add_argument("--tracker_ckpt", type=str, default=str(rel / "tracker.pt"))
    p.add_argument("--generator_ckpt", type=str, default=str(rel / "generator_54d_v4.ckpt"))
    p.add_argument("--motion_folder", type=str, default=str(_FUSION_ROOT / "data" / "CarryBoxUnified_Steered"))
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    h = OnboardHomologousMuJoCoHarness(
        tracker_ckpt=args.tracker_ckpt,
        generator_ckpt=args.generator_ckpt,
        motion_folder=args.motion_folder,
        config_yaml=DEFAULT_CONFIG_YAML,
        device=args.device,
    )
    m, d = h.mj_model, h.mj_data

    # Configure variant
    if args.variant == "baseline":
        h.grasp_x_offset_m = 0.0
        h.arm_gain_scale = 1.0
        h.standup_kd_scale = 1.0
        h.fusion_fsm.fk_palm_span_range_m = (0.26, 0.41)

    if args.skip_ramp:
        h.safety_cfg.startup_ramp_sec = 0.40
        h.safety.cfg.startup_ramp_sec = 0.40

    # Configure virtual camera
    if args.camera == "gemini335":
        cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth")
        fovy_deg = math.degrees(2.0 * math.atan(240.0 / 460.04107666015625))
        m.cam_fovy[cam_id] = fovy_deg
        m.cam_pos[cam_id] = T_TORSO_GEMINI_LINK[:3, 3]
        m.cam_quat[cam_id] = rotmat_to_quat_np(T_TORSO_GEMINI_LINK[:3, :3] @ R_LINK_FROM_MUJOCO_CAM)
        h.d435_intr = DepthIntrinsics.from_fovy(width=424, height=240, fovy_deg=fovy_deg)
        h.box_estimator = DepthBoxEstimator(
            box_dims_xyz=(0.34, 0.30, 0.28), T_torso_from_opt=build_gemini_optical_to_torso()
        )

    # Configure box mass & degraded physics
    orig_mass = float(m.body_mass[h.obj_body_id])
    m.body_mass[h.obj_body_id] = float(args.mass_kg)
    m.body_inertia[h.obj_body_id] *= float(args.mass_kg) / orig_mass
    mujoco.mj_setConst(m, d)

    lw_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    lh_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_rubber_hand")
    rh_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_rubber_hand")
    box_bid = h.obj_body_id
    lsp_dof = int(h.sdk_dof_adrs[15])
    rsp_dof = int(h.sdk_dof_adrs[22])
    arm_ext_torque = 1.6 if args.physics == "degraded" else 0.0

    if args.physics == "degraded":
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b in (lh_id, rh_id, box_bid):
                m.geom_friction[g, 0] = 0.45
                if b in (lh_id, rh_id):
                    m.geom_solref[g, 0] = 0.045
                    m.geom_solref[g, 1] = 1.0

    print("=" * 78)
    print(f"[Onboard MuJoCo Viewer] variant={args.variant} | physics={args.physics} | camera={args.camera}")
    print(f"  grasp_x_offset_m={h.grasp_x_offset_m:.3f}m | arm_gain_scale={h.arm_gain_scale:.2f}x | standup_kd_scale={h.standup_kd_scale:.2f}x | fk_span={h.fusion_fsm.fk_palm_span_range_m}")
    print(f"  obj_pos={args.obj_pos} -> target_pos={args.target_pos} | mass={args.mass_kg:.2f}kg")
    print("  Keys: [Space] Pause/Resume | [R] Reset | Mouse drag/scroll to inspect hand-box contact")
    print("=" * 78)

    target_pos_arr = np.asarray(args.target_pos, dtype=np.float64)
    raw_target_quat_arr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _reset_episode():
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        mujoco.mj_resetData(m, d)
        d.qpos[h.pelvis_qpos_adr : h.pelvis_qpos_adr + 3] = [0.0, 0.0, 0.76]
        d.qpos[h.pelvis_qpos_adr + 3 : h.pelvis_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        rng_init = np.random.default_rng(args.seed)
        d.qpos[h.sdk_qpos_adrs] = h.def_q_sdk + rng_init.uniform(-0.025, 0.025, size=29)
        d.qpos[h.obj_qpos_adr : h.obj_qpos_adr + 3] = np.asarray(args.obj_pos, dtype=np.float64)
        d.qpos[h.obj_qpos_adr + 3 : h.obj_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        if h.target_mocap_id >= 0:
            d.mocap_pos[h.target_mocap_id] = target_pos_arr
            d.mocap_quat[h.target_mocap_id] = raw_target_quat_arr
        mujoco.mj_forward(m, d)

        q_sdk, qd_sdk, quat_p, gyro_p = h._read_lowstate_from_mujoco()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0])
        kin_st = h.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        T_wlio_mid = h._simulate_fastlio_udp_roundtrip(0.0)
        g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, h.lio_mapper, T_wlio_mid)
        h.lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_mid)
        T_W_torso = h.lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid)

        q_startup0_pol = q_sdk[h.sdk_to_pol].copy()
        stand_box_b = np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + h.box_rest_z], dtype=np.float64)
        stand_obs = RuntimeObservation(
            base_ang_vel=gyro_p, project_gravity=proj_grav,
            q_pol=q_startup0_pol, qd_pol=qd_sdk[h.sdk_to_pol],
            tracker_obj_pos_b=stand_box_b, tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            gen_obj_pos_b=stand_box_b, gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            target_obj_pos_b=stand_box_b, target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            pelvis_z_m=kin_st.pelvis_height_above_floor_m, max_ankle_z_m=kin_st.max_ankle_height_m,
            obj_z_m=h.box_rest_z, obj_speed_mps=0.0, goal_dist_xy_m=0.0,
        )
        h.runtime.reset(stand_obs, initial_fixed_cmd_bfs=h.runtime.build_stand_cmd_bfs(q_startup0_pol))
        h.runtime.step_count = 0
        h.safety.reset(q_sdk, now_sec=0.0)
        return dict(
            loop_idx=0,
            T_W_torso=T_W_torso,
            q_startup0_pol=q_startup0_pol,
            target_quat_arr=raw_target_quat_arr.copy(),
            cam_delay_queue=[None for _ in range(max(1, h.cam_delay_steps))],
            last_det=None,
            initial_streak=0,
            runtime_active=False,
            fusion_initialized=False,
            cur_grasp_bias_m=0.0,
            cur_arm_scale=1.0,
            cur_standup_kd=1.0,
            post_place_rising=False,
            fault="",
        )

    def _step_once(st: dict) -> bool:
        loop_idx = st["loop_idx"]
        sim_now = float(loop_idx) * h.control_dt
        if loop_idx % h.lio_zoh_period == 0:
            T_wlio_mid = h._simulate_fastlio_udp_roundtrip(sim_now)
            st["T_W_torso"] = h.lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid)
        T_W_torso = st["T_W_torso"]

        q_sdk, qd_sdk, quat_p, gyro_p = h._read_lowstate_from_mujoco()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0])
        kin_st = h.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

        has_arrived_cam = False
        if loop_idx % h.cam_zoh_period == 0:
            h.d435_renderer.update_scene(d, camera="d435_depth", scene_option=h.d435_scene_opt)
            dep_m = h.d435_renderer.render()
            prev_hint = h.fusion_fsm._last_pos_b if st["fusion_initialized"] else None
            raw_det = h.box_estimator.detect(dep_m, h.d435_intr, kin_st, prev_obj_pos_b=prev_hint)
            arrived = st["cam_delay_queue"].pop(0) if h.cam_delay_steps > 0 else raw_det
            if h.cam_delay_steps > 0:
                st["cam_delay_queue"].append(raw_det)
            if arrived is not None:
                st["last_det"] = arrived
                has_arrived_cam = True
                if not st["runtime_active"]:
                    st["initial_streak"] = st["initial_streak"] + 1 if valid_start_box(
                        arrived, kin_st, h.cfg_yaml.get("box_spec", {})
                    ) else 0

        last_det: BoxDetectionResult | None = st["last_det"]
        in_ramp = (not h.safety.fault_latched) and (h.safety_cfg.startup_ramp_sec > 1e-3) and (sim_now + 1e-9 < h.safety_cfg.startup_ramp_sec)
        if in_ramp:
            u_r = min(1.0, max(0.0, sim_now / max(1e-3, h.safety_cfg.startup_ramp_sec)))
            s_r = 0.5 * (1.0 - math.cos(math.pi * u_r))
            q_ref_pol = (1.0 - s_r) * st["q_startup0_pol"] + s_r * h.def_q_pol
            ramp_bfs = h.runtime.build_stand_cmd_bfs(q_ref_pol)
            sb = last_det.obj_pos_b if (last_det is not None and last_det.valid) else np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + h.box_rest_z])
            so = last_det.obj_ori_6d if (last_det is not None and last_det.valid) else np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
            ramp_obs = RuntimeObservation(
                base_ang_vel=gyro_p, project_gravity=proj_grav, q_pol=q_sdk[h.sdk_to_pol], qd_pol=qd_sdk[h.sdk_to_pol],
                tracker_obj_pos_b=sb, tracker_obj_ori_6d=so, gen_obj_pos_b=sb, gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
                target_obj_pos_b=sb, target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
                pelvis_z_m=kin_st.pelvis_height_above_floor_m, max_ankle_z_m=kin_st.max_ankle_height_m,
                obj_z_m=h.box_rest_z, obj_speed_mps=0.0, goal_dist_xy_m=0.0,
            )
            _, q_ramp_sdk, raw_a, _, _ = h.runtime.step(ramp_obs, override_cmd_bfs=ramp_bfs)
            safe_cmd = h.safety.filter_command(
                now_sec=sim_now, last_lowstate_sec=sim_now, q_measured_sdk=q_sdk, qd_measured_sdk=qd_sdk,
                proj_grav_pelvis=proj_grav, pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                q_policy_target_sdk=q_ramp_sdk, allow_ground_checks=True,
            )
            h._step_mujoco_500hz(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
            q_rn, qd_rn, qp_rn, gy_rn = h._read_lowstate_from_mujoco()
            pg_rn = quat_to_rotmat_np(qp_rn).T @ np.array([0.0, 0.0, -1.0])
            ramp_obs.base_ang_vel, ramp_obs.project_gravity = gy_rn, pg_rn
            ramp_obs.q_pol, ramp_obs.qd_pol = q_rn[h.sdk_to_pol], qd_rn[h.sdk_to_pol]
            h.runtime.advance_after_step(ramp_obs, raw_a, override_next_cmd_bfs=ramp_bfs)
            h.runtime.step_count = 0
            st["loop_idx"] += 1
            return True

        if not st["runtime_active"]:
            if last_det is None or st["initial_streak"] < h.fusion_fsm.reacquire_vision_frames:
                st["fault"] = "initial_box_unconfirmed"
                return False
            ref_fwd_q = rotmat_to_quat_np(kin_st.R_g_torso.T)
            h.fusion_fsm.reset(init_pos_b=last_det.obj_pos_b, init_quat_b=last_det.obj_quat_b, ref_forward_quat_b=ref_fwd_q)
            st["fusion_initialized"] = True
            st["target_quat_arr"] = synchronize_target_quat_c4(raw_target_quat_arr, T_W_torso, h.fusion_fsm._last_quat_b)
            fused = h.fusion_fsm.update(vision_det=last_det, has_new_vision_frame=True, kin=kin_st, contact_intent=0.0, T_W_torso=T_W_torso)
            st["cur_grasp_bias_m"] = h.grasp_x_offset_m if fused.state == "VISION_TRACK" else 0.0
        else:
            fused = h.fusion_fsm.update(
                vision_det=last_det, has_new_vision_frame=has_arrived_cam, kin=kin_st,
                contact_intent=float(h.runtime.current_cmd_36_pol[35]), T_W_torso=T_W_torso,
                settled=h.runtime.is_latched and not h.runtime.is_safe_standing,
            )
            if fused.vision_lost_timeout and not h.runtime.is_safe_standing:
                h.runtime.trigger_safe_stand()
                st["fault"] = "vision_timeout"
            _bpw_r = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
            if (
                (not st["post_place_rising"])
                and (not h.runtime.is_latched)
                and h.runtime.has_lifted_box
                and (h.runtime.max_obj_z > h.box_rest_z + 0.15)
                and (fused.est_obj_z_above_floor_m < h.box_rest_z + 0.04)
                and (float(h.runtime.current_cmd_36_pol[35]) < 0.25)
                and (float(np.linalg.norm(_bpw_r[:2] - target_pos_arr[:2])) < h.rt_cfg.settle_latch_xy_thresh)
            ):
                st["post_place_rising"] = True
            want_b = h.grasp_x_offset_m if (h.grasp_x_offset_m != 0.0 and fused.state == "VISION_TRACK" and not st["post_place_rising"] and not h.runtime.is_latched and not h.runtime.is_safe_standing) else 0.0
            db = want_b - st["cur_grasp_bias_m"]
            st["cur_grasp_bias_m"] = want_b if abs(db) <= 0.015 else st["cur_grasp_bias_m"] + (0.015 if db > 0.0 else -0.015)

        fwd_bias_b = st["cur_grasp_bias_m"] * kin_st.R_g_torso[0]
        t_pos_b, t_quat_b = h.lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_arr, st["target_quat_arr"])
        box_pos_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
        goal_dist = float(np.linalg.norm(box_pos_w[:2] - target_pos_arr[:2]))
        rt_obs = RuntimeObservation(
            base_ang_vel=gyro_p, project_gravity=proj_grav, q_pol=q_sdk[h.sdk_to_pol], qd_pol=qd_sdk[h.sdk_to_pol],
            tracker_obj_pos_b=fused.tracker_obj_pos_b + fwd_bias_b, tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
            gen_obj_pos_b=fused.gen_obj_pos_b, gen_obj_quat_b=fused.gen_obj_quat_b,
            target_obj_pos_b=t_pos_b, target_obj_quat_b=t_quat_b,
            pelvis_z_m=kin_st.pelvis_height_above_floor_m, max_ankle_z_m=kin_st.max_ankle_height_m,
            obj_z_m=fused.est_obj_z_above_floor_m, obj_speed_mps=fused.est_obj_speed_mps, goal_dist_xy_m=goal_dist,
        )
        if not st["runtime_active"]:
            h.runtime.activate_autonomous_from_stand(rt_obs, seed=args.seed)
            st["runtime_active"] = True

        _, q_target_sdk, raw_a, _, _ = h.runtime.step(rt_obs)
        safe_cmd = h.safety.filter_command(
            now_sec=sim_now, last_lowstate_sec=sim_now, q_measured_sdk=q_sdk, qd_measured_sdk=qd_sdk,
            proj_grav_pelvis=proj_grav, pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
            q_policy_target_sdk=q_target_sdk, allow_ground_checks=True,
        )
        if safe_cmd.mode == "DAMPING_FAULT":
            st["fault"] = safe_cmd.fault_reason
            print(f"[FAULT @ step={h.runtime.step_count}] {safe_cmd.fault_reason}")
            return False

        want_s = h.arm_gain_scale if (st["runtime_active"] and not st["post_place_rising"] and not h.runtime.is_latched and not h.runtime.is_safe_standing) else 1.0
        ds = want_s - st["cur_arm_scale"]
        st["cur_arm_scale"] = want_s if abs(ds) <= 0.03 else st["cur_arm_scale"] + (0.03 if ds > 0.0 else -0.03)
        want_k = h.standup_kd_scale if (st["runtime_active"] and ((st["post_place_rising"] and kin_st.pelvis_height_above_floor_m >= 0.54) or (h.runtime.is_latched and not h.runtime.is_safe_standing))) else 1.0
        dk = want_k - st["cur_standup_kd"]
        st["cur_standup_kd"] = want_k if abs(dk) <= 0.03 else st["cur_standup_kd"] + (0.03 if dk > 0.0 else -0.03)
        kp_tx, kd_tx = safe_cmd.kp_cmd_sdk.copy(), safe_cmd.kd_cmd_sdk.copy()
        if safe_cmd.mode == "ACTIVE":
            if st["cur_arm_scale"] != 1.0:
                kp_tx[15:29] *= st["cur_arm_scale"]
                kd_tx[15:29] *= st["cur_arm_scale"]
            if st["cur_standup_kd"] != 1.0:
                kd_tx[:15] *= st["cur_standup_kd"]

        if arm_ext_torque != 0.0:
            d.qfrc_applied[lsp_dof] = arm_ext_torque
            d.qfrc_applied[rsp_dof] = arm_ext_torque
        h._step_mujoco_500hz(safe_cmd.q_cmd_sdk, kp_tx, kd_tx)
        d.qfrc_applied[lsp_dof] = 0.0
        d.qfrc_applied[rsp_dof] = 0.0

        q_n, qd_n, qp_n, gy_n = h._read_lowstate_from_mujoco()
        pg_n = quat_to_rotmat_np(qp_n).T @ np.array([0.0, 0.0, -1.0])
        kin_n = h.kin_engine.compute_state(q_n, project_gravity_pelvis=pg_n)
        next_obs = RuntimeObservation(
            base_ang_vel=gy_n, project_gravity=pg_n, q_pol=q_n[h.sdk_to_pol], qd_pol=qd_n[h.sdk_to_pol],
            tracker_obj_pos_b=fused.tracker_obj_pos_b + st["cur_grasp_bias_m"] * kin_n.R_g_torso[0],
            tracker_obj_ori_6d=fused.tracker_obj_ori_6d, gen_obj_pos_b=fused.gen_obj_pos_b, gen_obj_quat_b=fused.gen_obj_quat_b,
            target_obj_pos_b=t_pos_b, target_obj_quat_b=t_quat_b,
            pelvis_z_m=kin_n.pelvis_height_above_floor_m, max_ankle_z_m=kin_n.max_ankle_height_m,
            obj_z_m=fused.est_obj_z_above_floor_m, obj_speed_mps=fused.est_obj_speed_mps, goal_dist_xy_m=goal_dist,
        )
        h.runtime.advance_after_step(next_obs, raw_a)
        st["loop_idx"] += 1

        if h.runtime.step_count % 50 == 0:
            bpos = d.xpos[box_bid]
            f_sum, f_buf = 0.0, np.zeros(6)
            for ic in range(d.ncon):
                c = d.contact[ic]
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (b1 == box_bid and b2 in (lw_id, lh_id)) or (b2 == box_bid and b1 in (lw_id, lh_id)):
                    mujoco.mj_contactForce(m, d, ic, f_buf)
                    f_sum += float(abs(f_buf[0]))
            true_err = float(np.linalg.norm(bpos[:2] - target_pos_arr[:2]))
            print(
                f"[Step {h.runtime.step_count:4d}] fsm={fused.state:13s} | pel_z={d.qpos[h.pelvis_qpos_adr+2]:.3f}m | "
                f"box_z={bpos[2]:.3f}m | span={kin_n.palm_span_m*100:.1f}cm | grip_L={f_sum:4.1f}N | "
                f"err={true_err*100:5.1f}cm | latched={h.runtime.is_latched}"
            )
        return True

    try:
        st = _reset_episode()
        if args.headless:
            while h.runtime.step_count < args.max_steps:
                if not _step_once(st):
                    break
            print(f"[Done] steps={h.runtime.step_count} latched={h.runtime.is_latched} fault='{st['fault']}'")
        else:
            flags = {"reset": False, "paused": False}

            def _on_key(keycode: int) -> None:
                if keycode in (82, 114):
                    flags["reset"] = True
                elif keycode == 32:
                    flags["paused"] = not flags["paused"]

            with mj_viewer.launch_passive(m, d, key_callback=_on_key) as viewer:
                viewer.cam.lookat[:] = np.array([0.75, 0.0, 0.55], dtype=np.float64)
                viewer.cam.distance = 2.4
                viewer.cam.elevation = -16.0
                viewer.cam.azimuth = 128.0
                while viewer.is_running():
                    t0 = time.perf_counter()
                    if flags["reset"]:
                        flags["reset"] = False
                        st = _reset_episode()
                        viewer.sync()
                        print("[Viewer] Reset episode.")
                        continue
                    if flags["paused"]:
                        viewer.sync()
                        time.sleep(0.02)
                        continue
                    if h.runtime.step_count < args.max_steps and not st["fault"]:
                        _step_once(st)
                    viewer.sync()
                    rem = h.control_dt - (time.perf_counter() - t0)
                    if rem > 0.0:
                        time.sleep(rem)
    finally:
        h.close()


if __name__ == "__main__":
    main()
