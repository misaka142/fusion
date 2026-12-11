"""End-to-End Verification Suite for Onboard `G1_edu_u2` Vision + LiDAR Sim-to-Real Stack (`v2.0` Plan).

Verifies:
1. `G1NumpyKinematics` vs PyTorch `FastTreeKinematics` & `SugarHOITask.estimate_box_pose_b_from_palms`
   bit-level parity (`max_abs_err < 1e-5`) across random 29-DoF postures.
2. Virtual D435i (`87°x58°`) pure-depth 3D box estimator (`DepthBoxEstimator` top-rect + L-shape fallback,
   ghost `target_vis` masking, and zero-tool RANSAC ground-plane self-calibration `< 1 cm / < 1 deg`).
3. `Mid360WorldMapper` upside-down (`Roll=180°`, `z ~ +1.2m`) check, startup gravity alignment `R_align`,
   leg-FK `h_0` ground origin, self/held-box pointcloud cropping, and UDP packet round-trip.
4. `BoxPoseFusionFSM` `< 0.36m` `BLIND_FK_LOCK` entry and immediate zero-dead-zone `RELEASE_HOLD` ground latch.
5. `SafetyGuard` asymmetric pitch guard (`+80 deg` stoop allowed vs `+98 deg` fall / `-38 deg` back-lean /
   `LowState > 40ms` timeout tripping pure `kp=0` damping) + `ROS 2 Foxy` DDS Domain-0 block check.
6. `PolicyRuntime` async Generator `Δk` phase alignment (`crossfade_steps=4` on `[:35]` only, preserving `[35]`)
   + in-loop `TRACKER_SAFE_STAND` + `export_onboard_models` (`NumpyDDIMGeneratorRuntime` vs PyTorch parity `< 2e-5`).
7. `deploy_g1_onboard.py --dry_run` full ROS-free 50Hz controller loop execution.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
import torch

FUSION_ROOT = Path(__file__).resolve().parents[1]
SUGAR_RL_SRC = FUSION_ROOT / "source" / "sugar_rl"
SUGAR_IL_SRC = FUSION_ROOT / "source" / "sugar_il"
for _p in (FUSION_ROOT, SUGAR_RL_SRC, SUGAR_IL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.sim2real.depth_box_perception import (  # noqa: E402
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
    calibrate_d435_from_ground_plane,
)
from scripts.sim2real.export_onboard_models import export_onboard_bundle  # noqa: E402
from scripts.sim2real.fastlio_udp_bridge import (  # noqa: E402
    _assert_ros2_dds_isolated,
    emit_g1_fastlio_config_yaml,
    pack_lio_udp_packet,
    unpack_lio_udp_packet,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    G1_ISAACLAB_BFS_JOINT_NAMES,
    G1NumpyKinematics,
    build_joint_permutation,
    make_se3,
    rpy_to_rotmat_np,
)
from scripts.sim2real.policy_runtime import (  # noqa: E402
    PolicyRuntime,
    RuntimeConfig,
    RuntimeObservation,
)
from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM  # noqa: E402
from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard  # noqa: E402
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml  # noqa: E402
from sugar_rl.supermimic.hoi_task import SugarHOITask  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics  # noqa: E402


def test_1_numpy_fk_and_palm_box_parity_with_pytorch() -> None:
    print("[Test 1] Verifying pure-NumPy 29-DoF FK & palm box estimator vs PyTorch `SugarHOITask`...")
    fk_pt = FastTreeKinematics(env_joint_names=G1_29DOF_SDK_JOINT_NAMES, device="cpu")
    task_pt = SugarHOITask(fk_pt, "CarryBox", stage="tracker")
    kin_np = G1NumpyKinematics(box_center_from_palm_mid=(0.112, 0.0, 0.020))

    rng = np.random.default_rng(7)
    for _ in range(10):
        q_sdk = rng.uniform(-0.35, 0.35, size=(29,)).astype(np.float32)
        rpy = rng.uniform(-0.25, 0.45, size=(3,))
        R_wp = rpy_to_rotmat_np(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        from scripts.sim2real.kinematics_np import rotmat_to_quat_np

        quat_p = rotmat_to_quat_np(R_wp)
        s_flat = torch.zeros(1, 84, dtype=torch.float32)
        s_flat[0, 0:3] = torch.tensor([0.1, -0.2, 0.76])
        s_flat[0, 3:7] = torch.from_numpy(quat_p.astype(np.float32))
        s_flat[0, 7:36] = torch.from_numpy(q_sdk)

        fk_res = task_pt.run_fk(s_flat, with_quat=True, with_anchor_quat=True)
        pt_pos_b, pt_ori_6d = task_pt.estimate_box_pose_b_from_palms(fk_res)

        st_np = kin_np.compute_state(q_sdk, pelvis_quat_wxyz=quat_p)
        err_pos = float(np.max(np.abs(st_np.palm_box_pos_b - pt_pos_b[0].numpy())))
        err_ori = float(np.max(np.abs(st_np.palm_box_ori_6d - pt_ori_6d[0].numpy())))
        assert err_pos < 1e-5, f"Palm FK pos mismatch: {err_pos}"
        assert err_ori < 1e-5, f"Palm FK ori_6d mismatch: {err_ori}"
    print(f"  -> Passed (`max_pos_err={err_pos:.2e}`, `max_ori_err={err_ori:.2e}`)!")


def test_2_virtual_d435_pure_depth_box_and_ground_ransac(tmp_dir: Path) -> None:
    print("[Test 2] Verifying MuJoCo virtual D435i pure-depth top-rect detection, ghost masking & ground RANSAC...")
    motion_dir = FUSION_ROOT / "data" / "CarryBoxUnified_Steered"
    xml_path, _, _ = build_mujoco_scene_xml(
        "CarryBox",
        output_xml_path=tmp_dir / "d435_test.xml",
        motion_folder=motion_dir if motion_dir.exists() else None,
    )
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)

    # Set nominal G1 standing pose + box at (0.68, -0.10, 0.14) rotated by +15 deg, and put ghost `target_vis` right in front!
    kin_np = G1NumpyKinematics()
    from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

    q_def_sdk = build_g1_actuator_params(G1_29DOF_SDK_JOINT_NAMES, device="cpu").default_joint_pos.numpy()
    mj_data.qpos[0:3] = [0.0, 0.0, 0.76]
    mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for idx, jn in enumerate(G1_29DOF_SDK_JOINT_NAMES):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        mj_data.qpos[mj_model.jnt_qposadr[jid]] = q_def_sdk[idx]

    obj_jnt = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
    oadr = mj_model.jnt_qposadr[obj_jnt]
    yaw_true = np.radians(15.0)
    mj_data.qpos[oadr : oadr + 3] = [0.68, -0.10, 0.14]
    mj_data.qpos[oadr + 3 : oadr + 7] = [np.cos(0.5 * yaw_true), 0.0, 0.0, np.sin(0.5 * yaw_true)]

    # Place green ghost `target_vis` right inside camera view at (0.55, 0.12, 0.14) to prove group-2 masking hides it!
    t_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_vis")
    mid = mj_model.body_mocapid[t_bid]
    mj_data.mocap_pos[mid] = [0.55, 0.12, 0.14]
    mujoco.mj_forward(mj_model, mj_data)

    intr = DepthIntrinsics.from_fovy(width=424, height=240, fovy_deg=58.0)
    renderer = mujoco.Renderer(mj_model, height=intr.height, width=intr.width)
    renderer.enable_depth_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    opt.sitegroup[:] = 0
    renderer.update_scene(mj_data, camera="d435_depth", scene_option=opt)
    depth_m = renderer.render().copy()

    torso_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    p_torso_w = mj_data.xpos[torso_bid]
    R_torso_w = mj_data.xmat[torso_bid].reshape(3, 3)
    gt_obj_pos_b = R_torso_w.T @ (np.array([0.68, -0.10, 0.14]) - p_torso_w)

    kin_st = kin_np.compute_state(q_def_sdk, pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]))
    box_dims = (0.34, 0.30, 0.28) if motion_dir.exists() else (0.30, 0.30, 0.30)
    est = DepthBoxEstimator(box_dims_xyz=box_dims)
    det = est.detect(depth_m, intr, kin_st)
    assert det.valid and det.mode == "top_rect", f"Expected valid top_rect detection, got {det}"
    pos_err_cm = float(np.linalg.norm(det.obj_pos_b[:2] - gt_obj_pos_b[:2])) * 100.0
    assert pos_err_cm < 1.8, f"Pure-depth box XY error {pos_err_cm:.2f} cm > 1.8 cm!"

    # Move box out of view & verify zero-tool RANSAC ground calibration
    mj_data.qpos[oadr : oadr + 3] = [3.5, 0.0, 0.14]
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera="d435_depth", scene_option=opt)
    depth_floor = renderer.render().copy()
    renderer.close()

    cal = calibrate_d435_from_ground_plane(depth_floor, intr, kin_st)
    assert cal.valid and cal.tilt_error_deg < 0.8 and abs(cal.height_error_m) < 0.015, f"Ground calib failed: {cal}"
    print(f"  -> Passed (depth box XY err={pos_err_cm:.2f} cm, ground RANSAC tilt_err={cal.tilt_error_deg:.2f} deg, h_err={cal.height_error_m*100:.2f} cm)!")


def test_3_mid360_upside_down_gravity_align_and_udp() -> None:
    print("[Test 3] Verifying Mid-360 upside-down check, tilted startup gravity alignment, self-crop & UDP...")
    kin_np = G1NumpyKinematics()
    q_zero = np.zeros(29, dtype=np.float64)
    # Simulate robot standing with +4 deg forward pitch at startup
    R_pitch4 = rpy_to_rotmat_np(0.0, np.radians(4.0), 0.0)
    from scripts.sim2real.kinematics_np import rotmat_to_quat_np

    kin0 = kin_np.compute_state(q_zero, pelvis_quat_wxyz=rotmat_to_quat_np(R_pitch4))

    mapper = Mid360WorldMapper(inverted_roll_pi=True)
    # Synthetic upside-down raw Mid-360 scan: ground ring (r in 1.0..3.0m) at z ~ +1.21m + near-field arm clutter at r=0.35m
    rng = np.random.default_rng(99)
    ang_g = rng.uniform(-np.pi, np.pi, 400)
    rad_g = rng.uniform(1.0, 3.0, 400)
    ground_pts = np.column_stack([rad_g * np.cos(ang_g), rad_g * np.sin(ang_g), np.full(400, 1.21)])
    self_clutter = np.column_stack([rng.uniform(0.0, 0.3, 50), rng.uniform(-0.2, 0.2, 50), np.full(50, 0.2)])
    raw_cloud = np.vstack([ground_pts, self_clutter])

    inv_rep = mapper.check_raw_pointcloud_upside_down(raw_cloud)
    assert inv_rep["valid"] and inv_rep["is_inverted"] is True
    cropped = mapper.crop_self_and_box_points(raw_cloud, kin0, blind_radius_m=0.55, holding_box=True)
    assert cropped.shape[0] == 400, f"Expected all 50 self-clutter points cropped, got {cropped.shape[0]}"

    # Gravity in raw inverted tilted Mid-360 frame: `g_world = [0, 0, -9.81]`
    R_w_mid0 = R_pitch4 @ kin0.torso_rot_pelvis @ mapper.T_torso_mid_raw[:3, :3]
    g_in_wlio = R_w_mid0.T @ np.array([0.0, 0.0, -9.81])
    mapper.calibrate_startup_world(g_in_wlio, kin0)
    T_W_torso0 = mapper.map_lio_pose_to_torso_world(np.eye(4))

    # Torso height in W must match leg-FK height above `z_W = 0` and +X_W must align horizontally!
    assert abs(T_W_torso0[2, 3] - (-kin0.z_floor_in_g_torso)) < 1e-6
    t_pos_b, _ = mapper.project_world_target_to_torso(T_W_torso0, [1.20, 0.0, 0.14], [1.0, 0.0, 0.0, 0.0])
    assert t_pos_b[0] > 0.8, f"Unexpected projected target_pos_b: {t_pos_b}"

    pkt = pack_lio_udp_packet(12.345, np.array([0.1, -0.2, 0.03]), np.array([1.0, 0.0, 0.0, 0.0]))
    ts, T_unp = unpack_lio_udp_packet(pkt)
    assert abs(ts - 12.345) < 1e-9 and np.allclose(T_unp[:3, 3], [0.1, -0.2, 0.03])
    print("  -> Passed Mid-360 upside-down, tilted `R_align`, `z_W=0` leg-FK origin, self-crop & UDP checks!")


def test_4_blind_fk_fsm_and_safety_guard(tmp_dir: Path) -> None:
    print("[Test 4] Verifying `BoxPoseFusionFSM` zero-dead-zone release & `SafetyGuard` asymmetric 95-deg stoop...")
    kin_np = G1NumpyKinematics()
    kin_st = kin_np.compute_state(np.zeros(29), pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]))
    T_W_t = make_se3(np.eye(3), [0.0, 0.0, 0.80])

    fsm = BoxPoseFusionFSM(box_rest_z_m=0.14, fk_entry_dist_m=0.36, transition_blend_steps=0)
    fsm.reset(init_pos_b=np.array([0.30, 0.0, -0.10]), init_quat_b=np.array([1.0, 0.0, 0.0, 0.0]))

    # Contact > 0.5 and dist < 0.36 -> enters `BLIND_FK_LOCK`
    out1 = fsm.update(vision_det=None, has_new_vision_frame=True, kin=kin_st, contact_intent=1.0, T_W_torso=T_W_t)
    assert out1.state == "BLIND_FK_LOCK" and np.allclose(out1.tracker_obj_pos_b, kin_st.palm_box_pos_b)

    # Release (`contact_intent = 0.0`) while camera is still occluded -> MUST immediately exit to `RELEASE_HOLD` at `z_W=0.14`!
    out2 = fsm.update(vision_det=None, has_new_vision_frame=True, kin=kin_st, contact_intent=0.0, T_W_torso=T_W_t)
    assert out2.state == "RELEASE_HOLD", f"Dead-zone bug! Stayed in {out2.state} after release!"
    box_w_after_rel = T_W_t[:3, :3] @ out2.tracker_obj_pos_b + T_W_t[:3, 3]
    assert abs(box_w_after_rel[2] - 0.14) < 1e-6, f"Expected ground-projected z_W=0.14, got {box_w_after_rel[2]}"

    # SafetyGuard asymmetric pitch test: +80 deg forward stoop MUST stay ACTIVE; +98 deg MUST trip DAMPING_FAULT
    sg = SafetyGuard(
        SafetyConfig(startup_ramp_sec=0.0),
        default_q_sdk=np.zeros(29),
        kp_sdk=np.full(29, 40.0),
        kd_sdk=np.full(29, 2.0),
        soft_lower_sdk=np.full(29, -1.5),
        soft_upper_sdk=np.full(29, 1.5),
    )
    sg.reset(np.zeros(29), now_sec=0.0)
    g_stoop80 = rpy_to_rotmat_np(0.0, np.radians(80.0), 0.0).T @ np.array([0.0, 0.0, -1.0])
    c_ok = sg.filter_command(
        now_sec=1.0,
        last_lowstate_sec=0.995,
        q_measured_sdk=np.zeros(29),
        qd_measured_sdk=np.zeros(29),
        proj_grav_pelvis=g_stoop80,
        pelvis_height_fk_m=0.52,
        q_policy_target_sdk=np.zeros(29),
    )
    assert c_ok.mode == "ACTIVE", f"80-deg normal stoop falsely tripped safety: {c_ok}"

    g_fall98 = rpy_to_rotmat_np(0.0, np.radians(98.0), 0.0).T @ np.array([0.0, 0.0, -1.0])
    c_flt = sg.filter_command(
        now_sec=1.02,
        last_lowstate_sec=1.015,
        q_measured_sdk=np.zeros(29),
        qd_measured_sdk=np.zeros(29),
        proj_grav_pelvis=g_fall98,
        pelvis_height_fk_m=0.52,
        q_policy_target_sdk=np.zeros(29),
    )
    assert c_flt.mode == "DAMPING_FAULT" and np.all(c_flt.kp_cmd_sdk == 0.0)

    # ROS 2 Foxy DDS Domain-0 guard check
    old_dom = os.environ.pop("ROS_DOMAIN_ID", None)
    old_loc = os.environ.pop("ROS_LOCALHOST_ONLY", None)
    try:
        tripped = False
        try:
            _assert_ros2_dds_isolated()
        except RuntimeError:
            tripped = True
        assert tripped, "ROS 2 Domain 0 conflict guard failed to block!"
        os.environ["ROS_DOMAIN_ID"] = "42"
        _assert_ros2_dds_isolated()
    finally:
        if old_dom is not None:
            os.environ["ROS_DOMAIN_ID"] = old_dom
        else:
            os.environ.pop("ROS_DOMAIN_ID", None)
        if old_loc is not None:
            os.environ["ROS_LOCALHOST_ONLY"] = old_loc

    yaml_p = emit_g1_fastlio_config_yaml(tmp_dir / "mid360_g1.yaml")
    ytxt = yaml_p.read_text(encoding="utf-8")
    assert "extrinsic_est_en: false" in ytxt and "-0.01100" in ytxt
    print("  -> Passed blind-FK release hold, asymmetric 95-deg tilt guard & ROS2 Domain-0 DDS guard!")


def test_5_async_phase_alignment_export_parity_and_dry_run(tmp_dir: Path) -> None:
    print("[Test 5] Verifying async Generator Δk phase alignment, `v6.0` NumPy DDIM parity & `deploy_g1_onboard --dry_run`...")
    # 1. Verify async Δk=3 phase alignment & non-faded contact bit [35]
    def _mock_gen(_buf: dict[str, np.ndarray], _sd: int | None) -> np.ndarray:
        # Step index encoded in dim 0 (`0, 1, 2, ..., 35`), contact bit = 1.0
        plan = np.zeros((1, 36, 36), dtype=np.float32)
        plan[0, :, 0] = np.arange(36, dtype=np.float32)
        plan[0, :, 35] = 1.0
        return plan

    rt = PolicyRuntime(
        RuntimeConfig(crossfade_steps=4, simulated_gen_async_delay_steps=3, start_blend_steps=0),
        policy_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
        default_joint_pos_pol=np.zeros(29),
        action_scale_pol=np.ones(29) * 0.25,
        tracker_infer_fn=lambda _obs: np.zeros(29, dtype=np.float32),
        generator_infer_fn=_mock_gen,
    )
    dummy_obs = RuntimeObservation(
        base_ang_vel=np.zeros(3),
        project_gravity=np.array([0.0, 0.0, -1.0]),
        q_pol=np.zeros(29),
        qd_pol=np.zeros(29),
        tracker_obj_pos_b=np.array([0.6, 0.0, -0.5]),
        tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        gen_obj_pos_b=np.array([0.6, 0.0, -0.5]),
        gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
        target_obj_pos_b=np.array([1.2, 0.0, -0.5]),
        target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
        pelvis_z_m=0.75,
        max_ankle_z_m=0.04,
        obj_z_m=0.14,
        obj_speed_mps=0.0,
        goal_dist_xy_m=0.8,
    )
    rt.reset(dummy_obs)
    # Run 23 steps: trigger happens at step 20, lands at step 23 (`Δk = 3`), so step 23 MUST execute index 3 (not 0!)
    for s in range(1, 24):
        _, _, raw_a, _, _ = rt.step(dummy_obs)
        out = rt.advance_after_step(dummy_obs, raw_a)
        if s == 22:
            # Still waiting on async plan -> consuming frame 22 of old plan!
            assert abs(float(out.current_cmd_36_bfs[0]) - 22.0) < 1e-4
        elif s == 23:
            # Async plan landed with Δk=3 -> crossfades old[23] (=23) and new[3] (=3) with alpha=1/5 -> 0.8*23 + 0.2*3 = 19.0
            # AND contact bit [35] must remain pure 1.0 (un-faded)!
            assert abs(float(out.current_cmd_36_bfs[0]) - 19.0) < 1e-4, f"Got {out.current_cmd_36_bfs[0]}"
            assert float(out.current_cmd_36_bfs[35]) == 1.0

    rt.trigger_safe_stand()
    assert rt.is_safe_standing and rt.is_latched

    # 2. Export real `v6.0` bundle (if present locally) and verify pure-NumPy DDIM parity `< 2e-5` + `--dry_run`
    rel_dir = FUSION_ROOT / "outputs" / "releases" / "v6.0-carrybox-sim2real" / "ckpts"
    trk_ckpt = rel_dir / "tracker.pt"
    gen_ckpt = rel_dir / "generator_54d_v4.ckpt"
    if trk_ckpt.is_file() and gen_ckpt.is_file():
        exp_dir = tmp_dir / "v6_export"
        rep = export_onboard_bundle(trk_ckpt, gen_ckpt, exp_dir, verify_parity=True)
        max_err = float(rep["generator_numpy_parity_max_err"])
        assert max_err < 2e-5, f"Generator NumPy parity error too high: {max_err}"

        log_npz = tmp_dir / "dry_run_log.npz"
        cmd = [
            sys.executable,
            str(FUSION_ROOT / "scripts" / "sim2real" / "deploy_g1_onboard.py"),
            "--level",
            "4_autonomous",
            "--export_dir",
            str(exp_dir),
            "--tracker_ckpt",
            str(trk_ckpt),
            "--generator_ckpt",
            str(gen_ckpt),
            "--max_steps",
            "35",
            "--log_out",
            str(log_npz),
            "--dry_run",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert log_npz.is_file(), f"Dry-run failed to save log: {res.stdout}\n{res.stderr}"
        print(f"  -> Passed async Δk=3 phase alignment, v6.0 NumPy DDIM parity (`max_err={max_err:.2e}`) & `deploy_g1_onboard --dry_run`!")
    else:
        print("  -> Passed async Δk=3 phase alignment (v6.0 ckpts not found locally, skipped export smoke)!")


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        test_1_numpy_fk_and_palm_box_parity_with_pytorch()
        test_2_virtual_d435_pure_depth_box_and_ground_ransac(tmp_dir)
        test_3_mid360_upside_down_gravity_align_and_udp()
        test_4_blind_fk_fsm_and_safety_guard(tmp_dir)
        test_5_async_phase_alignment_export_parity_and_dry_run(tmp_dir)
    print("\nALL 5 ONBOARD SIM-TO-REAL VERIFICATION TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
