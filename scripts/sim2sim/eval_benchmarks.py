"""Reproducible Multi-Seed MuJoCo Sim-to-Sim Benchmark Suite (Phase 0 ~ Phase III).

Evaluates the 5 CarryBox KPIs defined in `SIM2SIM_DIAGNOSIS_AND_FINETUNE_PLAN.md`:
- Replay baseline (Sim-to-Sim alignment vs Isaac Sim `rl_dataset` metrics)
- Closed-loop clip benchmark (`10 clips x 5 seeds = 50 runs`, or `--quick` subset)
- Oblique angle benchmark (`d=1.15m`, `yaw in {0, 15, 30, 45, 90, 135} deg x 5 seeds`)
- Zero-training ablation (`Baseline t-1` vs `Phase 0 t-5` vs `Phase I t-5 + CrossFade + Latch`)

All P2 placement accuracy metrics are recorded at the first post-lift settle snapshot
BEFORE the Phase I steady-state latch engages (strict evaluation isolation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2sim.carry_stage_metrics import CarryStageTracker, summarize_stage_failures  # noqa: E402
from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner, load_single_motion_clip  # noqa: E402


DEFAULT_SEEDS: list[int] = [0, 1, 2, 3, 4]
DEFAULT_OBLIQUE_ANGLES_DEG: list[int] = [0, 15, 30, 45, 90, 135]
DEFAULT_OBLIQUE_DIST_M: float = 1.15
DEFAULT_OBLIQUE_TARGET_POS: tuple[float, float, float] = (1.85, 0.0, 0.17)
FALL_PELVIS_Z_THRESH: float = 0.45


def _yaw_deg_to_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(np.radians(yaw_deg))
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


def _select_clip_indices(motion_folder: Path, n_clips: int) -> list[int]:
    clips = sorted([d for d in motion_folder.glob("data_*") if d.is_dir()])
    total = len(clips)
    if total == 0:
        raise FileNotFoundError(f"No `data_*` clips found under: {motion_folder}")
    if n_clips >= total:
        return list(range(total))
    if n_clips <= 1:
        return [0]
    return sorted({int(round(i * (total - 1) / float(n_clips - 1))) for i in range(n_clips)})


def _nanmedian(vals: list[float]) -> float:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    return float(np.median(arr)) if arr.size > 0 else float("nan")


def _nanmean(vals: list[float]) -> float:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    return float(np.mean(arr)) if arr.size > 0 else float("nan")


def run_replay_benchmark(
    tracker_ckpt: Path,
    motion_folder: Path,
    device: str,
    max_clips: int | None = None,
    compare_isaac_json: Path | None = None,
) -> dict[str, Any]:
    """Run open-loop Tracker replay across clips in `motion_folder` to isolate low-level Sim-to-Sim gap."""
    clips = sorted([d for d in motion_folder.glob("data_*") if d.is_dir()])
    if not clips:
        raise FileNotFoundError(f"No `data_*` clips found under: {motion_folder}")
    indices = list(range(len(clips))) if max_clips is None else _select_clip_indices(motion_folder, max_clips)

    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        tracker_ckpt=tracker_ckpt,
        mode="replay",
        motion_folder=motion_folder,
        motion_index=indices[0],
        device=device,
    )

    survived = 0
    final_errs: list[float] = []
    joint_rms_list: list[float] = []
    per_clip: list[dict[str, Any]] = []

    for idx in indices:
        runner.clip = load_single_motion_clip(motion_folder, motion_index=idx, device=runner.device)
        runner.reset()
        assert runner.clip is not None
        T = runner.clip.length
        min_pz = 999.0
        q_errs: list[float] = []
        last_goal_xy = float("nan")

        for t in range(T):
            info = runner.step()
            min_pz = min(min_pz, info["pelvis_z"])
            last_goal_xy = info["goal_dist_xy_m"]
            q_pol = torch.as_tensor(runner.mj_data.qpos[runner.pol_qpos_adrs], dtype=torch.float32, device=runner.device)
            q_ref = runner.clip.joint_pos_bfs[min(t + 1, T - 1), runner.bfs_to_pol_idx]
            q_errs.append(float((q_pol - q_ref).pow(2).mean().item()))
            if info["pelvis_z"] < FALL_PELVIS_Z_THRESH:
                break

        ok = min_pz >= FALL_PELVIS_Z_THRESH
        survived += int(ok)
        final_errs.append(last_goal_xy)
        j_rms = float(np.sqrt(np.mean(q_errs))) if q_errs else float("nan")
        joint_rms_list.append(j_rms)
        per_clip.append(
            {
                "clip": runner.clip.clip_name,
                "survived": ok,
                "min_pelvis_z": round(min_pz, 4),
                "final_obj_err_xy_m": round(last_goal_xy, 4),
                "joint_err_rms_rad": round(j_rms, 4),
            }
        )

    summary: dict[str, Any] = {
        "n_clips": len(indices),
        "survival_rate": survived / float(max(1, len(indices))),
        "survived": survived,
        "median_final_obj_err_xy_m": _nanmedian(final_errs),
        "median_joint_err_rms_rad": _nanmedian(joint_rms_list),
    }

    if compare_isaac_json is not None and compare_isaac_json.is_file():
        isaac_data = json.loads(compare_isaac_json.read_text(encoding="utf-8"))
        raw_surv = isaac_data.get("survival_rate", isaac_data.get("summary", {}).get("survival_rate"))
        if isinstance(raw_surv, (int, float)):
            isaac_surv = float(raw_surv)
            gap_pct = (isaac_surv - summary["survival_rate"]) * 100.0
            summary["isaac_survival_rate"] = isaac_surv
            summary["survival_gap_pct"] = gap_pct
            summary["sim2sim_gap_alert"] = abs(gap_pct) > 15.0
        else:
            summary["isaac_survival_rate"] = None
        isaac_j_rms = isaac_data.get("summary", {}).get("joint_err_rms_all", {})
        if isinstance(isaac_j_rms, dict) and "median" in isaac_j_rms:
            surv_j_rms = [r["joint_err_rms_rad"] for r in per_clip if r["survived"]]
            mj_surv_j_med = _nanmedian(surv_j_rms)
            summary["isaac_joint_err_rms_rad"] = float(isaac_j_rms["median"])
            summary["survived_joint_err_rms_rad"] = mj_surv_j_med
            summary["joint_err_rms_gap_rad"] = mj_surv_j_med - float(isaac_j_rms["median"])

    return {"summary": summary, "per_clip": per_clip}


def _run_single_autonomous_episode(
    runner: MuJoCoSim2SimRunner,
    max_steps: int,
    seed: int,
    custom_obj_pos: tuple[float, float, float] | None = None,
    custom_obj_quat: tuple[float, float, float, float] | None = None,
    custom_target_pos: tuple[float, float, float] | None = None,
    custom_target_quat: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    runner.reset(
        custom_obj_pos=custom_obj_pos,
        custom_obj_quat=custom_obj_quat,
        custom_target_pos=custom_target_pos,
        custom_target_quat=custom_target_quat,
        seed=seed,
    )
    interval = runner.generator_call_interval
    min_pz = 999.0
    boundary_jumps: list[float] = []
    inner_jumps: list[float] = []
    carry_pitch_rates: list[float] = []
    post_qvels: list[float] = []
    qvels_tail: list[float] = []

    if runner.target_mocap_id >= 0:
        goal_xyz = np.asarray(runner.mj_data.mocap_pos[runner.target_mocap_id], dtype=np.float64)
    elif custom_target_pos is not None:
        goal_xyz = np.asarray(custom_target_pos, dtype=np.float64)
    else:
        goal_xyz = np.array([DEFAULT_OBLIQUE_TARGET_POS[0], DEFAULT_OBLIQUE_TARGET_POS[1], runner.rest_obj_z], dtype=np.float64)
    stage_trk = CarryStageTracker(
        rest_obj_z=runner.rest_obj_z,
        goal_xy=goal_xyz[:2],
        goal_z=float(goal_xyz[2]),
        fall_pelvis_z=FALL_PELVIS_Z_THRESH,
    )
    o_adr, ov_adr = runner.obj_qpos_adr, runner.obj_dof_adr

    info: dict[str, float] = {}
    fell = False
    for s in range(max_steps):
        was_latched = runner.is_latched
        was_escapes = runner.deadlock_escapes
        info = runner.step()
        min_pz = min(min_pz, info["pelvis_z"])
        stage_trk.update(
            pelvis_z=info["pelvis_z"],
            pelvis_tilt_deg=info["pelvis_tilt_deg"],
            obj_pos=runner.mj_data.qpos[o_adr : o_adr + 3],
            obj_quat_wxyz=runner.mj_data.qpos[o_adr + 3 : o_adr + 7],
            obj_lin_vel=runner.mj_data.qvel[ov_adr : ov_adr + 3],
        )
        if info["pelvis_z"] < FALL_PELVIS_Z_THRESH:
            fell = True
            break

        # P1: collect boundary vs inner joint command jump (exclude latch / deadlock reset frames)
        if s > 0 and (not was_latched) and (runner.deadlock_escapes == was_escapes):
            is_bound = info.get("is_block_boundary", float((s % interval) == 0)) > 0.5
            if is_bound:
                boundary_jumps.append(info["cmd_jump_rad"])
            else:
                inner_jumps.append(info["cmd_jump_rad"])

        # P5: torso pitch angular velocity while carrying box before final settle
        if info["has_lifted_box"] > 0.5 and runner.first_settle_step < 0:
            carry_pitch_rates.append(info["pitch_rate_rads"])

        # P3: post-settle joint velocity norm (>= 1.0s after first settle)
        if runner.first_settle_step >= 0 and (s + 1) >= (runner.first_settle_step + 50):
            post_qvels.append(info["qvel_norm"])
        if s >= max_steps - 50:
            qvels_tail.append(info["qvel_norm"])

    # Pre-latch placement error (P2 evaluation isolation)
    pre_latch_err = float(runner.placement_err_xy_at_settle)
    if not np.isfinite(pre_latch_err) and runner.has_lifted_box and info.get("obj_z", 99.0) < runner.rest_obj_z + 0.05:
        pre_latch_err = float(info.get("goal_dist_xy_m", float("nan")))

    post_qvel_med = _nanmedian(post_qvels) if post_qvels else float("nan")
    stage_info = stage_trk.finalize()
    end_upright_ok = bool(stage_info["end_upright_ok"])
    no_fall = (not fell) and end_upright_ok
    deadlocked = no_fall and (not runner.has_lifted_box) and (runner.deadlock_escapes > 0 or _nanmedian(qvels_tail) < 0.35)

    return {
        "fell": fell,
        "no_fall": no_fall,
        "min_pelvis_z": min_pz,
        "has_lifted_box": bool(runner.has_lifted_box),
        "has_settled": bool(runner.first_settle_step >= 0),
        "is_latched": bool(runner.is_latched),
        "deadlocked": bool(deadlocked),
        "deadlock_escapes": int(runner.deadlock_escapes),
        "boundary_jump_mean_rad": _nanmean(boundary_jumps),
        "inner_jump_mean_rad": _nanmean(inner_jumps),
        "pre_latch_xy_err_m": pre_latch_err,
        "final_xy_err_m": float(info.get("goal_dist_xy_m", float("nan"))),
        "post_qvel_med_rads": post_qvel_med,
        "carry_pitch_rms_rads": float(np.sqrt(np.mean(np.square(carry_pitch_rates)))) if carry_pitch_rates else float("nan"),
        **stage_info,
    }


def _aggregate_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(episodes))
    non_fall = [e for e in episodes if bool(e.get("no_fall", not e["fell"]))]
    b_jump = _nanmean([e["boundary_jump_mean_rad"] for e in non_fall])
    i_jump = _nanmean([e["inner_jump_mean_rad"] for e in non_fall])
    ratio = (b_jump / i_jump) if (np.isfinite(b_jump) and np.isfinite(i_jump) and i_jump > 1e-6) else float("nan")
    stage_summary = summarize_stage_failures(episodes)
    return {
        "n_runs": float(len(episodes)),
        "no_fall_rate": len(non_fall) / float(n),
        "full_success_rate": float(stage_summary["stage_release_pass_rate"]),
        "lift_rate": sum(int(e["has_lifted_box"]) for e in episodes) / float(n),
        "settle_rate": sum(int(e.get("has_settled", False)) for e in episodes) / float(n),
        "latch_rate": sum(int(e["is_latched"]) for e in episodes) / float(n),
        "p1_boundary_jump_rad": b_jump,
        "p1_inner_jump_rad": i_jump,
        "p1_boundary_inner_ratio": ratio,
        "p2_pre_latch_xy_err_med_m": _nanmedian([e["pre_latch_xy_err_m"] for e in non_fall]),
        "p3_post_qvel_med_rads": _nanmedian([e["post_qvel_med_rads"] for e in non_fall]),
        "p3_deadlock_rate": sum(int(e["deadlocked"]) for e in episodes) / float(n),
        "p5_carry_pitch_rms_rads": _nanmedian([e["carry_pitch_rms_rads"] for e in non_fall]),
        **stage_summary,
    }


def run_clips_benchmark(
    tracker_ckpt: Path,
    generator_ckpt: Path,
    motion_folder: Path,
    device: str,
    seeds: list[int],
    n_clips: int,
    max_steps: int,
    runner_kwargs: dict[str, Any],
) -> dict[str, Any]:
    indices = _select_clip_indices(motion_folder, n_clips)
    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        tracker_ckpt=tracker_ckpt,
        mode="autonomous",
        generator_ckpt=generator_ckpt,
        motion_folder=motion_folder,
        motion_index=indices[0],
        device=device,
        **runner_kwargs,
    )
    rows: list[dict[str, Any]] = []
    for idx in indices:
        runner.clip = load_single_motion_clip(motion_folder, motion_index=idx, device=runner.device)
        for seed in seeds:
            ep = _run_single_autonomous_episode(runner, max_steps=max_steps, seed=seed)
            ep["clip_index"] = idx
            ep["clip_name"] = runner.clip.clip_name
            ep["seed"] = seed
            rows.append(ep)
    return {"summary": _aggregate_episodes(rows), "episodes": rows}


def run_oblique_benchmark(
    tracker_ckpt: Path,
    generator_ckpt: Path,
    motion_folder: Path,
    device: str,
    seeds: list[int],
    angles_deg: list[int],
    dist_m: float,
    max_steps: int,
    runner_kwargs: dict[str, Any],
) -> dict[str, Any]:
    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        tracker_ckpt=tracker_ckpt,
        mode="autonomous",
        generator_ckpt=generator_ckpt,
        motion_folder=motion_folder,
        motion_index=0,
        device=device,
        **runner_kwargs,
    )
    rest_z = runner.rest_obj_z
    obj_pos = (float(dist_m), 0.0, rest_z)
    tgt_pos = (DEFAULT_OBLIQUE_TARGET_POS[0], DEFAULT_OBLIQUE_TARGET_POS[1], rest_z)
    rows: list[dict[str, Any]] = []
    per_angle: dict[str, dict[str, float]] = {}

    for yaw_deg in angles_deg:
        angle_rows: list[dict[str, Any]] = []
        obj_quat = _yaw_deg_to_wxyz(yaw_deg)
        for seed in seeds:
            ep = _run_single_autonomous_episode(
                runner,
                max_steps=max_steps,
                seed=seed,
                custom_obj_pos=obj_pos,
                custom_obj_quat=obj_quat,
                custom_target_pos=tgt_pos,
                custom_target_quat=(1.0, 0.0, 0.0, 0.0),
            )
            ep["yaw_deg"] = yaw_deg
            ep["seed"] = seed
            rows.append(ep)
            angle_rows.append(ep)
        agg = _aggregate_episodes(angle_rows)
        per_angle[str(yaw_deg)] = agg

    return {"summary": _aggregate_episodes(rows), "per_angle": per_angle, "episodes": rows}


def _print_summary(title: str, s: dict[str, float]) -> None:
    print(f"\n=== {title} ===")
    for k, v in s.items():
        if isinstance(v, float):
            print(f"  {k:28s}: {v:.4f}")
        else:
            print(f"  {k:28s}: {v}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=["replay", "clips", "oblique", "ablation", "all"], default="ablation")
    ap.add_argument(
        "--tracker_ckpt",
        type=str,
        default="outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/tracker.pt",
    )
    ap.add_argument(
        "--generator_ckpt",
        type=str,
        default="outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/generator.ckpt",
    )
    ap.add_argument("--motion_folder", type=str, default="data/OmniCarryBox")
    ap.add_argument("--replay_motion_folder", type=str, default=None, help="Optional separate motion folder (e.g. `rl_dataset`) for `--suite replay/all`.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n_clips", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument("--oblique_dist", type=float, default=DEFAULT_OBLIQUE_DIST_M)
    ap.add_argument("--action_delay_steps", type=int, default=0, help="Simulated control delay in 50Hz steps (e.g. 1 = 20ms).")
    ap.add_argument("--action_ema_alpha", type=float, default=1.0, help="Deployment EMA smoothing factor in (0, 1] (1.0 disables).")
    ap.add_argument("--substep_interp", action="store_true", help="Linearly interpolate PD target across 500Hz substeps.")
    ap.add_argument("--obj_mass_kg", type=float, default=None, help="Optional object mass override (kg) for stress testing (e.g. 0.3 or 1.2).")
    ap.add_argument("--obj_pos_noise_std", type=float, default=0.0, help="Optional Gaussian noise std (m) on observed `obj_pos_b`.")
    ap.add_argument("--obj_ori_noise_deg", type=float, default=0.0, help="Optional Gaussian angle noise std (deg) on observed `obj_ori_b`.")
    ap.add_argument("--imu_ang_vel_noise_std", type=float, default=0.0, help="Optional Gaussian noise std (rad/s) on observed IMU angular velocity.")
    ap.add_argument("--quick", action="store_true", help="Fast smoke subset (4 clips x 2 seeds, 3 angles).")
    ap.add_argument("--compare_isaac_json", type=str, default=None, help="Optional Isaac replay JSON for Sim-to-Sim gap check.")
    ap.add_argument("--out_json", type=str, default=None, help="Optional path to save JSON benchmark report.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tracker_ckpt = (_FUSION_ROOT / args.tracker_ckpt).resolve() if not Path(args.tracker_ckpt).is_absolute() else Path(args.tracker_ckpt)
    generator_ckpt = (_FUSION_ROOT / args.generator_ckpt).resolve() if not Path(args.generator_ckpt).is_absolute() else Path(args.generator_ckpt)
    motion_folder = (_FUSION_ROOT / args.motion_folder).resolve() if not Path(args.motion_folder).is_absolute() else Path(args.motion_folder)
    replay_folder = (
        ((_FUSION_ROOT / args.replay_motion_folder).resolve() if not Path(args.replay_motion_folder).is_absolute() else Path(args.replay_motion_folder))
        if args.replay_motion_folder
        else motion_folder
    )

    seeds = args.seeds if args.seeds is not None else ([0, 1] if args.quick else DEFAULT_SEEDS)
    n_clips = min(args.n_clips, 4) if args.quick else args.n_clips
    angles = [0, 45, 90] if args.quick else DEFAULT_OBLIQUE_ANGLES_DEG

    report: dict[str, Any] = {
        "suite": args.suite,
        "tracker_ckpt": str(tracker_ckpt),
        "generator_ckpt": str(generator_ckpt),
        "motion_folder": str(motion_folder),
        "replay_motion_folder": str(replay_folder),
        "seeds": seeds,
    }

    if args.suite in ("replay", "all"):
        rep = run_replay_benchmark(
            tracker_ckpt=tracker_ckpt,
            motion_folder=replay_folder,
            device=args.device,
            max_clips=20 if args.quick else None,
            compare_isaac_json=Path(args.compare_isaac_json) if args.compare_isaac_json else None,
        )
        report["replay"] = rep
        _print_summary("Replay Baseline (500Hz MuJoCo)", rep["summary"])

    if args.suite in ("clips", "all"):
        res = run_clips_benchmark(
            tracker_ckpt=tracker_ckpt,
            generator_ckpt=generator_ckpt,
            motion_folder=motion_folder,
            device=args.device,
            seeds=seeds,
            n_clips=n_clips,
            max_steps=args.max_steps,
            runner_kwargs={
                "cmd_lag_steps": 5,
                "crossfade_steps": 4,
                "enable_settle_latch": True,
                "enable_deadlock_escape": True,
                "action_delay_steps": args.action_delay_steps,
                "action_ema_alpha": args.action_ema_alpha,
                "substep_interp": args.substep_interp,
                "obj_mass_kg": args.obj_mass_kg,
                "obj_pos_noise_std": args.obj_pos_noise_std,
                "obj_ori_noise_deg": args.obj_ori_noise_deg,
                "imu_ang_vel_noise_std": args.imu_ang_vel_noise_std,
            },
        )
        report["clips"] = res
        _print_summary(f"Closed-Loop Clips ({n_clips} clips x {len(seeds)} seeds)", res["summary"])

    if args.suite in ("oblique", "all"):
        res_ob = run_oblique_benchmark(
            tracker_ckpt=tracker_ckpt,
            generator_ckpt=generator_ckpt,
            motion_folder=motion_folder,
            device=args.device,
            seeds=seeds,
            angles_deg=angles,
            dist_m=args.oblique_dist,
            max_steps=args.max_steps,
            runner_kwargs={
                "cmd_lag_steps": 5,
                "crossfade_steps": 4,
                "enable_settle_latch": True,
                "enable_deadlock_escape": True,
                "action_delay_steps": args.action_delay_steps,
                "action_ema_alpha": args.action_ema_alpha,
                "substep_interp": args.substep_interp,
                "obj_mass_kg": args.obj_mass_kg,
                "obj_pos_noise_std": args.obj_pos_noise_std,
                "obj_ori_noise_deg": args.obj_ori_noise_deg,
                "imu_ang_vel_noise_std": args.imu_ang_vel_noise_std,
            },
        )
        report["oblique"] = res_ob
        _print_summary(f"Oblique Grasp (d={args.oblique_dist:.2f}m, {len(angles)} angles x {len(seeds)} seeds)", res_ob["summary"])
        for ang, agg in res_ob["per_angle"].items():
            print(f"    yaw={ang:>3s} deg | lift_rate={agg['lift_rate']:.2f} | no_fall={agg['no_fall_rate']:.2f}")

    if args.suite == "ablation":
        configs = [
            (
                "Baseline_t-1",
                {
                    "cmd_lag_steps": 1,
                    "crossfade_steps": 0,
                    "enable_settle_latch": False,
                    "enable_deadlock_escape": False,
                },
            ),
            (
                "Phase0_t-5",
                {
                    "cmd_lag_steps": 5,
                    "crossfade_steps": 0,
                    "enable_settle_latch": False,
                    "enable_deadlock_escape": False,
                },
            ),
            (
                "PhaseI_t-5_CrossFade_Latch",
                {
                    "cmd_lag_steps": 5,
                    "crossfade_steps": 4,
                    "enable_settle_latch": True,
                    "enable_deadlock_escape": True,
                },
            ),
        ]
        ablation_out: dict[str, Any] = {}
        for label, kw in configs:
            res_c = run_clips_benchmark(
                tracker_ckpt=tracker_ckpt,
                generator_ckpt=generator_ckpt,
                motion_folder=motion_folder,
                device=args.device,
                seeds=seeds,
                n_clips=n_clips,
                max_steps=args.max_steps,
                runner_kwargs=kw,
            )
            ablation_out[label] = res_c
            _print_summary(f"Ablation [{label}]", res_c["summary"])
        report["ablation"] = ablation_out

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[Benchmark] Saved report -> {out_p}")

    print(f"\n[Benchmark] Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
