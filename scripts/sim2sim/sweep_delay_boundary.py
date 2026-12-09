"""Multi-seed MuJoCo Sim-to-Sim delay boundary sweep & fall-phase diagnostics.

Focuses on free-start (`walk_guide`) CarryBox without stacking `substep_interp`
onto discrete `action_delay_steps`, while optionally comparing stacked configs
and sensor noise so real-robot latency margins and failure phases are clear.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner  # noqa: E402


FALL_PELVIS_Z_THRESH: float = 0.45


def _build_profiles(pure_delay_only: bool) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = [
        {"name": "d0_0ms", "approx_delay_ms": 0, "action_delay_steps": 0, "substep_interp": False},
        {"name": "d1_20ms", "approx_delay_ms": 20, "action_delay_steps": 1, "substep_interp": False},
        {"name": "d2_40ms", "approx_delay_ms": 40, "action_delay_steps": 2, "substep_interp": False},
    ]
    if not pure_delay_only:
        profiles = [
            {"name": "d0_0ms", "approx_delay_ms": 0, "action_delay_steps": 0, "substep_interp": False},
            {"name": "d0_interp_10ms", "approx_delay_ms": 10, "action_delay_steps": 0, "substep_interp": True},
            {"name": "d1_20ms", "approx_delay_ms": 20, "action_delay_steps": 1, "substep_interp": False},
            {
                "name": "d1_20ms_noise",
                "approx_delay_ms": 20,
                "action_delay_steps": 1,
                "substep_interp": False,
                "obj_pos_noise_std": 0.015,
                "obj_ori_noise_deg": 2.5,
                "imu_ang_vel_noise_std": 0.05,
            },
            {"name": "d1_interp_30ms", "approx_delay_ms": 30, "action_delay_steps": 1, "substep_interp": True},
            {"name": "d2_40ms", "approx_delay_ms": 40, "action_delay_steps": 2, "substep_interp": False},
        ]
    return profiles


def _tilt_from_proj_grav(gx: float, gy: float, gz: float) -> tuple[float, float, float]:
    """Return (total_tilt_deg, forward_pitch_deg, right_roll_deg) from gravity in pelvis frame.

    Body frame is ROS/IsaacLab FLU (+x forward, +y left, +z up); world gravity is (0, 0, -1).
    When upright, `proj_grav = (0, 0, -1)`. Pitching forward dips +x toward gravity, so `gx > 0`.
    Rolling right dips -y toward gravity, so `gy < 0`.
    Uses `atan2` against orthogonal norm to avoid gimbal blow-up when deep bending drives `-gz -> 0`.
    """
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -gz))))
    fwd_pitch = math.degrees(math.atan2(gx, max(1e-6, -gz)))
    right_roll = math.degrees(math.asin(max(-1.0, min(1.0, -gy))))
    return tilt, fwd_pitch, right_roll


def _classify_fall_dir(fwd_pitch: float, right_roll: float) -> str:
    if abs(fwd_pitch) >= abs(right_roll):
        return "forward" if fwd_pitch > 0 else "backward"
    return "right" if right_roll > 0 else "left"


def _classify_fall_phase(
    step: int,
    ever_contact_cmd: bool,
    min_box_dist_xy: float,
    has_lifted: bool,
    has_settled: bool,
    is_latched: bool,
) -> str:
    if step <= 45:
        return "start_push"
    if not has_lifted:
        if ever_contact_cmd or min_box_dist_xy < 0.65:
            return "pickup"
        return "approach"
    if not has_settled:
        return "carry"
    return "post_place_latched" if is_latched else "post_place_unlatched"


def _run_one_episode(
    runner: MuJoCoSim2SimRunner,
    obj_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    st0 = runner.reset(
        custom_obj_pos=obj_pos,
        custom_target_pos=target_pos,
        seed=seed,
    )
    q0_pol = st0["q"][0].detach().cpu().numpy()
    cmd0 = runner.current_cmd_36[0].detach().cpu().numpy()
    t0_qref_jump_l2 = float(np.linalg.norm(cmd0[:29] - q0_pol))
    t0_qref_jump_max = float(np.max(np.abs(cmd0[:29] - q0_pol)))
    t0_vref_xy = [round(float(cmd0[29]), 3), round(float(cmd0[30]), 3)]

    p_adr = runner.pelvis_qpos_adr
    o_adr = runner.obj_qpos_adr

    min_pz = float(st0["root_pos_w"][0, 2].item())
    max_obj_z = float(st0["obj_pos_w"][0, 2].item())
    min_box_dist_xy = float(np.linalg.norm(runner.mj_data.qpos[o_adr : o_adr + 2] - runner.mj_data.qpos[p_adr : p_adr + 2]))
    ever_contact_cmd = bool(cmd0[35] >= 0.5)
    ever_released_after_lift = False
    max_cmd_jump = 0.0
    max_qvel = 0.0
    early_min_pz_15 = min_pz
    max_fwd_pitch_deg = 0.0
    max_abs_roll_deg = 0.0

    fell = False
    fall_info: dict[str, Any] = {}
    info: dict[str, float] = {}
    post_qvels: list[float] = []
    tail_pz: list[float] = []
    tail_tilt: list[float] = []

    for step in range(1, max_steps + 1):
        info = runner.step()
        pz = float(info["pelvis_z"])
        oz = float(info["obj_z"])
        min_pz = min(min_pz, pz)
        max_obj_z = max(max_obj_z, oz)
        tail_pz.append(pz)
        if len(tail_pz) > 10:
            tail_pz.pop(0)
        if step <= 15:
            early_min_pz_15 = min(early_min_pz_15, pz)
        max_cmd_jump = max(max_cmd_jump, float(info["cmd_jump_rad"]))
        max_qvel = max(max_qvel, float(info["qvel_norm"]))

        box_dist_xy = float(
            np.linalg.norm(runner.mj_data.qpos[o_adr : o_adr + 2] - runner.mj_data.qpos[p_adr : p_adr + 2])
        )
        min_box_dist_xy = min(min_box_dist_xy, box_dist_xy)
        c_cmd = float(info["contact_cmd"])
        if c_cmd >= 0.5:
            ever_contact_cmd = True
        if runner.has_lifted_box and c_cmd < 0.25:
            ever_released_after_lift = True
        if runner.first_settle_step >= 0:
            post_qvels.append(float(info["qvel_norm"]))

        grav = runner.history.project_gravity[0, -1].detach().cpu().numpy()
        tilt_deg, fwd_pitch_deg, right_roll_deg = _tilt_from_proj_grav(float(grav[0]), float(grav[1]), float(grav[2]))
        tail_tilt.append(tilt_deg)
        if len(tail_tilt) > 10:
            tail_tilt.pop(0)
        if pz >= FALL_PELVIS_Z_THRESH:
            max_fwd_pitch_deg = max(max_fwd_pitch_deg, fwd_pitch_deg)
            max_abs_roll_deg = max(max_abs_roll_deg, abs(right_roll_deg))

        if pz < FALL_PELVIS_Z_THRESH:
            has_settled_like = (runner.first_settle_step >= 0) or (
                runner.has_lifted_box and ever_released_after_lift and oz < runner.rest_obj_z + 0.05
            )
            phase = _classify_fall_phase(
                step=step,
                ever_contact_cmd=ever_contact_cmd,
                min_box_dist_xy=min_box_dist_xy,
                has_lifted=bool(runner.has_lifted_box),
                has_settled=has_settled_like,
                is_latched=bool(runner.is_latched),
            )
            fell = True
            fall_info = {
                "fall_step": step,
                "fall_time_s": round(step * runner.control_dt, 2),
                "fall_phase": phase,
                "fall_dir": _classify_fall_dir(fwd_pitch_deg, right_roll_deg),
                "fall_pelvis_z": round(pz, 3),
                "fall_tilt_deg": round(tilt_deg, 1),
                "fall_fwd_pitch_deg": round(fwd_pitch_deg, 1),
                "fall_right_roll_deg": round(right_roll_deg, 1),
                "fall_obj_z": round(oz, 3),
                "fall_box_dist_xy": round(box_dist_xy, 3),
                "fall_goal_dist_xy": round(float(info["goal_dist_xy_m"]), 3),
                "fall_contact_cmd": round(c_cmd, 3),
                "fall_is_latched": bool(runner.is_latched),
                "fall_first_settle_step": int(runner.first_settle_step),
                "fall_latch_step": int(runner.latch_step),
                "fall_released_after_lift": bool(ever_released_after_lift),
            }
            break

    end_pz = tail_pz[-1] if tail_pz else min_pz
    end_tilt = tail_tilt[-1] if tail_tilt else 90.0
    end_upright_ok = (
        (not fell)
        and (len(tail_pz) > 0)
        and (end_pz >= 0.58)
        and (min(tail_pz) >= 0.52)
        and (end_tilt <= 25.0)
        and (max(tail_tilt) <= 32.0)
    )
    return {
        "seed": int(seed),
        "fell": fell,
        "end_upright_ok": bool(end_upright_ok),
        "end_pelvis_z": round(end_pz, 3),
        "end_tilt_deg": round(end_tilt, 1),
        "has_lifted": bool(runner.has_lifted_box),
        "has_settled": bool(runner.first_settle_step >= 0),
        "is_latched": bool(runner.is_latched),
        "first_settle_step": int(runner.first_settle_step),
        "latch_step": int(runner.latch_step),
        "pre_latch_xy_err_m": None
        if not np.isfinite(runner.placement_err_xy_at_settle)
        else round(float(runner.placement_err_xy_at_settle), 4),
        "final_goal_xy_m": round(float(info.get("goal_dist_xy_m", float("nan"))), 4),
        "min_pelvis_z": round(min_pz, 3),
        "early_min_pz_15": round(early_min_pz_15, 3),
        "max_fwd_pitch_deg": round(max_fwd_pitch_deg, 1),
        "max_abs_roll_deg": round(max_abs_roll_deg, 1),
        "max_obj_z": round(max_obj_z, 3),
        "min_box_dist_xy": round(min_box_dist_xy, 3),
        "t0_qref_jump_l2": round(t0_qref_jump_l2, 3),
        "t0_qref_jump_max": round(t0_qref_jump_max, 3),
        "t0_vref_xy": t0_vref_xy,
        "max_cmd_jump_rad": round(max_cmd_jump, 3),
        "max_qvel": round(max_qvel, 2),
        "post_qvel_med": None if not post_qvels else round(float(np.median(post_qvels)), 3),
        **fall_info,
    }


def _summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(episodes))
    phases = Counter(e["fall_phase"] for e in episodes if e["fell"])
    dirs = Counter(e["fall_dir"] for e in episodes if e["fell"])
    errs = [e["pre_latch_xy_err_m"] for e in episodes if e["pre_latch_xy_err_m"] is not None]
    return {
        "n_runs": len(episodes),
        "no_fall_rate": round(sum((not e["fell"]) and bool(e.get("end_upright_ok", True)) for e in episodes) / n, 4),
        "end_upright_rate": round(sum(bool(e.get("end_upright_ok", not e["fell"])) for e in episodes) / n, 4),
        "lift_rate": round(sum(e["has_lifted"] for e in episodes) / n, 4),
        "settle_rate": round(sum(e["has_settled"] for e in episodes) / n, 4),
        "latch_rate": round(sum(e["is_latched"] for e in episodes) / n, 4),
        "pre_latch_xy_err_med_m": None if not errs else round(float(np.median(errs)), 4),
        "max_fwd_pitch_med_deg": round(float(np.median([e["max_fwd_pitch_deg"] for e in episodes])), 1),
        "t0_qref_jump_l2_med": round(float(np.median([e["t0_qref_jump_l2"] for e in episodes])), 3),
        "fall_phases": dict(phases),
        "fall_dirs": dict(dirs),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tracker_ckpt",
        type=str,
        default="sim2real/releases/sim2real_v1_rubber_hand/tracker_stand_v2.pt",
    )
    ap.add_argument(
        "--generator_ckpt",
        type=str,
        default="sim2real/releases/sim2real_v1_rubber_hand/generator_54d_v2.ckpt",
    )
    ap.add_argument("--obj_pos", type=float, nargs=3, default=[1.15, 0.0, 0.17], metavar=("X", "Y", "Z"))
    ap.add_argument("--target_pos", type=float, nargs=3, default=[1.85, 0.0, 0.17], metavar=("X", "Y", "Z"))
    ap.add_argument("--init_cmd_mode", type=str, choices=["auto", "walk_guide", "zero_stand"], default="walk_guide")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--max_steps", type=int, default=500, help="Max 50Hz steps per episode (500 = 10s).")
    ap.add_argument("--pure_delay_only", action="store_true", help="Only test action_delay_steps in {0, 1, 2} with substep_interp=False.")
    ap.add_argument("--obj_mass_kg", type=float, default=None, help="Optional box mass override (kg).")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_json", type=str, default="sim2real/logs/delay_boundary_sweep.json")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    t_start = time.perf_counter()
    tracker_ckpt = (_FUSION_ROOT / args.tracker_ckpt).resolve()
    generator_ckpt = (_FUSION_ROOT / args.generator_ckpt).resolve()
    obj_pos = (float(args.obj_pos[0]), float(args.obj_pos[1]), float(args.obj_pos[2]))
    target_pos = (float(args.target_pos[0]), float(args.target_pos[1]), float(args.target_pos[2]))
    profiles = _build_profiles(args.pure_delay_only)

    print(
        f"[Sweep] init_cmd_mode={args.init_cmd_mode} | obj={obj_pos} -> target={target_pos} | seeds={args.seeds} | max_steps={args.max_steps}",
        flush=True,
    )
    print("-" * 106, flush=True)
    print(f"{'Profile':<16} {'Delay':>6} {'NoFall':>8} {'Lift':>8} {'Settle':>8} {'Latch':>8} {'ErrMed':>8}  FallPhases", flush=True)
    print("-" * 106, flush=True)

    results: dict[str, Any] = {
        "config": {
            "tracker_ckpt": str(tracker_ckpt),
            "generator_ckpt": str(generator_ckpt),
            "obj_pos": list(obj_pos),
            "target_pos": list(target_pos),
            "init_cmd_mode": args.init_cmd_mode,
            "seeds": [int(s) for s in args.seeds],
            "max_steps": int(args.max_steps),
            "obj_mass_kg": args.obj_mass_kg,
        },
        "profiles": {},
    }

    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        tracker_ckpt=tracker_ckpt,
        mode="autonomous",
        generator_ckpt=generator_ckpt,
        init_cmd_mode=args.init_cmd_mode,
        cmd_lag_steps=5,
        crossfade_steps=4,
        enable_settle_latch=True,
        enable_deadlock_escape=True,
        obj_mass_kg=args.obj_mass_kg,
        device=args.device,
    )

    for prof in profiles:
        runner.action_delay_steps = int(prof["action_delay_steps"])
        runner.substep_interp = bool(prof["substep_interp"])
        runner.obj_pos_noise_std = float(prof.get("obj_pos_noise_std", 0.0))
        runner.obj_ori_noise_deg = float(prof.get("obj_ori_noise_deg", 0.0))
        runner.imu_ang_vel_noise_std = float(prof.get("imu_ang_vel_noise_std", 0.0))
        episodes = [
            _run_one_episode(runner, obj_pos=obj_pos, target_pos=target_pos, seed=s, max_steps=args.max_steps)
            for s in args.seeds
        ]
        summary = _summarize(episodes)
        results["profiles"][prof["name"]] = {"spec": prof, "summary": summary, "episodes": episodes}

        err_str = "-" if summary["pre_latch_xy_err_med_m"] is None else f"{summary['pre_latch_xy_err_med_m']:.3f}m"
        phases_str = ", ".join(f"{k}:{v}" for k, v in sorted(summary["fall_phases"].items())) or "none"
        print(
            f"{prof['name']:<16} {prof['approx_delay_ms']:>4d}ms "
            f"{summary['no_fall_rate']*100:>6.1f}% {summary['lift_rate']*100:>7.1f}% "
            f"{summary['settle_rate']*100:>7.1f}% {summary['latch_rate']*100:>7.1f}% "
            f"{err_str:>8}  {phases_str}",
            flush=True,
        )

    out_path = (_FUSION_ROOT / args.out_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("-" * 106, flush=True)
    print(f"[Sweep] Done in {time.perf_counter() - t_start:.1f}s | Report saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
