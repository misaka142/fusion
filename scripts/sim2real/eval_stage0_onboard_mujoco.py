"""Stage-0 Pre-Hardware Gate Benchmark: Virtual D435i Pure-Depth + Blind-FK + Async Delay in 500Hz MuJoCo.

Executes the mandatory Stage-0 gate defined in `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0, Section 8 Phase 2):
- Renders real `424x240` (`88.2°x58°`) depth images from `<camera name='d435_depth'/>` on `torso_link`
  (including real robot bilateral arm occlusion during stooping & carrying, with ghost `target_vis` hidden).
- Feeds raw depth through onboard `G1NumpyKinematics` (500Hz gravity alignment + support-leg floor height)
  -> `DepthBoxEstimator` (top-face rectangle + side L-shape fallback)
  -> `BoxPoseFusionFSM` (`VISION_TRACK` <-> `<0.36m BLIND_FK_LOCK` <-> `RELEASE_HOLD` ground snapshot).
- Simultaneously injects full onboard hardware timing perturbations:
  - `action_delay_steps = 1` (`20 ms` actuator/DDS delay)
  - `cam_delay_steps = 2` (`40 ms` camera pipeline latency)
  - `cam_zoh_period = 2` (`25 Hz` camera update rate)
  - `gen_async_delay_steps = 3` (`60 ms` asynchronous Diffusion Generator latency with `Δk=3` phase alignment)
  - `lio_zoh_period = 5` (`10 Hz` `FAST-LIO2` odometry target projection)
- Also verifies `1.00 kg` heavy-box carry and in-loop `TRACKER_SAFE_STAND` abort during deep stooping!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner  # noqa: E402


def run_stage0_gate(
    tracker_ckpt: str | Path,
    generator_ckpt: str | Path,
    motion_folder: str | Path,
    *,
    device: str = "cuda",
    max_steps: int = 750,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        tracker_ckpt=tracker_ckpt,
        mode="autonomous",
        generator_ckpt=generator_ckpt,
        motion_folder=motion_folder,
        action_delay_steps=1,       # 20 ms action delay
        cam_delay_steps=2,          # 40 ms camera delay
        cam_zoh_period=2,           # 25 Hz camera ZOH
        gen_async_delay_steps=3,    # 60 ms async Generator latency + Δk=3 phase alignment
        onboard_depth_sim=True,     # Real rendered D435i depth + geometry + blind-FK + leg-FK latch
        lio_zoh_period=5,           # 10 Hz FAST-LIO2 odometry ZOH
        device=device,
        seed=42,
    )

    scenarios = [
        ("S1_onboard_straight_0.8m", (0.55, 0.0, 0.14), (1.35, 0.0, 0.14), 0.75),
        ("S2_onboard_diag_left_+0.35m", (0.55, 0.0, 0.14), (1.35, 0.35, 0.14), 0.75),
        ("S3_onboard_diag_right_-0.35m", (0.55, 0.0, 0.14), (1.35, -0.35, 0.14), 0.75),
        ("S4_onboard_offset_cross_1.2m", (0.58, -0.15, 0.14), (1.35, 0.20, 0.14), 0.75),
        ("S6_onboard_heavy_1.0kg_oblique", (0.55, 0.0, 0.14), (1.35, 0.25, 0.14), 1.00),
    ]

    orig_mass = float(runner.mj_model.body_mass[runner.obj_body_id])
    orig_inertia = runner.mj_model.body_inertia[runner.obj_body_id].copy()
    results: dict[str, Any] = {}

    try:
        for name, obj_p, tgt_p, mass_kg in scenarios:
            t0 = time.perf_counter()
            scale = float(mass_kg) / orig_mass
            runner.mj_model.body_mass[runner.obj_body_id] = float(mass_kg)
            runner.mj_model.body_inertia[runner.obj_body_id] = orig_inertia * scale

            runner.reset(
                custom_obj_pos=obj_p,
                custom_obj_quat=(1.0, 0.0, 0.0, 0.0),
                custom_target_pos=tgt_p,
                custom_target_quat=(1.0, 0.0, 0.0, 0.0),
                seed=42,
            )

            min_pelvis_z = 999.0
            state_counts: dict[str, int] = {"VISION_TRACK": 0, "BLIND_FK_LOCK": 0, "RELEASE_HOLD": 0}
            vis_errs: list[float] = []
            fk_errs: list[float] = []
            info: dict[str, Any] = {}

            for _ in range(int(max_steps)):
                info = runner.step()
                min_pelvis_z = min(min_pelvis_z, float(info["pelvis_z"]))
                fst = str(info["fusion_state"])
                state_counts[fst] = state_counts.get(fst, 0) + 1
                if fst == "VISION_TRACK":
                    vis_errs.append(float(info["vision_pos_err_m"]))
                elif fst == "BLIND_FK_LOCK":
                    fk_errs.append(float(info["vision_pos_err_m"]))
                if info["is_latched"] > 0.5 and (runner.step_count - runner.latch_step) >= 45:
                    break

            end_xy_err = float(info["goal_dist_xy_m"])
            settled_err = float(info["settled_xy_err_m"]) if np.isfinite(info["settled_xy_err_m"]) else end_xy_err
            end_pel_z = float(info["pelvis_z"])
            lifted = bool(info["has_lifted_box"] > 0.5)
            no_fall = (min_pelvis_z > 0.38) and (end_pel_z > 0.68)
            passed = bool(no_fall and lifted and (end_xy_err < 0.22) and (float(info["obj_z"]) < 0.19))

            rep = {
                "pass": passed,
                "mass_kg": mass_kg,
                "steps_run": int(runner.step_count),
                "wall_sec": round(time.perf_counter() - t0, 2),
                "lifted": lifted,
                "latched": bool(info["is_latched"] > 0.5),
                "settled_xy_err_m": round(settled_err, 4),
                "end_xy_err_m": round(end_xy_err, 4),
                "end_pelvis_z_m": round(end_pel_z, 4),
                "min_pelvis_z_m": round(min_pelvis_z, 4),
                "fusion_state_steps": state_counts,
                "median_vision_pos_err_cm": round(float(np.median(vis_errs) * 100.0), 2) if vis_errs else None,
                "median_blind_fk_err_cm": round(float(np.median(fk_errs) * 100.0), 2) if fk_errs else None,
            }
            results[name] = rep
            print(
                f"[{name}] pass={passed} | err={end_xy_err*100:.1f}cm | end_pel_z={end_pel_z:.3f}m | "
                f"states={state_counts} | vis_med={rep['median_vision_pos_err_cm']}cm | fk_med={rep['median_blind_fk_err_cm']}cm"
            )

        # Scenario 6: Deep-stoop box kick-away + `TRACKER_SAFE_STAND` in-loop balance recovery test (Review #5)
        runner.mj_model.body_mass[runner.obj_body_id] = orig_mass
        runner.mj_model.body_inertia[runner.obj_body_id] = orig_inertia.copy()
        runner.reset(
            custom_obj_pos=(0.55, 0.0, 0.14),
            custom_obj_quat=(1.0, 0.0, 0.0, 0.0),
            custom_target_pos=(1.35, 0.0, 0.14),
            custom_target_quat=(1.0, 0.0, 0.0, 0.0),
            seed=42,
        )
        aborted_at_step = -1
        stoop_pelvis_z_at_abort = 999.0
        min_pel_abort = 999.0
        info_ab: dict[str, Any] = {}
        for s in range(260):
            info_ab = runner.step()
            min_pel_abort = min(min_pel_abort, float(info_ab["pelvis_z"]))
            # Trigger abort right when robot is stooping down (`pelvis_z < 0.64m` or `contact_cmd > 0.5`) before lift!
            if aborted_at_step < 0 and (float(info_ab["pelvis_z"]) < 0.64 or float(info_ab["contact_cmd"]) > 0.5):
                aborted_at_step = s + 1
                stoop_pelvis_z_at_abort = float(info_ab["pelvis_z"])
                # Simultaneously shove the box 0.45m away and trigger in-loop `TRACKER_SAFE_STAND`!
                runner.mj_data.qpos[runner.obj_qpos_adr] += 0.45
                runner.trigger_safe_stand()
            if aborted_at_step > 0 and (s + 1 - aborted_at_step) >= 80:
                break

        abort_end_z = float(info_ab["pelvis_z"])
        abort_tilt = float(info_ab["pelvis_tilt_deg"])
        abort_pass = (aborted_at_step > 0) and (min_pel_abort > 0.45) and (abort_end_z > 0.72) and (abort_tilt < 8.0)
        results["S_abort_stoop_push_safe_stand"] = {
            "pass": abort_pass,
            "aborted_at_step": aborted_at_step,
            "pelvis_z_at_abort_m": round(stoop_pelvis_z_at_abort, 4),
            "recovered_pelvis_z_m": round(abort_end_z, 4),
            "recovered_tilt_deg": round(abort_tilt, 2),
            "min_pelvis_z_m": round(min_pel_abort, 4),
        }
        print(
            f"[S_abort_stoop_push_safe_stand] pass={abort_pass} | aborted@{aborted_at_step} "
            f"(z={stoop_pelvis_z_at_abort:.3f}m -> recovered z={abort_end_z:.3f}m, tilt={abort_tilt:.1f}deg)"
        )
    finally:
        runner.close()

    all_passed = all(bool(v["pass"]) for v in results.values())
    summary = {"all_passed": all_passed, "scenarios": results}
    if out_json is not None:
        out_p = Path(out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    rel_ckpts = _FUSION_ROOT / "outputs" / "releases" / "v6.0-carrybox-sim2real" / "ckpts"
    p = argparse.ArgumentParser(description="Stage-0 Virtual D435i Pure-Depth + Blind-FK Gate Benchmark.")
    p.add_argument("--tracker_ckpt", type=str, default=str(rel_ckpts / "tracker.pt"))
    p.add_argument("--generator_ckpt", type=str, default=str(rel_ckpts / "generator_54d_v4.ckpt"))
    p.add_argument("--motion_folder", type=str, default=str(_FUSION_ROOT / "data" / "CarryBoxUnified_Steered"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max_steps", type=int, default=750)
    p.add_argument(
        "--out_json",
        type=str,
        default=str(_FUSION_ROOT / "sim2real" / "logs" / "stage0_v6_onboard_depth_gate.json"),
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    rep = run_stage0_gate(
        args.tracker_ckpt,
        args.generator_ckpt,
        args.motion_folder,
        device=args.device,
        max_steps=args.max_steps,
        out_json=args.out_json,
    )
    print("\nSTAGE-0 GATE SUMMARY:", "ALL PASSED!" if rep["all_passed"] else "SOME FAILED — INSPECT LOG!")
