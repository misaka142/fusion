"""Six-stage causal failure localization metrics for whole-body box-carrying evaluation.

Decomposes every carry-and-place episode along its physical causal chain:
    `grasp` -> `lift` -> `carry` -> `place` -> `release` -> `none` (full success)
so benchmarks pinpoint WHERE an episode failed rather than collapsing everything into final XY error.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


CARRY_STAGES: tuple[str, ...] = ("grasp", "lift", "carry", "place", "release", "none")


def _quat_tilt_deg_wxyz(q_wxyz: np.ndarray | list[float] | tuple[float, ...]) -> float:
    """Angle in degrees between body +Z axis and world +Z axis from wxyz quaternion."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return 0.0
    w, x, y, z = q / n
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(r22)))))


class CarryStageTracker:
    """Online per-episode tracker diagnosing `first_failed_stage` across CarryBox rollouts."""

    def __init__(
        self,
        rest_obj_z: float,
        goal_xy: tuple[float, float] | np.ndarray,
        goal_z: float | None = None,
        *,
        fall_pelvis_z: float = 0.38,
        max_tilt_excess_deg: float = 35.0,
        lift_delta_z: float = 0.10,
        place_z_tol: float = 0.08,
        place_xy_tol: float = 0.20,
        max_box_tilt_deg: float = 30.0,
        max_release_speed_mps: float = 0.25,
        min_end_upright_pelvis_z: float = 0.58,
        min_tail_upright_pelvis_z: float = 0.52,
        max_end_upright_tilt_deg: float = 25.0,
        max_tail_upright_tilt_deg: float = 32.0,
        tail_window: int = 10,
    ) -> None:
        self.rest_obj_z = float(rest_obj_z)
        g_xy = np.asarray(goal_xy, dtype=np.float64).reshape(2)
        self.goal_xy = g_xy
        self.goal_z = float(rest_obj_z if goal_z is None else goal_z)

        self.fall_pelvis_z = float(fall_pelvis_z)
        self.max_tilt_excess_deg = float(max_tilt_excess_deg)
        self.lift_delta_z = float(lift_delta_z)
        self.place_z_tol = float(place_z_tol)
        self.place_xy_tol = float(place_xy_tol)
        self.max_box_tilt_deg = float(max_box_tilt_deg)
        self.max_release_speed_mps = float(max_release_speed_mps)
        self.min_end_upright_pelvis_z = float(min_end_upright_pelvis_z)
        self.min_tail_upright_pelvis_z = float(min_tail_upright_pelvis_z)
        self.max_end_upright_tilt_deg = float(max_end_upright_tilt_deg)
        self.max_tail_upright_tilt_deg = float(max_tail_upright_tilt_deg)
        self.tail_window = max(1, int(tail_window))

        self.init_obj_xy: np.ndarray | None = None
        self.reached_grasp: bool = False
        self.reached_lift: bool = False
        self.dropped_mid_carry: bool = False
        self.fell_before_lift: bool = False
        self.fell_during_carry: bool = False
        self.fell_after_place: bool = False

        self.max_obj_z: float = -1e9
        self.min_pelvis_z: float = 1e9
        self.last_pelvis_z: float = 0.0
        self.last_pelvis_tilt_deg: float | None = None
        self._recent_pelvis_z: list[float] = []
        self._recent_pelvis_tilt_deg: list[float] = []
        self.pre_lift_max_disp_xy: float = 0.0
        self.last_obj_pos = np.array([g_xy[0], g_xy[1], self.rest_obj_z], dtype=np.float64)
        self.last_box_tilt_deg: float = 0.0
        self.last_box_speed_mps: float = 0.0
        self.has_placed_near_goal: bool = False

    def update(
        self,
        *,
        pelvis_z: float,
        obj_pos: np.ndarray | list[float] | tuple[float, ...],
        obj_quat_wxyz: np.ndarray | list[float] | tuple[float, ...] | None = None,
        obj_lin_vel: np.ndarray | list[float] | tuple[float, ...] | None = None,
        hand_contact: bool | None = None,
        tilt_excess_deg: float = 0.0,
        pelvis_tilt_deg: float | None = None,
    ) -> None:
        opos = np.asarray(obj_pos, dtype=np.float64).reshape(3)
        if self.init_obj_xy is None:
            self.init_obj_xy = opos[:2].copy()

        self.last_obj_pos = opos.copy()
        oz = float(opos[2])
        pz = float(pelvis_z)
        self.max_obj_z = max(self.max_obj_z, oz)
        self.min_pelvis_z = min(self.min_pelvis_z, pz)
        self.last_pelvis_z = pz
        self._recent_pelvis_z.append(pz)
        if len(self._recent_pelvis_z) > self.tail_window:
            self._recent_pelvis_z.pop(0)
        if pelvis_tilt_deg is not None:
            pt = float(pelvis_tilt_deg)
            self.last_pelvis_tilt_deg = pt
            self._recent_pelvis_tilt_deg.append(pt)
            if len(self._recent_pelvis_tilt_deg) > self.tail_window:
                self._recent_pelvis_tilt_deg.pop(0)

        if obj_quat_wxyz is not None:
            self.last_box_tilt_deg = _quat_tilt_deg_wxyz(obj_quat_wxyz)
        if obj_lin_vel is not None:
            self.last_box_speed_mps = float(np.linalg.norm(np.asarray(obj_lin_vel, dtype=np.float64).reshape(3)))

        robot_fell_now = (pz < self.fall_pelvis_z) or (float(tilt_excess_deg) >= self.max_tilt_excess_deg)

        if hand_contact:
            self.reached_grasp = True
        elif oz >= self.rest_obj_z + 0.025:
            # Implicit grasp detected via controlled upward box displacement
            self.reached_grasp = True

        if not self.reached_lift:
            disp_xy = float(np.linalg.norm(opos[:2] - self.init_obj_xy))
            self.pre_lift_max_disp_xy = max(self.pre_lift_max_disp_xy, disp_xy)
            if oz >= self.rest_obj_z + self.lift_delta_z and not robot_fell_now:
                self.reached_grasp = True
                self.reached_lift = True
            elif robot_fell_now:
                self.fell_before_lift = True
        else:
            dist_to_goal_xy = float(np.linalg.norm(opos[:2] - self.goal_xy))
            near_surface = abs(oz - self.goal_z) <= self.place_z_tol
            if near_surface and dist_to_goal_xy <= max(0.35, self.place_xy_tol * 1.75):
                self.has_placed_near_goal = True

            if robot_fell_now:
                if self.has_placed_near_goal:
                    self.fell_after_place = True
                else:
                    self.fell_during_carry = True
            elif (not self.has_placed_near_goal) and (oz < self.rest_obj_z + 0.035) and (dist_to_goal_xy > 0.40):
                self.dropped_mid_carry = True

    def finalize(self) -> dict[str, Any]:
        end_xy_err = float(np.linalg.norm(self.last_obj_pos[:2] - self.goal_xy))
        end_z_err = abs(float(self.last_obj_pos[2]) - self.goal_z)
        max_lift_m = max(0.0, self.max_obj_z - self.rest_obj_z)
        has_frames = len(self._recent_pelvis_z) > 0
        z_upright_ok = (
            has_frames
            and (self.last_pelvis_z >= self.min_end_upright_pelvis_z)
            and (min(self._recent_pelvis_z) >= self.min_tail_upright_pelvis_z)
        )
        if self._recent_pelvis_tilt_deg and self.last_pelvis_tilt_deg is not None:
            tilt_upright_ok = (
                (self.last_pelvis_tilt_deg <= self.max_end_upright_tilt_deg)
                and (max(self._recent_pelvis_tilt_deg) <= self.max_tail_upright_tilt_deg)
            )
        else:
            tilt_upright_ok = True
        end_upright_ok = bool(z_upright_ok and tilt_upright_ok)

        # Stage-by-stage causal evaluation
        grasp_ok = self.reached_grasp and (not (self.fell_before_lift and not self.reached_grasp))
        lift_ok = grasp_ok and self.reached_lift and (not self.fell_before_lift)
        carry_ok = lift_ok and (not self.fell_during_carry) and (not self.dropped_mid_carry)
        place_ok = (
            carry_ok
            and (end_z_err <= self.place_z_tol)
            and (self.last_box_tilt_deg <= self.max_box_tilt_deg)
        )
        release_ok = (
            place_ok
            and (not self.fell_after_place)
            and end_upright_ok
            and (end_xy_err <= self.place_xy_tol)
            and (self.last_box_speed_mps <= self.max_release_speed_mps)
        )

        if not grasp_ok:
            first_failed = "grasp"
        elif not lift_ok:
            first_failed = "lift"
        elif not carry_ok:
            first_failed = "carry"
        elif not place_ok:
            first_failed = "place"
        elif not release_ok:
            first_failed = "release"
        else:
            first_failed = "none"

        return {
            "first_failed_stage": first_failed,
            "stage_grasp_ok": bool(grasp_ok),
            "stage_lift_ok": bool(lift_ok),
            "stage_carry_ok": bool(carry_ok),
            "stage_place_ok": bool(place_ok),
            "stage_release_ok": bool(release_ok),
            "end_upright_ok": bool(end_upright_ok),
            "end_pelvis_z": round(self.last_pelvis_z, 4),
            "end_pelvis_tilt_deg": round(self.last_pelvis_tilt_deg, 2) if self.last_pelvis_tilt_deg is not None else float("nan"),
            "max_obj_lift_m": round(max_lift_m, 4),
            "end_box_tilt_deg": round(self.last_box_tilt_deg, 2),
            "end_box_speed_mps": round(self.last_box_speed_mps, 4),
            "end_place_xy_err_m": round(end_xy_err, 4),
        }


def summarize_stage_failures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate `first_failed_stage` counts and cumulative stage pass rates across episodes."""
    n = max(1, len(rows))
    counts = {st: 0 for st in CARRY_STAGES}
    for r in rows:
        st = str(r.get("first_failed_stage", "none"))
        counts[st if st in counts else "none"] += 1

    return {
        "first_failed_stage_counts": counts,
        "stage_grasp_pass_rate": sum(int(bool(r.get("stage_grasp_ok", False))) for r in rows) / float(n),
        "stage_lift_pass_rate": sum(int(bool(r.get("stage_lift_ok", False))) for r in rows) / float(n),
        "stage_carry_pass_rate": sum(int(bool(r.get("stage_carry_ok", False))) for r in rows) / float(n),
        "stage_place_pass_rate": sum(int(bool(r.get("stage_place_ok", False))) for r in rows) / float(n),
        "stage_release_pass_rate": sum(int(bool(r.get("stage_release_ok", False))) for r in rows) / float(n),
        "end_upright_rate": sum(int(bool(r.get("end_upright_ok", r.get("stage_release_ok", False)))) for r in rows) / float(n),
    }
