"""Pick-and-place motion as a list of timed joint-space segments. Classical: inverse
kinematics per waypoint, straight Cartesian lines for the vertical moves, min-jerk timing.
Pure numpy (uses kinematics.py); the simulator only follows the targets produced here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kinematics import Chain, joint_segment, min_jerk, segment_duration, solve_ik, top_down_rotation, transform


class PlanningError(RuntimeError):
    pass


@dataclass
class Segment:
    phase: str  # approach | descend | grasp | lift | move | lower | release | retreat | home
    q: np.ndarray  # [steps, 7] arm joint targets, one row per control step
    gripper: float  # finger opening target (per finger, m) held during the segment


def ik_top_down(chain: Chain, pos: np.ndarray, yaw: float, q_seed: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """IK for a straight-down tool pose; a parallel gripper is symmetric, so yaw and yaw + π
    are the same grasp — take whichever solution stays closer to the seed."""
    best: np.ndarray | None = None
    for y in (yaw, yaw + np.pi, yaw - np.pi):
        target = transform(np.asarray(pos, dtype=float), top_down_rotation(y))
        for seed in (q_seed, rest):
            q, ok = solve_ik(chain, target, seed, rest=rest)
            if ok and (best is None or np.abs(q - q_seed).max() < np.abs(best - q_seed).max()):
                best = q
    if best is None:
        raise PlanningError(f"no IK solution for tool position {np.round(pos, 3).tolist()} yaw {yaw:.2f}")
    return best


def cartesian_line(
    chain: Chain,
    q_start: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    yaw_rot: np.ndarray,
    duration: float,
    dt: float,
    rest: np.ndarray,
) -> np.ndarray:
    """Joint targets that move the tool along the straight line p_a → p_b at fixed orientation."""
    steps = max(2, int(round(duration / dt)))
    knots = max(2, int(np.ceil(np.linalg.norm(p_b - p_a) / 0.01)) + 1)
    qs, q = [], q_start
    for s in np.linspace(0.0, 1.0, knots):
        q, ok = solve_ik(chain, transform(p_a + s * (p_b - p_a), yaw_rot), q, rest=None, iterations=60)
        if not ok:
            raise PlanningError("Cartesian line left the reachable workspace")
        qs.append(q)
    qs = np.array(qs)
    s = min_jerk(np.arange(1, steps + 1) / steps) * (knots - 1)
    i = np.minimum(s.astype(int), knots - 2)
    f = (s - i)[:, None]
    return qs[i] * (1 - f) + qs[i + 1] * f


def plan_pick_place(
    chain: Chain,
    q_start: np.ndarray,
    grasp_pos: np.ndarray,
    grasp_yaw: float,
    grasp_width: float,
    place_pos: np.ndarray,
    place_yaw: float,
    *,
    rest: np.ndarray,
    dt: float,
    clear_z: float = 0.22,
    open_width: float = 0.04,
    speed: float = 0.35,
    settle: float = 0.6,
    vertical_speed: float = 0.22,
) -> list[Segment]:
    """Segments for one object: approach above → descend → close → lift → move above the
    bin slot → lower → open → retreat up (each swing ends with a short settle). `grasp_pos` / `place_pos` are tool-centre points."""
    vel = chain.velocity_limits
    grasp_pos, place_pos = np.asarray(grasp_pos, dtype=float), np.asarray(place_pos, dtype=float)
    above_grasp = np.array([grasp_pos[0], grasp_pos[1], clear_z])
    above_place = np.array([place_pos[0], place_pos[1], clear_z])
    pre_open = float(min(open_width, grasp_width / 2 + 0.014))  # open only as far as needed
    hold = float(max(0.0, grasp_width / 2 - 0.006))  # squeeze target slightly inside the object

    q_above = ik_top_down(chain, above_grasp, grasp_yaw, q_start, rest)
    # orientation actually reached (yaw or yaw ± π)
    rot_g = chain.fk(q_above)[:3, :3]

    def t_v(a: np.ndarray, b: np.ndarray) -> float:
        return max(0.5, 1.875 * abs(a[2] - b[2]) / vertical_speed)

    def swing(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
        """Joint-space move, then stand still for `settle` seconds so the real arm, which trails
        the plan during a fast swing, is exactly above the target before it goes down."""
        move = joint_segment(q_a, q_b, segment_duration(q_a, q_b, vel, speed=speed), dt)
        return np.vstack([move, np.repeat(q_b[None], int(round(settle / dt)), axis=0)])

    segs = [
        Segment(
            "approach",
            swing(q_start, q_above),
            pre_open,
        )
    ]
    down = cartesian_line(chain, q_above, above_grasp, grasp_pos, rot_g, t_v(above_grasp, grasp_pos), dt, rest)
    segs.append(Segment("descend", down, pre_open))
    q_grasp = down[-1]
    segs.append(Segment("grasp", np.repeat(q_grasp[None], int(round(0.7 / dt)), axis=0), hold))
    up = cartesian_line(chain, q_grasp, grasp_pos, above_grasp, rot_g, t_v(above_grasp, grasp_pos), dt, rest)
    segs.append(Segment("lift", up, hold))
    q_place_above = ik_top_down(chain, above_place, place_yaw, up[-1], rest)
    rot_p = chain.fk(q_place_above)[:3, :3]
    segs.append(
        Segment(
            "move",
            swing(up[-1], q_place_above),
            hold,
        )
    )
    lower = cartesian_line(chain, q_place_above, above_place, place_pos, rot_p, t_v(above_place, place_pos), dt, rest)
    segs.append(Segment("lower", lower, hold))
    segs.append(Segment("release", np.repeat(lower[-1][None], int(round(0.5 / dt)), axis=0), pre_open))
    back = cartesian_line(chain, lower[-1], place_pos, above_place, rot_p, t_v(above_place, place_pos), dt, rest)
    segs.append(Segment("retreat", back, pre_open))
    return segs


def plan_home(
    chain: Chain, q_start: np.ndarray, q_home: np.ndarray, *, dt: float, gripper: float, speed: float = 0.5
) -> Segment:
    return Segment(
        "home",
        joint_segment(q_start, q_home, segment_duration(q_start, q_home, chain.velocity_limits, speed=speed), dt),
        gripper,
    )
