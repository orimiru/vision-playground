"""The scripted demonstrator ("expert") and the low-level hand controller. Pure numpy.

The expert is NOT learned. It is told the cube's exact pose and colour by the simulator and
follows a hand-written routine (reach → descend → close → lift → carry → lower → open → up).
It stands in for a person teleoperating the arm; the learned policy never sees the cube's
pose — only the camera image and where its own hand is.

Both the expert and the policy speak the same action: "put the hand there next"
(x, y, z, yaw, gripper open/closed), ten times per second. `HandController` turns that into
joint targets with inverse kinematics — classical, not learned.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import kinematics
import layout
import numpy as np

PHASES = ["reach", "descend", "close", "lift", "carry", "lower", "open", "up", "done"]
HOVER_Z = 0.15
GRASP_Z = 0.013  # tool-centre point above the table when grasping (fingertips 32 mm below the cube's top)
RELEASE_Z = 0.055
STEP_XY = 0.040  # the target is never further than this from the hand: ≤ 0.4 m/s
STEP_Z = 0.030
STEP_YAW = 0.30
GAIN = 0.6


def wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


@dataclass
class Expert:
    color: str
    phase: int = 0
    count: int = 0
    distance: float = 1.0
    log: list[tuple[int, str]] = field(default_factory=list)  # (control step, phase entered)

    def _enter(self, phase: int, step: int) -> None:
        self.phase, self.count = phase, 0
        self.log.append((step, PHASES[phase]))

    def act(
        self, step: int, tcp: np.ndarray, hand_yaw: float, finger_gap: float, cube: np.ndarray, cube_yaw: float
    ) -> np.ndarray:
        """Next hand target from the true state. Reactive: if the hand was pushed off course it corrects."""
        if step == 0:
            self.log.append((0, PHASES[0]))
        tray = np.array(layout.TRAYS[layout.TRAY_OF[self.color]])
        grasp_yaw = layout.wrap_quarter(cube_yaw)
        # choose the equivalent grasp orientation nearest to the hand, so it never turns more than 45°
        grasp_yaw = min((grasp_yaw + k * np.pi / 2 for k in (-1, 0, 1)), key=lambda y: abs(y - hand_yaw))
        grasp_yaw = float(np.clip(grasp_yaw, -0.9, 0.9))
        p = self.phase
        if p == 0:
            goal, yaw, grip = np.array([cube[0], cube[1], HOVER_Z]), grasp_yaw, 1.0
            if (
                np.linalg.norm(tcp[:2] - cube[:2]) < 0.004
                and abs(hand_yaw - yaw) < 0.05
                and abs(tcp[2] - HOVER_Z) < 0.03
            ):
                self._enter(1, step)
        elif p == 1:
            goal, yaw, grip = np.array([cube[0], cube[1], GRASP_Z]), grasp_yaw, 1.0
            if tcp[2] < GRASP_Z + 0.004:
                self._enter(2, step)
        elif p == 2:
            goal, yaw, grip = np.array([tcp[0], tcp[1], GRASP_Z]), hand_yaw, 0.0
            if self.count >= 4:
                self._enter(3, step)
        elif p == 3:
            goal, yaw, grip = np.array([tcp[0], tcp[1], HOVER_Z + 0.01]), hand_yaw, 0.0
            if tcp[2] > HOVER_Z - 0.03:
                self._enter(4, step)
        elif p == 4:
            goal, yaw, grip = np.array([tray[0], tray[1], HOVER_Z + 0.01]), 0.0, 0.0
            if np.linalg.norm(tcp[:2] - tray) < 0.015:
                self._enter(5, step)
        elif p == 5:
            goal, yaw, grip = np.array([tray[0], tray[1], RELEASE_Z]), 0.0, 0.0
            if tcp[2] < RELEASE_Z + 0.006:
                self._enter(6, step)
        elif p == 6:
            goal, yaw, grip = np.array([tray[0], tray[1], RELEASE_Z]), 0.0, 1.0
            if self.count >= 3:
                self._enter(7, step)
        else:
            goal, yaw, grip = np.array([tray[0], tray[1], HOVER_Z + 0.03]), 0.0, 1.0
            if p == 7 and tcp[2] > HOVER_Z:
                self._enter(8, step)
        self.count += 1
        self.distance = float(np.linalg.norm(goal[:2] - tcp[:2]))
        return toward(tcp, hand_yaw, goal, yaw, grip)

    @property
    def done(self) -> bool:
        return self.phase == 8


def toward(tcp: np.ndarray, hand_yaw: float, goal: np.ndarray, yaw: float, grip: float) -> np.ndarray:
    """A target part of the way from the hand to the goal, never more than one speed-limited step away."""
    d = GAIN * (np.asarray(goal, dtype=float) - tcp)
    # snap when close, so the hand actually arrives instead of creeping
    if np.linalg.norm(goal - tcp) < 0.012:
        d = np.asarray(goal, dtype=float) - tcp
    n = np.linalg.norm(d[:2])
    if n > STEP_XY:
        d[:2] *= STEP_XY / n
    d[2] = np.clip(d[2], -STEP_Z, STEP_Z)
    dyaw = float(np.clip(wrap_pi(yaw - hand_yaw), -STEP_YAW, STEP_YAW))
    return np.array([*(tcp + d), hand_yaw + dyaw, grip])


def clip_action(a: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(a, dtype=float), layout.ACTION_LOW, layout.ACTION_HIGH)


class HandController:
    """Hand target → arm joint targets (inverse kinematics, seeded with the previous command)."""

    def __init__(self, chain: kinematics.Chain, q0: np.ndarray):
        self.chain, self.q = chain, np.array(q0, dtype=float)
        self.max_step = 0.9 * chain.velocity_limits * layout.CONTROL_DT

    def solve(self, action: np.ndarray) -> np.ndarray:
        a = clip_action(action)
        target = kinematics.transform(a[:3], kinematics.top_down_rotation(layout.YAW0 + a[3]))
        q, _ = kinematics.solve_ik(self.chain, target, self.q, rest=None, iterations=40)
        dq = q - self.q
        scale = np.max(np.abs(dq) / self.max_step)
        if scale > 1:  # an unreachable or far target: go as far as the joint speed limits allow
            dq /= scale
        self.q = self.q + dq
        return self.q

    def reset(self, q: np.ndarray) -> None:
        self.q = np.array(q, dtype=float)


def tcp_state(chain: kinematics.Chain, q_arm: np.ndarray) -> tuple[np.ndarray, float]:
    """Hand position and yaw (relative to home) by forward kinematics from measured joint angles."""
    t = chain.fk(q_arm)
    return t[:3, 3].copy(), wrap_pi(float(np.arctan2(t[1, 1], t[0, 1])) - layout.YAW0)


class Wobble:
    """Smooth random push on the executed hand target while the expert demonstrates. The expert's
    own (clean) answer is what gets recorded as the label, so the demonstrations also show how to
    come back from slightly wrong places — as a person's unsteady hand would."""

    def __init__(self, rng: np.random.Generator, sigma: float = 0.012):
        self.rng, self.sigma, self.v = rng, sigma, np.zeros(3)

    def __call__(self, phase: str, distance: float) -> np.ndarray:
        """`distance` = how far the hand still is from where this phase ends; the push fades out near it."""
        self.v = 0.8 * self.v + 0.6 * self.rng.normal(0, self.sigma, 3)
        if phase in ("reach", "carry"):
            return self.v * np.array([1, 1, 0.5]) * float(np.clip(distance / 0.08, 0.15, 1.0))
        return np.zeros(3)
