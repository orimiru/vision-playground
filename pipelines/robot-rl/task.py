"""Task definition of the Robot RL demo (pure data + array-module-agnostic maths; no simulator
imports). Shared by the simulation worker (torch tensors on the GPU), the pipeline and the
tests (numpy). World frame of one environment: robot base at the origin on the table top
(z = 0), x forward, y to the robot's left, z up; metres.

The task: a 5 cm cube lies somewhere in front of the arm; a target point floats above the
table. Pick the cube up and hold it at the target. Reward terms and their weights follow the
"lift cube" task of Isaac Lab (BSD-3-Clause), re-implemented here; see docs/demos/robot-rl.md.
"""

from __future__ import annotations

from typing import Any

PHYSICS_HZ = 100
DECIMATION = 2  # physics steps per policy step → the policy acts 50 times per second
CONTROL_DT = DECIMATION / PHYSICS_HZ
EPISODE_SECONDS = 5.0
EPISODE_STEPS = int(round(EPISODE_SECONDS / CONTROL_DT))

ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["fr3_finger_joint1", "fr3_finger_joint2"]
Q_DEFAULT = [0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741]
GRIPPER_OPEN = 0.04  # per finger, metres
GRIPPER_CLOSED = 0.0
ACTION_SCALE = 0.5  # radians per unit of action, added to Q_DEFAULT
NUM_ACTIONS = 8  # 7 arm joint targets + 1 gripper (≥ 0 open, < 0 close)
NUM_OBS = 35
TCP_OFFSET = 0.1034  # fr3_hand → point between the fingertips, along the hand's z axis

ARM_STIFFNESS, ARM_DAMPING = 400.0, 80.0
FINGER_STIFFNESS, FINGER_DAMPING, FINGER_MAX_FORCE = 2000.0, 100.0, 70.0

CUBE_SIZE = 0.05
CUBE_DENSITY = 400.0
CUBE_START = {"x": (0.40, 0.60), "y": (-0.25, 0.25)}  # centre, uniformly random; yaw uniformly random
TARGET = {"x": (0.40, 0.60), "y": (-0.25, 0.25), "z": (0.25, 0.50)}
TABLE = {"center": [0.45, 0.0, -0.02], "size": [1.30, 1.30, 0.04]}

LIFT_HEIGHT = 0.04 + CUBE_SIZE / 2  # cube centre above this = "lifted" (4 cm of air under it… roughly)
REWARD_WEIGHTS = {
    "reach": 1.0,  # 1 − tanh(distance hand→cube / 0.1)
    "lift": 15.0,  # cube is off the table
    "goal": 16.0,  # lifted × (1 − tanh(distance cube→target / 0.3))
    "goalFine": 5.0,  # lifted × (1 − tanh(distance cube→target / 0.05))
    "actionRate": -1e-4,  # Σ (aₜ − aₜ₋₁)²
    "jointVel": -1e-4,  # Σ arm joint velocity²
}
PENALTY_CURRICULUM = {"afterPolicySteps": 10_000, "weight": -1e-1}  # per environment; both penalty terms

SUCCESS_RADIUS = 0.05  # one cube width
SUCCESS_HOLD_SECONDS = 0.5
SUCCESS_HOLD_STEPS = int(round(SUCCESS_HOLD_SECONDS / CONTROL_DT))


def reward_terms(xp: Any, tcp, cube, target, action, prev_action, arm_vel) -> dict[str, Any]:
    """Unweighted reward terms per environment. `xp` is numpy or torch; inputs are [N, ·]."""
    d_reach = xp.sqrt(((cube - tcp) ** 2).sum(-1))
    d_goal = xp.sqrt(((target - cube) ** 2).sum(-1))
    lifted = (cube[..., 2] > LIFT_HEIGHT) * 1.0
    return {
        "reach": 1.0 - xp.tanh(d_reach / 0.1),
        "lift": lifted,
        "goal": lifted * (1.0 - xp.tanh(d_goal / 0.3)),
        "goalFine": lifted * (1.0 - xp.tanh(d_goal / 0.05)),
        "actionRate": ((action - prev_action) ** 2).sum(-1),
        "jointVel": (arm_vel**2).sum(-1),
    }


def penalty_weight(policy_steps_per_env: int) -> float:
    """Weight of the two smoothness penalties: small while exploring, 1000× larger afterwards."""
    if policy_steps_per_env > PENALTY_CURRICULUM["afterPolicySteps"]:
        return PENALTY_CURRICULUM["weight"]
    return REWARD_WEIGHTS["actionRate"]


def total_reward(terms: dict[str, Any], policy_steps_per_env: int):
    """Weighted sum × control dt (reward per second of simulated time, as in Isaac Lab)."""
    pen = penalty_weight(policy_steps_per_env)
    w = REWARD_WEIGHTS | {"actionRate": pen, "jointVel": pen}
    return sum(w[k] * v for k, v in terms.items()) * CONTROL_DT


def episode_success(xp: Any, distances):
    """`distances` [steps, N]: cube→target at every policy step of an episode. Success = the cube
    stayed within SUCCESS_RADIUS of the target for the whole last SUCCESS_HOLD_SECONDS."""
    return xp.amax(distances[-SUCCESS_HOLD_STEPS:], 0) < SUCCESS_RADIUS
