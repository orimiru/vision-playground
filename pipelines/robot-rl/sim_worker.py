"""Robot RL simulation worker. Runs in this folder's own uv env (NVIDIA Isaac Sim + rsl_rl):

    sim_worker.py probe     [--envs 64]            does GPU physics work? (no learning)
    sim_worker.py train     [--envs 2048] [--iterations 1500] [--run NAME]   PPO, resumable
    sim_worker.py evaluate  [--run NAME]           every checkpoint on the same 100 starts
    sim_worker.py stress    [--run NAME]           the final policy on 1000 further starts

Must only be started under the project's GPU lock: `uv run python pipelines/robot-rl/run_gpu.py …`.

What runs inside Isaac Sim: rigid-body physics (PhysX, GPU) of N copies of the arm, its
gripper and a cube — nothing is rendered. What is ours: the task (task.py: observations,
reward, resets), the training loop below. What is rsl_rl's: the PPO algorithm and the networks.
The policy only sends joint position targets; the cube moves because the fingers squeeze and
carry it — nothing is attached, teleported or scripted on the cube during an episode.

Scene content: the Franka arm description (Apache-2.0, see robot.json) imported from URDF, and
primitives authored here. No NVIDIA asset is loaded.
"""

# ruff: noqa: E402, I001  (Kit must be started before its modules can be imported)
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import isaac_env

isaac_env.apply()

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RAW = REPO_ROOT / "data" / "raw" / "robot-rl"
WORK = REPO_ROOT / "data" / "intermediate" / "robot-rl"
ROBOT_USD_DIR = WORK / "robot_usd"

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["probe", "train", "evaluate", "stress"])
parser.add_argument("--envs", type=int, default=None)
parser.add_argument("--iterations", type=int, default=1500)
parser.add_argument("--run", default="lift-cube")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--save-every", type=int, default=25)
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--batches", type=int, default=10, help="stress: batches of --episodes fresh starts")
parser.add_argument("--no-self-collisions", action="store_true", help="let the arm's links pass through each other")
parser.add_argument("--kit", action="append", default=[], help="extra Kit argument (probe experiments)")
parser.add_argument("--device", default="cuda:0", help="physics device (probe only: try cpu)")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "extra_args": [
            *isaac_env.KIT_ARGS,
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            # nothing is drawn: do not copy every body's pose out of the physics engine each step
            "--/physics/updateToUsd=false",
            "--/physics/updateParticlesToUsd=false",
            "--/physics/updateVelocitiesToUsd=false",
            "--/physics/updateForceSensorsToUsd=false",
            "--/physics/fabricUpdateTransformations=false",
            "--/physics/fabricUpdateVelocities=false",
            "--/physics/fabricUpdateForceSensors=false",
            "--/physics/fabricUpdateJointStates=false",
            "--/physics/disableContactProcessing=true",
            *args.kit,
        ],
    }
)

import numpy as np
import omni.usd
import torch
import warp as wp
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
from tensordict import TensorDict

import task


# ------------------------------------------------------------------------------ scene authoring
def box(stage, path: str, size, pos):
    """A box as a scaled UsdGeom.Cube (PhysX then uses an exact box collider)."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
    xf.AddScaleOp().Set(Gf.Vec3d(*map(float, size)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube.GetPrim()


def import_robot(stage, path: str) -> None:
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    cfg = URDFImporterConfig(
        urdf_path=str(RAW / "fr3.urdf"),
        usd_path=str(ROBOT_USD_DIR),
        merge_fixed_joints=False,
        fix_base=True,
        collision_from_visuals=False,
        collision_type="Convex Hull",
        joint_drive_type={"fr3_joint.*": "force", "fr3_finger.*": "force"},
        joint_target_type="position",
        override_joint_stiffness={"fr3_joint.*": task.ARM_STIFFNESS, "fr3_finger.*": task.FINGER_STIFFNESS},
        override_joint_damping={"fr3_joint.*": task.ARM_DAMPING, "fr3_finger.*": task.FINGER_DAMPING},
        robot_type="Manipulator",
    )
    shutil.rmtree(ROBOT_USD_DIR, ignore_errors=True)  # the importer never overwrites; keep one copy
    usd = URDFImporter(cfg).import_urdf()
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(usd)
    prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")


def build_stage(num_envs: int, device: str) -> dict:
    from isaacsim.core.cloner import Cloner

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    ps = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    ps.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    ps.CreateGravityMagnitudeAttr().Set(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    px.CreateTimeStepsPerSecondAttr().Set(task.PHYSICS_HZ)
    px.CreateSolverTypeAttr().Set("TGS")
    gpu = device.startswith("cuda")
    px.CreateEnableGPUDynamicsAttr().Set(gpu)
    px.CreateBroadphaseTypeAttr().Set("GPU" if gpu else "MBP")
    px.CreateBounceThresholdAttr().Set(0.2)
    if gpu:
        px.CreateGpuMaxRigidContactCountAttr().Set(2**23)
        px.CreateGpuMaxRigidPatchCountAttr().Set(2**21)
        px.CreateGpuFoundLostPairsCapacityAttr().Set(2**22)
        px.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(2**25)
        px.CreateGpuTotalAggregatePairsCapacityAttr().Set(2**22)
        px.CreateGpuCollisionStackSizeAttr().Set(2**27)
        px.CreateGpuHeapCapacityAttr().Set(2**26)
        px.CreateGpuTempBufferCapacityAttr().Set(2**24)

    grip = UsdShade.Material.Define(stage, "/World/Looks/grip")  # friction of cube, fingers, table
    pm = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    pm.CreateStaticFrictionAttr().Set(1.2)
    pm.CreateDynamicFrictionAttr().Set(1.0)
    pm.CreateRestitutionAttr().Set(0.0)

    def bind_grip(prim) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(grip, UsdShade.Tokens.strongerThanDescendants, "physics")

    # one very large static slab: the table top (z = 0) of every environment
    ground = box(stage, "/World/ground", [4000.0, 4000.0, 1.0], [0.0, 0.0, -0.5])
    bind_grip(ground)

    UsdGeom.Xform.Define(stage, "/World/envs")
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    import_robot(stage, "/World/envs/env_0/robot")
    cube = box(stage, "/World/envs/env_0/cube", [task.CUBE_SIZE] * 3, [0.5, 0.0, task.CUBE_SIZE / 2 + 0.002])
    UsdPhysics.RigidBodyAPI.Apply(cube)
    UsdPhysics.MassAPI.Apply(cube).CreateDensityAttr().Set(task.CUBE_DENSITY)
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(cube)
    rb.CreateSolverPositionIterationCountAttr().Set(16)
    rb.CreateSolverVelocityIterationCountAttr().Set(1)
    rb.CreateMaxDepenetrationVelocityAttr().Set(5.0)
    bind_grip(cube)

    robot_prims = list(Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/robot"), Usd.TraverseInstanceProxies()))
    for prim in robot_prims:
        if "finger" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.IsInstanceProxy():
            bind_grip(prim)
    roots = [str(p.GetPath()) for p in robot_prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    hands = [str(p.GetPath()) for p in robot_prims if p.GetName() == "fr3_hand" and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(roots) != 1 or len(hands) != 1:
        raise RuntimeError(f"expected one articulation root and one hand body, found {roots} / {hands}")
    art = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(roots[0]))
    art.CreateSolverPositionIterationCountAttr().Set(12)
    art.CreateSolverVelocityIterationCountAttr().Set(1)
    art.CreateEnabledSelfCollisionsAttr().Set(not args.no_self_collisions)  # links must not pass through each other

    # Every environment sits at the same place and PhysX keeps them apart by environment id
    # (the arm's base joint is fixed to the world, so clones cannot be moved to a grid).
    cloner = Cloner()
    cloner.define_base_env("/World/envs")
    env_paths = cloner.generate_paths("/World/envs/env", num_envs)
    origins = np.zeros((num_envs, 3), dtype=np.float32)
    cloner.clone(
        source_prim_path="/World/envs/env_0",
        prim_paths=env_paths,
        positions=origins,
        replicate_physics=True,
        copy_from_source=False,
        enable_env_ids=True,
    )
    return {
        "origins": np.asarray(origins, dtype=np.float32).reshape(num_envs, 3),
        "roots": [roots[0].replace("/env_0/", f"/env_{i}/") for i in range(num_envs)],
        "hands": [hands[0].replace("/env_0/", f"/env_{i}/") for i in range(num_envs)],
        "cubes": [f"{p}/cube" for p in env_paths],
    }


def quat_rotate_z(q_wxyz: torch.Tensor) -> torch.Tensor:
    """The body's z axis in the world, for unit quaternions [N, 4] (w x y z)."""
    w, x, y, z = q_wxyz.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


# ------------------------------------------------------------------------------------ the env
class LiftEnv:
    """N parallel copies of the lift-the-cube task, with the interface rsl_rl expects."""

    def __init__(self, num_envs: int, device: str, seed: int) -> None:
        import isaacsim.core.experimental.utils.app as app_utils
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        self.sim = SimulationManager
        self.num_envs, self.device = num_envs, device
        self.num_actions = task.NUM_ACTIONS
        self.max_episode_length = task.EPISODE_STEPS
        self.cfg = {}
        info = build_stage(num_envs, device)
        SimulationManager.setup_simulation(dt=1.0 / task.PHYSICS_HZ, device=device)
        app_utils.play(commit=True)
        self.robot = Articulation(info["roots"])
        self.cube = RigidPrim(info["cubes"])
        self.hand = RigidPrim(info["hands"])
        names = list(self.robot.dof_names)
        self.arm_idx = [names.index(n) for n in task.ARM_JOINTS]
        self.fin_idx = [names.index(n) for n in task.FINGER_JOINTS]
        self.all_idx = self.arm_idx + self.fin_idx
        self.robot.set_dof_gains([task.ARM_STIFFNESS] * 7, [task.ARM_DAMPING] * 7, dof_indices=self.arm_idx)
        self.robot.set_dof_gains([task.FINGER_STIFFNESS] * 2, [task.FINGER_DAMPING] * 2, dof_indices=self.fin_idx)
        self.robot.set_dof_max_efforts([task.FINGER_MAX_FORCE] * 2, dof_indices=self.fin_idx)
        # Real arm controllers compensate gravity internally; modelled by switching gravity off
        # for the robot's own links (the cube keeps it).
        self.robot.set_link_enabled_gravities([False])

        t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device)  # noqa: E731
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.origins = t(info["origins"])
        self.q_default = t(task.Q_DEFAULT + [task.GRIPPER_OPEN] * 2)
        self.env_ids = torch.arange(num_envs, device=device)
        self.q = self.q_default.repeat(num_envs, 1)
        self.qd = torch.zeros(num_envs, 9, device=device)
        self.cube_pos = torch.zeros(num_envs, 3, device=device)
        self.cube_quat = torch.zeros(num_envs, 4, device=device)
        self.tcp = torch.zeros(num_envs, 3, device=device)
        self.target = torch.zeros(num_envs, 3, device=device)
        self.action = torch.zeros(num_envs, task.NUM_ACTIONS, device=device)
        self.prev_action = torch.zeros_like(self.action)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.policy_steps = 0  # per environment, for the penalty curriculum
        self.fixed_starts: dict[str, torch.Tensor] | None = None
        self.joint_noise = 0.05
        self.ep_return = torch.zeros(num_envs, device=device)
        self.ep_min_dist = torch.full((num_envs,), 9.0, device=device)
        self.ep_max_height = torch.zeros(num_envs, device=device)

        self._write_reset(self.env_ids)
        self.sim.step(steps=2)
        self._read()
        self.tcp_default = self.tcp.mean(0).clone()
        self._obs = self._observe()

    # -- simulator I/O
    def _wp(self, x: torch.Tensor):
        return wp.from_torch(x.contiguous())

    def _read(self) -> None:
        q = wp.to_torch(self.robot.get_dof_positions())
        qd = wp.to_torch(self.robot.get_dof_velocities())
        self.q, self.qd = q[:, self.all_idx].clone(), qd[:, self.all_idx].clone()
        pos, quat = self.cube.get_world_poses()
        self.cube_pos = wp.to_torch(pos) - self.origins
        self.cube_quat = wp.to_torch(quat).clone()
        hp, hq = self.hand.get_world_poses()
        self.tcp = wp.to_torch(hp) - self.origins + task.TCP_OFFSET * quat_rotate_z(wp.to_torch(hq))

    def _rand(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.gen)

    def _write_reset(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        n = len(ids)
        if self.fixed_starts is not None:
            xy, yaw, target = (self.fixed_starts[k][ids] for k in ("xy", "yaw", "target"))
            q = self.q_default.repeat(n, 1)
        else:
            xy = torch.stack([self._rand(n, *task.CUBE_START["x"]), self._rand(n, *task.CUBE_START["y"])], -1)
            yaw = self._rand(n, -np.pi, np.pi)
            target = torch.stack([self._rand(n, *task.TARGET[k]) for k in "xyz"], -1)
            q = self.q_default.repeat(n, 1)
            q[:, :7] += self._rand(n * 7, -self.joint_noise, self.joint_noise).view(n, 7)
        pos = torch.cat([xy, torch.full((n, 1), task.CUBE_SIZE / 2 + 0.002, device=self.device)], -1)
        quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
        idx = self._wp(ids.to(torch.int32))
        self.robot.set_dof_positions(self._wp(q), indices=idx, dof_indices=self.all_idx)
        self.robot.set_dof_velocities(self._wp(torch.zeros_like(q)), indices=idx, dof_indices=self.all_idx)
        self.robot.set_dof_position_targets(self._wp(q), indices=idx, dof_indices=self.all_idx)
        self.cube.set_world_poses(self._wp(pos + self.origins[ids]), self._wp(quat), indices=idx)
        self.cube.set_velocities(
            self._wp(torch.zeros(n, 3, device=self.device)),
            self._wp(torch.zeros(n, 3, device=self.device)),
            indices=idx,
        )
        self.target[ids] = target
        self.action[ids] = 0.0
        self.prev_action[ids] = 0.0
        self.episode_length_buf[ids] = 0
        self.ep_return[ids] = 0.0
        self.ep_min_dist[ids] = 9.0
        self.ep_max_height[ids] = 0.0
        return {"q": q, "pos": pos, "quat": quat}

    def _observe(self) -> TensorDict:
        obs = torch.cat(
            [
                self.q - self.q_default,
                self.qd,
                self.cube_pos,
                self.target,
                self.cube_pos - self.tcp,
                self.action,
            ],
            -1,
        )
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    # -- rsl_rl interface
    def get_observations(self) -> TensorDict:
        return self._obs

    def reset_all(self) -> TensorDict:
        self._write_reset(self.env_ids)
        self.sim.step(steps=1)  # GPU PhysX applies the written state with the next step
        self._write_reset(self.env_ids)
        self.sim.step(steps=1)
        self._read()
        self._obs = self._observe()
        return self._obs

    def step(self, actions: torch.Tensor):
        self.prev_action = self.action
        self.action = actions.clamp(-5.0, 5.0).clone()
        arm = self.q_default[:7] + task.ACTION_SCALE * self.action[:, :7]
        grip = torch.where(self.action[:, 7:8] >= 0, task.GRIPPER_OPEN, task.GRIPPER_CLOSED)
        targets = torch.cat([arm, grip, grip], -1)
        self.robot.set_dof_position_targets(self._wp(targets), dof_indices=self.all_idx)
        self.sim.step(steps=task.DECIMATION)
        self._read()
        self.episode_length_buf += 1
        self.policy_steps += 1

        terms = task.reward_terms(
            torch, self.tcp, self.cube_pos, self.target, self.action, self.prev_action, self.qd[:, :7]
        )
        reward = task.total_reward(terms, self.policy_steps)
        dist = (self.target - self.cube_pos).norm(dim=-1)
        self.ep_return += reward
        self.ep_min_dist = torch.minimum(self.ep_min_dist, dist)
        self.ep_max_height = torch.maximum(self.ep_max_height, self.cube_pos[:, 2])
        time_out = self.episode_length_buf >= self.max_episode_length
        lost = (
            (self.cube_pos[:, :2].norm(dim=-1) > 1.2)
            | (self.cube_pos[:, 2] < -0.05)
            | ~torch.isfinite(self.cube_pos).all(-1)
        )
        done = time_out | lost
        extras = {"time_outs": time_out & ~lost, "distance": dist, "terms": terms}
        ids = done.nonzero().flatten()
        if len(ids):
            extras["finished"] = {
                "return": self.ep_return[ids].clone(),
                "finalDistance": dist[ids].clone(),
                "maxHeight": self.ep_max_height[ids].clone(),
            }
            new = self._write_reset(ids)
            # the simulator applies the reset with the next step: show the policy the state we wrote
            self.q[ids], self.qd[ids] = new["q"], 0.0
            self.cube_pos[ids], self.cube_quat[ids] = new["pos"], new["quat"]
            self.tcp[ids] = self.tcp_default
        self._obs = self._observe()
        return self._obs, torch.nan_to_num(reward), done, extras


PPO_CFG = {
    "num_steps_per_env": 24,
    "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
    "multi_gpu": None,
    "algorithm": {
        "class_name": "rsl_rl.algorithms.PPO",
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "clip_param": 0.2,
        "gamma": 0.98,
        "lam": 0.95,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.006,
        "learning_rate": 1.0e-4,
        "max_grad_norm": 1.0,
        "use_clipped_value_loss": True,
        "schedule": "adaptive",
        "desired_kl": 0.01,
    },
    "actor": {
        "class_name": "rsl_rl.models.MLPModel",
        "hidden_dims": [256, 128, 64],
        "activation": "elu",
        "obs_normalization": False,
        "distribution_cfg": {"class_name": "rsl_rl.modules.GaussianDistribution", "init_std": 1.0},
    },
    "critic": {
        "class_name": "rsl_rl.models.MLPModel",
        "hidden_dims": [256, 128, 64],
        "activation": "elu",
        "obs_normalization": False,
    },
}


def make_alg(env: LiftEnv):
    from rsl_rl.algorithms import PPO
    import copy

    return PPO.construct_algorithm(env.get_observations(), env, copy.deepcopy(PPO_CFG), env.device)


# -------------------------------------------------------------------------------------- modes
def probe() -> int:
    n = args.envs or 64
    env = LiftEnv(n, args.device, args.seed)
    z0 = env.cube_pos[:, 2].mean().item()
    q_first = env.q[0].tolist()
    t0 = time.perf_counter()
    steps = 200
    for _ in range(steps):
        a = torch.randn(n, task.NUM_ACTIONS, device=env.device, generator=env.gen) * 0.5
        obs, rew, done, extras = env.step(a)
    wall = time.perf_counter() - t0
    prof = {}

    def timed(name, fn, reps=20):
        torch.cuda.synchronize() if env.device.startswith("cuda") else None
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize() if env.device.startswith("cuda") else None
        prof[name] = round((time.perf_counter() - t) / reps * 1000, 2)

    tg = env.q.clone()
    timed("setTargets", lambda: env.robot.set_dof_position_targets(env._wp(tg), dof_indices=env.all_idx))
    timed("simStep2", lambda: env.sim.step(steps=2))
    timed("getDofPos", lambda: env.robot.get_dof_positions())
    timed("getDofVel", lambda: env.robot.get_dof_velocities())
    timed("cubePoses", lambda: env.cube.get_world_poses())
    timed("handPoses", lambda: env.hand.get_world_poses())
    timed("read", env._read)
    ids = env.env_ids[: max(1, n // 250)]
    timed("reset", lambda: env._write_reset(ids))
    import carb

    st = carb.settings.get_settings()
    prof["settings"] = {
        k: st.get(k)
        for k in (
            "/physics/suppressReadback",
            "/physics/fabricEnabled",
            "/physics/updateToUsd",
            "/physics/fabricUpdateTransformations",
            "/physics/cudaDevice",
            "/physics/numThreads",
        )
    }
    prof["scene"] = {
        "gpuDynamics": str(env.sim.is_gpu_dynamics_enabled()),
        "broadphase": str(env.sim.get_broadphase_type()),
    }
    print("PROBE_PROFILE_MS (internal) " + json.dumps(prof, default=str), flush=True)
    out = {
        "envs": n,
        "device": args.device,
        "engine": env.sim.get_active_physics_engine(),
        "cubeZ": [z0, env.cube_pos[:, 2].mean().item()],
        "tcpDefault": env.tcp_default.tolist(),
        "jointSpread": env.q[:, :7].std(0).tolist(),
        "q0": q_first,
        "obsFinite": bool(torch.isfinite(obs["policy"]).all()),
        "rewardMean": rew.mean().item(),
        "dofNames": list(env.robot.dof_names),
        "internalEnvStepsPerSec": round(n * steps / wall),  # internal only — never published
    }
    print("PROBE_RESULT " + json.dumps(out), flush=True)
    return 0


def train() -> int:
    n = args.envs or 2048
    run = WORK / "runs" / args.run
    ckpt_dir = run / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    env = LiftEnv(n, args.device, args.seed)
    alg = make_alg(env)
    log_path = run / "train-log.jsonl"
    start = 0
    latest = run / "latest.pt"
    if latest.exists():  # resume
        saved = torch.load(latest, weights_only=False, map_location=env.device)
        alg.load(saved, None, True)
        start = saved["iter"] + 1
        env.policy_steps = saved["policy_steps"]
        print(f"resuming at iteration {start}", flush=True)
    else:
        log_path.unlink(missing_ok=True)
        (run / "config.json").write_text(
            json.dumps(
                {
                    "envs": n,
                    "seed": args.seed,
                    "selfCollisions": not args.no_self_collisions,
                    "ppo": PPO_CFG,
                    "stepsPerIteration": n * PPO_CFG["num_steps_per_env"],
                },
                indent=1,
            )
        )

    def save(it: int, path: Path) -> None:
        torch.save(alg.save() | {"iter": it, "policy_steps": env.policy_steps}, path)

    if start == 0:
        save(-1, ckpt_dir / "model_0000.pt")  # the untrained network
    # spread the episode ends over time (otherwise every environment would reset in the same step)
    env.episode_length_buf = torch.randint(0, task.EPISODE_STEPS, (n,), device=env.device, generator=env.gen)
    obs = env.get_observations()
    alg.train_mode()
    wall0 = time.perf_counter()
    for it in range(start, args.iterations):
        fin = {"return": [], "finalDistance": [], "maxHeight": []}
        rew_sum = 0.0
        with torch.inference_mode():
            for _ in range(PPO_CFG["num_steps_per_env"]):
                actions = alg.act(obs)
                obs, rewards, dones, extras = env.step(actions)
                alg.process_env_step(obs, rewards, dones, extras)
                rew_sum += rewards.mean().item()
                if "finished" in extras:
                    for k in fin:
                        fin[k].append(extras["finished"][k])
            alg.compute_returns(obs)
        loss, _ = alg.update()
        done_it = it + 1
        rec = {
            "iteration": done_it,
            "envSteps": done_it * n * PPO_CFG["num_steps_per_env"],
            "meanStepReward": rew_sum / PPO_CFG["num_steps_per_env"],
            "actionStd": float(alg.get_policy().output_std.mean().item()),
            "learningRate": float(alg.learning_rate),
        }
        if fin["return"]:
            r, d, h = (torch.cat(fin[k]) for k in ("return", "finalDistance", "maxHeight"))
            rec |= {
                "episodes": int(len(r)),
                "meanEpisodeReturn": r.mean().item(),
                "trainNearTargetRate": (d < task.SUCCESS_RADIUS).float().mean().item(),
                "trainLiftedRate": (h > task.LIFT_HEIGHT + 0.05).float().mean().item(),
            }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if done_it % args.save_every == 0 or done_it == args.iterations:
            save(it, ckpt_dir / f"model_{done_it:04d}.pt")
            save(it, latest)
        if done_it % 10 == 0:
            print("TRAIN " + json.dumps(rec), flush=True)
    with open(run / "internal.jsonl", "a") as f:  # never published
        f.write(
            json.dumps({"job": "train", "from": start, "to": args.iterations, "wallSec": time.perf_counter() - wall0})
            + "\n"
        )
    return 0


def evaluate() -> int:
    """Every saved checkpoint, without exploration noise, on the same `episodes` random starts."""
    n = args.episodes
    run = WORK / "runs" / args.run
    env = LiftEnv(n, args.device, args.seed)
    alg = make_alg(env)
    rng = np.random.default_rng(20261229)
    starts = {
        "xy": np.stack([rng.uniform(*task.CUBE_START["x"], n), rng.uniform(*task.CUBE_START["y"], n)], -1),
        "yaw": rng.uniform(-np.pi, np.pi, n),
        "target": np.stack([rng.uniform(*task.TARGET[k], n) for k in "xyz"], -1),
    }
    env.fixed_starts = {k: torch.as_tensor(v, dtype=torch.float32, device=env.device) for k, v in starts.items()}
    policy = alg.get_policy()
    alg.eval_mode()
    out = {"iterations": [], "q": [], "cube": [], "distance": [], "success": [], "return": []}
    for ckpt in sorted((run / "checkpoints").glob("model_*.pt")):
        it = int(ckpt.stem.split("_")[1])
        alg.load(torch.load(ckpt, weights_only=False, map_location=env.device), {"actor": True}, True)
        with torch.inference_mode():
            obs = env.reset_all()
        q, cube, dist = [env.q.cpu().numpy()], [torch.cat([env.cube_pos, env.cube_quat], -1).cpu().numpy()], []
        ret = torch.zeros(n, device=env.device)
        lost = torch.zeros(n, dtype=torch.bool, device=env.device)
        env.policy_steps = 10**9  # report the return with the final (large) penalty weights
        with torch.inference_mode():
            for _ in range(task.EPISODE_STEPS):
                q_before, cube_before = env.q, torch.cat([env.cube_pos, env.cube_quat], -1)
                obs, rew, done, extras = env.step(policy(obs))
                # at the last step the env has already written the next episode's start: keep the true last state
                last = done
                q.append(torch.where(last[:, None], q_before, env.q).cpu().numpy())
                cube.append(
                    torch.where(last[:, None], cube_before, torch.cat([env.cube_pos, env.cube_quat], -1)).cpu().numpy()
                )
                dist.append(extras["distance"].cpu().numpy())
                lost |= done & ~extras["time_outs"]  # the cube left the work area: the env restarted early
                ret += rew
        d = np.stack(dist)
        ok = task.episode_success(np, d) & ~lost.cpu().numpy()
        out["iterations"].append(it)
        out["q"].append(np.stack(q))
        out["cube"].append(np.stack(cube))
        out["distance"].append(d)
        out["success"].append(ok)
        out["return"].append(ret.cpu().numpy())
        print(
            f"EVAL iteration {it}: {int(ok.sum())}/{n} succeeded, median final distance {np.median(d[-1]) * 100:.1f} cm",
            flush=True,
        )
    np.savez_compressed(
        run / "eval.npz",
        iterations=np.array(out["iterations"]),
        q=np.array(out["q"], dtype=np.float32),  # [ckpt, step+1, episode, 9]
        cube=np.array(out["cube"], dtype=np.float32),  # [ckpt, step+1, episode, 7]  x y z qw qx qy qz
        distance=np.array(out["distance"], dtype=np.float32),  # [ckpt, step, episode]
        success=np.array(out["success"]),
        episode_return=np.array(out["return"], dtype=np.float32),
        start_xy=starts["xy"],
        start_yaw=starts["yaw"],
        target=starts["target"],
    )
    return 0


def stress() -> int:
    """The final policy only, on `batches` × `episodes` further random starts (not the ones used for
    the learning curve): a tighter success estimate, and a search for failures worth showing."""
    n = args.episodes
    run = WORK / "runs" / args.run
    env = LiftEnv(n, args.device, args.seed)
    alg = make_alg(env)
    alg.load(torch.load(run / "latest.pt", weights_only=False, map_location=env.device), {"actor": True}, True)
    policy = alg.get_policy()
    alg.eval_mode()
    env.policy_steps = 10**9
    rng = np.random.default_rng(20261230)
    success, final, targets, fail_q, fail_cube, fail_target, fail_dist = [], [], [], [], [], [], []
    for _ in range(args.batches):
        starts = {
            "xy": np.stack([rng.uniform(*task.CUBE_START["x"], n), rng.uniform(*task.CUBE_START["y"], n)], -1),
            "yaw": rng.uniform(-np.pi, np.pi, n),
            "target": np.stack([rng.uniform(*task.TARGET[k], n) for k in "xyz"], -1),
        }
        env.fixed_starts = {k: torch.as_tensor(v, dtype=torch.float32, device=env.device) for k, v in starts.items()}
        with torch.inference_mode():
            obs = env.reset_all()
            q, cube, dist = [env.q.cpu().numpy()], [torch.cat([env.cube_pos, env.cube_quat], -1).cpu().numpy()], []
            lost = torch.zeros(n, dtype=torch.bool, device=env.device)
            for _ in range(task.EPISODE_STEPS):
                q_before, cube_before = env.q, torch.cat([env.cube_pos, env.cube_quat], -1)
                obs, _, done, extras = env.step(policy(obs))
                q.append(torch.where(done[:, None], q_before, env.q).cpu().numpy())
                now = torch.cat([env.cube_pos, env.cube_quat], -1)
                cube.append(torch.where(done[:, None], cube_before, now).cpu().numpy())
                dist.append(extras["distance"].cpu().numpy())
                lost |= done & ~extras["time_outs"]
        d = np.stack(dist)
        ok = task.episode_success(np, d) & ~lost.cpu().numpy()
        success.append(ok)
        final.append(d[-1])
        targets.append(starts["target"])
        for e in np.nonzero(~ok)[0]:
            fail_q.append(np.stack(q)[:, e])
            fail_cube.append(np.stack(cube)[:, e])
            fail_target.append(starts["target"][e])
            fail_dist.append(d[:, e])
    success, final = np.concatenate(success), np.concatenate(final)
    print(
        f"STRESS {int(success.sum())}/{len(success)} succeeded, median final distance {np.median(final) * 100:.1f} cm",
        flush=True,
    )
    np.savez_compressed(
        run / "stress.npz",
        success=success,
        final_distance=final.astype(np.float32),
        fail_q=np.array(fail_q, dtype=np.float32).reshape(-1, task.EPISODE_STEPS + 1, 9),
        fail_cube=np.array(fail_cube, dtype=np.float32).reshape(-1, task.EPISODE_STEPS + 1, 7),
        fail_target=np.array(fail_target, dtype=np.float32).reshape(-1, 3),
        fail_distance=np.array(fail_dist, dtype=np.float32).reshape(-1, task.EPISODE_STEPS),
    )
    return 0


try:
    code = {"probe": probe, "train": train, "evaluate": evaluate, "stress": stress}[args.mode]()
except SystemExit as e:
    code = int(e.code or 0)
except Exception:
    import traceback

    traceback.print_exc()
    code = 1
app.close()
sys.exit(code)
