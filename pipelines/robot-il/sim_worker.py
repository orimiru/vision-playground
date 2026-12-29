"""Robot IL simulation worker. Runs in this folder's own uv env (NVIDIA Isaac Sim):

    sim_worker.py --mode demo   --seeds 0:50      --out-dir data/.../demos
    sim_worker.py --mode expert --seeds 100000:50 --out-dir data/.../eval/expert
    sim_worker.py --mode policy --seeds 100000:50 --out-dir data/.../eval/n200 --policy n200.pt

Must only be started under the project's GPU lock (job.py / pipeline.py do that).

Inside Isaac Sim: rigid-body physics (PhysX, CPU solver) of the arm, gripper, cube, table and
trays, and the RTX renderer (GPU) for the camera image the policy looks at.
Outside (our own code, imported here): expert.py (the scripted demonstrator and the IK hand
controller), policy.py (the learned network, PyTorch).

One episode = one cube. Between episodes the cube and the arm are put back by script (a
reset); DURING an episode only joint targets are sent — the cube moves because the fingers
squeeze and carry it. Scene content: the Franka arm description (Apache-2.0, robot.json)
imported from URDF, and primitives authored here. No NVIDIA asset is loaded.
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
RAW = REPO_ROOT / "data" / "raw" / "robot-il"

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["demo", "expert", "policy"], required=True)
parser.add_argument("--seeds", required=True, help="start:count")
parser.add_argument("--stride", default="0/1", help="i/n: take every n-th seed starting at i (parallel shards)")
parser.add_argument("--out-dir", required=True)
parser.add_argument("--policy", default=None)
parser.add_argument("--ensemble-k", type=float, default=0.1)
parser.add_argument("--no-images", action="store_true", help="expert mode: skip the camera (faster)")
parser.add_argument("--review-dir", default=None, help="write review frames (rendered in Isaac) here")
parser.add_argument("--review-count", type=int, default=0, help="render review frames for the first N episodes")
parser.add_argument("--tag", default="w0")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "extra_args": [
            *isaac_env.KIT_ARGS,
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        ],
    }
)

import numpy as np
import omni.usd
from PIL import Image
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

import expert as ex
import kinematics
import layout

DT = 1.0 / layout.PHYSICS_HZ
ARM = [f"fr3_joint{i}" for i in range(1, 8)]
FINGERS = ["fr3_finger_joint1", "fr3_finger_joint2"]
ARM_STIFFNESS, ARM_DAMPING = 60000.0, 490.0  # acceleration drive: 1/s², 1/s (critically damped)
FINGER_MAX_FORCE = 45.0  # N per finger
ROBOT_USD_DIR = REPO_ROOT / "data" / "intermediate" / "robot-il" / f"robot_usd_{args.tag}"


# ------------------------------------------------------------------------------ scene authoring
def material(stage, name: str, rgb: tuple[float, float, float], roughness: float = 0.55) -> UsdShade.Shader:
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return sh


def box_mesh(stage, path: str, size, pos):
    hx, hy, hz = (s / 2 for s in size)
    pts = [
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in pts])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    xf = UsdGeom.Xformable(mesh.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
    return mesh


def bind(prim, look: str, stage, physics_mat: UsdShade.Material | None = None) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath(f"/World/Looks/{look}")))
    if physics_mat is not None:
        UsdShade.MaterialBindingAPI(prim).Bind(physics_mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def collider(prim) -> None:
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")


def build_scene(stage) -> tuple[str, UsdShade.Shader]:
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    ps = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    ps.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    ps.CreateGravityMagnitudeAttr().Set(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    px.CreateTimeStepsPerSecondAttr().Set(layout.PHYSICS_HZ)
    px.CreateSolverTypeAttr().Set("TGS")
    px.CreateEnableCCDAttr().Set(True)
    px.CreateEnableGPUDynamicsAttr().Set(False)
    px.CreateBroadphaseTypeAttr().Set("MBP")

    grip = UsdShade.Material.Define(stage, "/World/Looks/grip")  # friction of cube, fingers, table, trays
    pm = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    pm.CreateStaticFrictionAttr().Set(1.4)
    pm.CreateDynamicFrictionAttr().Set(1.2)
    pm.CreateRestitutionAttr().Set(0.0)

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/dome")
    dome.CreateIntensityAttr().Set(260.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/key")
    key.CreateIntensityAttr().Set(650.0)
    key.CreateAngleAttr().Set(2.0)
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(28.0, -18.0, 0.0))

    material(stage, "table", (0.62, 0.61, 0.58), 0.8)
    table = box_mesh(stage, "/World/table", layout.TABLE["size"], layout.TABLE["center"])
    collider(table.GetPrim())
    bind(table.GetPrim(), "table", stage, grip)
    for name, centre in layout.TRAYS.items():
        material(stage, f"tray_{name}", layout.TRAY_COLORS[name], 0.7)
        for i, (c, s) in enumerate(layout.tray_slabs(centre)):
            slab = box_mesh(stage, f"/World/trays/{name}/slab{i}", s, c)
            collider(slab.GetPrim())
            bind(slab.GetPrim(), f"tray_{name}", stage, grip)

    cube_shader = material(stage, "cube", layout.COLORS["red"])
    path = "/World/cube"
    mesh = box_mesh(stage, path, [layout.CUBE] * 3, [0.5, 0.0, layout.CUBE / 2 + 0.002])
    prim = mesh.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    collider(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr().Set(350.0)
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    rb.CreateSolverPositionIterationCountAttr().Set(32)
    rb.CreateSolverVelocityIterationCountAttr().Set(4)
    rb.CreateEnableCCDAttr().Set(True)
    col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    col.CreateContactOffsetAttr().Set(0.002)
    col.CreateRestOffsetAttr().Set(0.0)
    bind(prim, "cube", stage, grip)
    return path, cube_shader


def import_robot(stage) -> str:
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    cfg = URDFImporterConfig(
        urdf_path=str(RAW / "fr3.urdf"),
        usd_path=str(ROBOT_USD_DIR),
        merge_fixed_joints=False,
        fix_base=True,
        collision_from_visuals=False,
        collision_type="Convex Hull",
        joint_drive_type={"fr3_joint.*": "acceleration", "fr3_finger.*": "force"},
        joint_target_type="position",
        override_joint_stiffness={"fr3_joint.*": ARM_STIFFNESS, "fr3_finger.*": 6000.0},
        override_joint_damping={"fr3_joint.*": ARM_DAMPING, "fr3_finger.*": 300.0},
        robot_type="Manipulator",
    )
    shutil.rmtree(ROBOT_USD_DIR, ignore_errors=True)  # the importer never overwrites; one copy per worker
    usd = URDFImporter(cfg).import_urdf()
    prim = stage.DefinePrim("/World/robot", "Xform")
    prim.GetReferences().AddReference(usd)
    prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
    return "/World/robot"


def usd_camera(stage, path: str, pose_cv: np.ndarray, fx: float, width: int) -> None:
    cam = UsdGeom.Camera.Define(stage, path)
    aperture = 20.955
    cam.CreateHorizontalApertureAttr().Set(aperture)
    cam.CreateFocalLengthAttr().Set(float(fx * aperture / width))
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 20.0))
    m = pose_cv @ np.diag([1.0, -1.0, -1.0, 1.0])  # USD cameras look down −z with +y up
    UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(Gf.Matrix4d(*m.T.flatten().tolist()))


def look_at_cv(eye, target, up) -> np.ndarray:
    eye, target, up = (np.array(v, dtype=float) for v in (eye, target, up))
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([right, np.cross(fwd, right), fwd])
    t[:3, 3] = eye
    return t


def np_(a) -> np.ndarray:
    return a.numpy() if hasattr(a, "numpy") else np.asarray(a)


# ---------------------------------------------------------------------------------------- run
def main() -> None:
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.sensors.experimental.rtx import CameraSensor

    start, count = (int(v) for v in args.seeds.split(":"))
    shard, shards = (int(v) for v in args.stride.split("/"))
    seeds = [s for s in range(start, start + count) if (s - start) % shards == shard]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in seeds if not (out_dir / f"ep_{s:06d}.npz").exists()]
    if not todo:
        return
    wall0 = time.perf_counter()

    def mark(what: str) -> None:
        print(f"MARK {args.tag} {what} {time.perf_counter() - wall0:.1f}s", flush=True)

    stage = omni.usd.get_context().get_stage()
    cube_path, cube_shader = build_scene(stage)
    mark("scene")
    robot_path = import_robot(stage)
    mark("robot")
    grip = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/grip"))
    robot_prims = list(Usd.PrimRange(stage.GetPrimAtPath(robot_path), Usd.TraverseInstanceProxies()))
    for prim in robot_prims:
        if "finger" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.IsInstanceProxy():
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(grip, UsdShade.Tokens.strongerThanDescendants, "physics")
    roots = [str(p.GetPath()) for p in robot_prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise RuntimeError(f"expected exactly one articulation root under {robot_path}, found {roots}")
    art = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(roots[0]))
    art.CreateSolverPositionIterationCountAttr().Set(64)
    art.CreateSolverVelocityIterationCountAttr().Set(4)

    use_camera = not (args.mode == "expert" and args.no_images)
    rs = layout.RENDER_SCALE
    w, h = layout.IMG_W * rs, layout.IMG_H * rs
    sensor = None
    if use_camera:
        usd_camera(stage, "/World/camera", layout.camera_pose_cv(), layout.CAMERA_FX * rs, w)
        sensor = CameraSensor("/World/camera", resolution=(h, w), annotators=["rgb"])
    review = None
    if args.review_dir and args.review_count > 0:
        usd_camera(
            stage, "/World/review_camera", look_at_cv([1.45, -0.85, 0.85], [0.42, 0.0, 0.10], [0, 0, 1]), 760.0, 960
        )
        review = CameraSensor("/World/review_camera", resolution=(720, 960), annotators=["rgb"])
        Path(args.review_dir).mkdir(parents=True, exist_ok=True)

    mark("cameras")
    SimulationManager.setup_simulation(dt=DT, device="cpu")
    app_utils.play(commit=True)
    mark("playing")
    robot = Articulation(roots[0])
    cube = RigidPrim([cube_path])
    dof_names = list(robot.dof_names)
    arm_idx = [dof_names.index(n) for n in ARM]
    fin_idx = [dof_names.index(n) for n in FINGERS]
    all_idx = arm_idx + fin_idx
    robot.set_dof_max_efforts([FINGER_MAX_FORCE] * 2, dof_indices=fin_idx)
    # Real arm controllers compensate gravity internally; modelled by switching gravity off for
    # the robot's own links (the cube keeps it).
    robot.set_link_enabled_gravities([False])
    robot.set_dof_gains([ARM_STIFFNESS] * 7, [ARM_DAMPING] * 7, dof_indices=arm_idx)

    chain = kinematics.load_chain(RAW / "fr3.urdf", "base", "fr3_hand_tcp")
    q_home = np.array(layout.Q_HOME)

    model = ensemble = None
    if args.mode == "policy":
        import torch

        import policy as pol

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = pol.load(args.policy, device)
        print(f"POLICY device {device}", flush=True)

    def get_image() -> np.ndarray:
        RenderingManager.render()
        data, _ = sensor.get_data("rgb")
        img = np_(data)[..., :3].astype(np.float32)
        img = img.reshape(layout.IMG_H, rs, layout.IMG_W, rs, 3).mean(axis=(1, 3))
        return np.round(img).astype(np.uint8)

    def measure() -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
        q = np_(robot.get_dof_positions())[0]
        tcp, yaw = ex.tcp_state(chain, q[arm_idx])
        pos, quat = cube.get_world_poses()
        return q, tcp, yaw, float(q[fin_idx].sum()), np_(pos)[0].copy(), np_(quat)[0].copy()

    prev = {"q": q_home.copy()}

    def physics_step(q_cmd: np.ndarray, grip_cmd: float) -> None:
        robot.set_dof_position_targets(np.concatenate([q_cmd, [grip_cmd, grip_cmd]])[None], dof_indices=all_idx)
        # velocity feed-forward: without it the drive's damping makes the arm trail the targets
        robot.set_dof_velocity_targets(((q_cmd - prev["q"]) / DT)[None], dof_indices=arm_idx)
        prev["q"] = np.array(q_cmd, dtype=float)
        SimulationManager.step(steps=1)

    done_wall = []
    for n_ep, seed in enumerate(todo):
        t_ep = time.perf_counter()
        scene = layout.sample_scene(seed)
        rng = np.random.default_rng(seed + 7_000_000)
        # ---- reset (the only place where anything is placed by script)
        cube_shader.GetInput("diffuseColor").Set(Gf.Vec3f(*layout.COLORS[scene["color"]]))
        half = scene["yaw"] / 2
        cube.set_world_poses(
            positions=[[scene["xy"][0], scene["xy"][1], layout.CUBE / 2 + 0.001]],
            orientations=[[float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]],
        )
        cube.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        home = kinematics.transform(
            np.array(layout.HOME_TCP) + np.array(scene["homeOffset"]), kinematics.top_down_rotation(layout.YAW0)
        )
        q_start, ok = kinematics.solve_ik(chain, home, q_home, rest=q_home)
        if not ok:
            raise RuntimeError(f"seed {seed}: no IK solution for the start pose")
        q_cmd = q_start.copy()
        prev["q"] = q_start.copy()
        grip_cmd = layout.GRIPPER_OPEN
        robot.set_dof_positions(np.concatenate([q_cmd, [grip_cmd, grip_cmd]])[None], dof_indices=all_idx)
        robot.set_dof_velocities(np.zeros((1, 9)), dof_indices=all_idx)
        ctrl = ex.HandController(chain, q_start)

        for _ in range(layout.PHYSICS_HZ // 3):
            physics_step(q_cmd, grip_cmd)
        if sensor is not None:
            for _ in range(4):  # let the renderer settle on the new scene
                RenderingManager.render()

        demo = ex.Expert(scene["color"])
        wobble = ex.Wobble(rng) if args.mode == "demo" else None
        if model is not None:
            ensemble = pol.TemporalEnsemble(model.chunk, args.ensemble_k)
        rec_q, rec_cube, images, proprios, actions, executed = [], [], [], [], [], []
        do_review = review is not None and n_ep < args.review_count
        n_review = 0
        max_cube_z, after_done = 0.0, 0
        cube_start = None
        for step in range(layout.MAX_STEPS):
            q, tcp, yaw, gap, cpos, cquat = measure()
            if cube_start is None:
                cube_start = cpos.copy()
            cube_yaw = float(2 * np.arctan2(cquat[3], cquat[0]))
            max_cube_z = max(max_cube_z, float(cpos[2]))
            prop = layout.proprio(tcp, yaw, gap)
            img = get_image() if sensor is not None else None
            if model is not None:
                act = ensemble.add(step, model.predict(img, prop))
                run = act
                # stop early once the job is visibly finished (judged from simulator ground truth)
                if layout.judge(scene["color"], cpos, max_cube_z, gap) == "success" and tcp[2] > ex.HOVER_Z - 0.03:
                    after_done += 1
            else:
                act = ex.clip_action(demo.act(step, tcp, yaw, gap, cpos, cube_yaw))
                run = act.copy()
                if wobble is not None:
                    run[:3] += wobble(ex.PHASES[demo.phase], demo.distance)
                if demo.done:
                    after_done += 1
            if img is not None:
                images.append(img)
            proprios.append(prop)
            actions.append(act)
            executed.append(run)
            q_goal = ctrl.solve(run)
            q_from = q_cmd.copy()
            grip_cmd = layout.GRIPPER_OPEN if run[4] > 0.5 else layout.GRIPPER_CLOSED
            for i in range(layout.CONTROL_EVERY):
                if i % layout.RECORD_EVERY == 0:
                    qq = np_(robot.get_dof_positions())[0]
                    pos, quat = cube.get_world_poses()
                    rec_q.append(qq[all_idx].copy())
                    rec_cube.append(np.concatenate([np_(pos)[0], np_(quat)[0]]))
                q_cmd = q_from + (q_goal - q_from) * (i + 1) / layout.CONTROL_EVERY
                physics_step(q_cmd, grip_cmd)
            if do_review and step % 2 == 0:
                RenderingManager.render()
                data, _ = review.get_data("rgb")
                if data is not None:
                    Image.fromarray(np_(data)[..., :3].astype(np.uint8)).save(
                        Path(args.review_dir) / f"{seed:06d}-{n_review:03d}.jpg", quality=85
                    )
                    n_review += 1
            if after_done >= 4:
                break
        q, tcp, yaw, gap, cpos, cquat = measure()
        rec_q.append(q[all_idx].copy())
        rec_cube.append(np.concatenate([cpos, cquat]))
        outcome = layout.judge(scene["color"], cpos, max(max_cube_z, float(cpos[2])), gap)
        meta = {
            "seed": seed,
            "mode": args.mode,
            "scene": scene,
            "outcome": outcome,
            "steps": len(actions),
            "cubeStart": cube_start.tolist(),
            "cubeEnd": cpos.tolist(),
            "maxCubeZ": max_cube_z,
            "phases": demo.log if model is None else [],
        }
        tmp = out_dir / f".ep_{seed:06d}.tmp.npz"
        np.savez_compressed(
            tmp,
            images=np.array(images, dtype=np.uint8),
            proprio=np.array(proprios, dtype=np.float32),
            actions=np.array(actions, dtype=np.float32),
            executed=np.array(executed, dtype=np.float32),
            rec_q=np.array(rec_q, dtype=np.float32),
            rec_cube=np.array(rec_cube, dtype=np.float32),
            meta=json.dumps(meta),
        )
        tmp.rename(out_dir / f"ep_{seed:06d}.npz")
        done_wall.append(time.perf_counter() - t_ep)
        print(f"EP {args.tag} seed {seed} {outcome} steps {len(actions)} wall {done_wall[-1]:.1f}s", flush=True)
    print(
        "WORKER_DONE "
        + json.dumps({"tag": args.tag, "episodes": len(todo), "wallSec": round(time.perf_counter() - wall0, 1)}),
        flush=True,
    )


try:
    main()
    code = 0
except SystemExit as e:
    code = int(e.code or 0)
except Exception:
    import traceback

    traceback.print_exc()
    code = 1
app.close()
sys.exit(code)
