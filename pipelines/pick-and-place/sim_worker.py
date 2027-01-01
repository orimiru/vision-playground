"""Pick and Place simulation worker. Runs in this folder's own uv env (NVIDIA Isaac Sim):

    sim_worker.py --scene-id sort-by-color --out-dir work/ [--review-dir outputs/...]

Must only be started under the project's GPU lock (pipeline.py via `make infer`, or smoke.py).

What runs inside Isaac Sim: rigid-body physics (PhysX, CPU solver) of the robot arm, its
gripper, the objects, table and bins; and the RTX renderer (GPU) for the RGB-D camera image.
What runs outside (our own numpy code, imported here): perception.py (depth → objects →
grasps), kinematics.py / planner.py (IK, trajectories). The robot only follows joint position
targets through PhysX drives — objects move because the fingers squeeze and carry them;
nothing is attached, teleported or scripted on the objects.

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
RAW = REPO_ROOT / "data" / "raw" / "pick-and-place"
ROBOT_USD_DIR = REPO_ROOT / "data" / "intermediate" / "pick-and-place" / "robot_usd"

parser = argparse.ArgumentParser()
parser.add_argument("--scene-id", required=True)
parser.add_argument("--out-dir", required=True)
parser.add_argument("--debug-track", action="store_true", help="print joint tracking lag for a test move and exit")
parser.add_argument("--review-dir", default=None, help="write review frames (rendered in Isaac) here")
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

import kinematics
import layout
import perception
import planner

DT = 1.0 / layout.PHYSICS_HZ
ARM = [f"fr3_joint{i}" for i in range(1, 8)]
FINGERS = ["fr3_finger_joint1", "fr3_finger_joint2"]
ARM_STIFFNESS, ARM_DAMPING = 60000.0, 490.0  # acceleration drive: 1/s², 1/s (critically damped)
FINGER_MAX_FORCE = 45.0  # N per finger


# ------------------------------------------------------------------------------ scene authoring
def material(stage, name: str, rgb: tuple[float, float, float], roughness: float = 0.55) -> UsdShade.Material:
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _mesh(stage, path, pts, faces, pos, yaw_deg):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in pts])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    xf = UsdGeom.Xformable(mesh.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    half = np.radians(yaw_deg) / 2
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(np.cos(half)), 0.0, 0.0, float(np.sin(half))))
    return mesh


def box_mesh(stage, path: str, size, pos, yaw_deg: float = 0.0):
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
    return _mesh(stage, path, pts, faces, pos, yaw_deg)


def cylinder_mesh(stage, path: str, size, pos, sides: int = 48):
    r, hz = size[0] / 2, size[2] / 2
    ring = [(r * np.cos(a), r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, sides, endpoint=False)]
    pts = [(x, y, -hz) for x, y in ring] + [(x, y, hz) for x, y in ring]
    faces = [tuple(range(sides - 1, -1, -1)), tuple(range(sides, 2 * sides))]
    faces += [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i) for i in range(sides)]
    return _mesh(stage, path, pts, faces, pos, 0.0)


def bind(prim, mat: UsdShade.Material, physics_mat: UsdShade.Material | None = None) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    if physics_mat is not None:
        UsdShade.MaterialBindingAPI(prim).Bind(physics_mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def collider(prim) -> None:
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")


def build_scene(stage, scene: dict) -> list[str]:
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

    grip = UsdShade.Material.Define(stage, "/World/Looks/grip")  # friction of objects, fingers, table, bins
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

    table = box_mesh(stage, "/World/table", layout.TABLE["size"], layout.TABLE["center"])
    collider(table.GetPrim())
    bind(table.GetPrim(), material(stage, "table", (0.62, 0.61, 0.58), 0.8), grip)
    bin_mat = material(stage, "bin", (0.30, 0.33, 0.38), 0.7)
    for name, centre in layout.BINS.items():
        for i, (c, s) in enumerate(layout.bin_slabs(centre)):
            slab = box_mesh(stage, f"/World/bins/{name}/slab{i}", s, c)
            collider(slab.GetPrim())
            bind(slab.GetPrim(), bin_mat, grip)

    paths = []
    for i, o in enumerate(scene["objects"]):
        path = f"/World/objects/obj{i}"
        pos = [o["xy"][0], o["xy"][1], o["size"][2] / 2 + 0.002]
        mesh = (
            cylinder_mesh(stage, path, o["size"], pos)
            if o["shape"] == "cylinder"
            else box_mesh(stage, path, o["size"], pos, o["yaw"])
        )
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
        bind(prim, material(stage, f"obj{i}", perception.COLORS[o["color"]]), grip)
        paths.append(path)
    return paths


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
    shutil.rmtree(ROBOT_USD_DIR, ignore_errors=True)  # the importer never overwrites; keep one copy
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
def main() -> dict:
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.sensors.experimental.rtx import CameraSensor

    scene = next(s for s in json.loads((HERE / "samples.json").read_text()) if s["id"] == args.scene_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()

    stage = omni.usd.get_context().get_stage()
    obj_paths = build_scene(stage, scene)
    robot_path = import_robot(stage)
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

    cam_cv = layout.camera_pose_cv()
    k = layout.intrinsics()
    w, h = layout.CAMERA["width"], layout.CAMERA["height"]
    usd_camera(stage, "/World/camera", cam_cv, layout.CAMERA["fx"], w)
    sensor = CameraSensor("/World/camera", resolution=(h, w), annotators=["rgb", "distance_to_image_plane"])
    review = None
    if args.review_dir:
        usd_camera(
            stage, "/World/review_camera", look_at_cv([1.55, -0.95, 0.95], [0.38, 0.0, 0.12], [0, 0, 1]), 760.0, 960
        )
        review = CameraSensor("/World/review_camera", resolution=(720, 960), annotators=["rgb"])
        Path(args.review_dir).mkdir(parents=True, exist_ok=True)

    SimulationManager.setup_simulation(dt=DT, device="cpu")
    app_utils.play(commit=True)
    robot = Articulation(roots[0])
    objects = RigidPrim(obj_paths)
    dof_names = list(robot.dof_names)
    arm_idx = [dof_names.index(n) for n in ARM]
    fin_idx = [dof_names.index(n) for n in FINGERS]
    all_idx = arm_idx + fin_idx
    robot.set_dof_max_efforts([FINGER_MAX_FORCE] * 2, dof_indices=fin_idx)
    # Real arm controllers compensate gravity internally; modelled here by switching gravity off
    # for the robot's own links (objects, of course, keep it). Stiff, critically damped
    # acceleration drives plus a velocity feed-forward: the arm trails the plan by up to ≈ 0.05 rad (measured: 0.046) in
    # the fastest swings and has converged again before every grasp and release (it waits there).
    robot.set_link_enabled_gravities([False])
    robot.set_dof_gains([ARM_STIFFNESS] * 7, [ARM_DAMPING] * 7, dof_indices=arm_idx)

    chain = kinematics.load_chain(RAW / "fr3.urdf", "base", "fr3_hand_tcp")
    rest = np.array(layout.Q_REST)
    q_cmd = np.array(layout.Q_OBSERVE)
    grip_cmd = layout.GRIPPER_OPEN
    robot.set_dof_positions(np.concatenate([q_cmd, [grip_cmd, grip_cmd]])[None], dof_indices=all_idx)

    rec_t, rec_q, rec_pos, rec_quat, rec_cmd = [], [], [], [], []
    state = {"step": 0, "origin": 0, "review": 0, "q_prev": q_cmd.copy(), "worst_lag": 0.0}

    def now() -> float:
        return (state["step"] - state["origin"]) * DT  # simulated seconds since the recording began

    def record() -> None:
        q = np_(robot.get_dof_positions())[0]
        pos, quat = objects.get_world_poses()
        rec_t.append(now())
        rec_q.append(q[all_idx].copy())
        rec_pos.append(np_(pos).copy())
        rec_quat.append(np_(quat).copy())
        rec_cmd.append(np.concatenate([q_cmd, [grip_cmd]]))
        state["worst_lag"] = max(state["worst_lag"], float(np.abs(q[arm_idx] - q_cmd).max()))

    def render_review() -> None:
        RenderingManager.render()
        data, _ = review.get_data("rgb")
        if data is not None:
            name = f"{args.scene_id}-{state['review']:04d}.jpg"
            Image.fromarray(np_(data)[..., :3].astype(np.uint8)).save(Path(args.review_dir) / name, quality=85)
            state["review"] += 1

    def step(recording: bool = True) -> None:
        robot.set_dof_position_targets(np.concatenate([q_cmd, [grip_cmd, grip_cmd]])[None], dof_indices=all_idx)
        # velocity feed-forward: without it the drive's damping makes the arm trail the plan
        robot.set_dof_velocity_targets(((q_cmd - state["q_prev"]) / DT)[None], dof_indices=arm_idx)
        state["q_prev"] = np.array(q_cmd, dtype=float)
        SimulationManager.step(steps=1)
        state["step"] += 1
        n = state["step"] - state["origin"]
        if recording and n % layout.RECORD_EVERY == 0:
            record()
        if recording and review is not None and n % (layout.PHYSICS_HZ // 5) == 0:
            render_review()

    if args.debug_track:
        q_a = np.array(layout.Q_OBSERVE)
        for _ in range(120):
            step(recording=False)
        worst = np.zeros(7)
        for q in kinematics.joint_segment(q_a, rest, 1.4, DT):
            q_cmd = q
            step(recording=False)
            worst = np.maximum(worst, np.abs(np_(robot.get_dof_positions())[0][arm_idx] - q))
        print("TRACK worst lag (rad)", worst.round(4).tolist(), flush=True)
        raise SystemExit(0)

    # settle, then look
    for _ in range(layout.PHYSICS_HZ):
        step(recording=False)
    rgb = depth = None
    for n in range(60):
        RenderingManager.render()
        a, _ = sensor.get_data("rgb")
        b, _ = sensor.get_data("distance_to_image_plane")
        if a is not None and b is not None and n >= 8:  # a few frames so the image has converged
            rgb = np_(a)[..., :3].astype(np.uint8).copy()
            depth = np_(b).reshape(h, w).astype(np.float32).copy()
            if rgb.std() > 1 and np.isfinite(depth).mean() > 0.5:
                break
    if rgb is None:
        raise RuntimeError("the RGB-D camera returned no data")
    Image.fromarray(rgb).save(out_dir / "rgb.png")
    np.save(out_dir / "depth.npy", depth)
    pos0 = np_(objects.get_world_poses()[0]).copy()

    # perception (our code; timed)
    t0 = time.perf_counter()
    dets, info = perception.detect_objects(depth, rgb, k, cam_cv, workspace=layout.WORKSPACE)
    t_perception = time.perf_counter() - t0
    np.save(out_dir / "labels.npy", info["labels"].astype(np.uint8))
    rule = scene["rule"]

    def predicted_class(d: perception.Detection) -> str:
        if rule["by"] == "color":
            return d.color
        if rule["by"] == "shape":
            return d.shape
        return perception.size_class(d, threshold=rule["threshold"])

    truth_idx = perception.match_to_truth(dets, pos0[:, :2])
    grasps = [perception.plan_grasp(d) for d in dets]
    order = sorted(
        range(len(dets)), key=lambda i: (-dets[i].center[1], dets[i].center[0])
    )  # from the robot's left to its right
    slots_used = dict.fromkeys(layout.BINS, 0)

    # start of the recorded timeline: stand still while "seeing"
    state["origin"] = state["step"]
    record()
    if review is not None:
        render_review()
    for _ in range(int(1.2 * layout.PHYSICS_HZ)):
        step()
    phases: list[dict] = [{"object": None, "phase": "observe", "t0": 0.0, "t1": now()}]
    attempts: list[dict] = []
    t_planning = 0.0
    for i in order:
        d, g = dets[i], grasps[i]
        cls = predicted_class(d)
        bin_name = rule["bins"].get(cls)
        att = {"detection": d.id, "truthIndex": truth_idx[i], "predictedClass": cls, "bin": bin_name, "planned": False}
        attempts.append(att)
        if not g.feasible or bin_name is None:
            att["skipped"] = g.reason if not g.feasible else "no bin for this class"
            continue
        slot = layout.BIN_SLOTS[slots_used[bin_name] % len(layout.BIN_SLOTS)]
        bx, by = layout.BINS[bin_name]
        tcp_above_bottom = g.position[2] - (d.center[2] - d.size[2] / 2)
        place = np.array([bx + slot[0], by + slot[1], layout.BIN_FLOOR + tcp_above_bottom + 0.010])
        t0 = time.perf_counter()
        try:
            segs = planner.plan_pick_place(
                chain,
                q_cmd,
                np.array(g.position),
                g.yaw,
                g.opening,
                place,
                np.pi / 2,
                rest=rest,
                dt=DT,
                clear_z=0.19,
                vertical_speed=0.38,
            )
        except planner.PlanningError as e:
            att["skipped"] = str(e)
            continue
        finally:
            t_planning += time.perf_counter() - t0
        slots_used[bin_name] += 1
        att.update(planned=True, slot=list(slot), place=[float(v) for v in place])
        for seg in segs:
            t_a = now()
            grip_cmd = seg.gripper
            for q in seg.q:
                q_cmd = q
                step()
            phases.append({"object": d.id, "phase": seg.phase, "t0": t_a, "t1": now()})
            if seg.phase in ("approach", "move"):  # how far the arm is from the plan when it starts going down
                lag = float(np.abs(np_(robot.get_dof_positions())[0][arm_idx] - q_cmd).max())
                att["lagBeforeVerticalRad"] = max(att.get("lagBeforeVerticalRad", 0.0), lag)
            if seg.phase == "descend" and truth_idx[i] is not None:  # the object must not have been touched yet
                moved = np_(objects.get_world_poses()[0])[truth_idx[i], :2] - pos0[truth_idx[i], :2]
                att["bumpedBeforeGraspMm"] = float(np.linalg.norm(moved) * 1000)
            if seg.phase == "lift":
                att["fingerGapAfterLift"] = float(np.sum(np_(robot.get_dof_positions())[0][fin_idx]))
                if truth_idx[i] is not None:
                    att["liftedZ"] = float(np_(objects.get_world_poses()[0])[truth_idx[i], 2])
    seg = planner.plan_home(chain, q_cmd, np.array(layout.Q_OBSERVE), dt=DT, gripper=layout.GRIPPER_OPEN)
    t_a = now()
    grip_cmd = seg.gripper
    for q in seg.q:
        q_cmd = q
        step()
    for _ in range(int(0.8 * layout.PHYSICS_HZ)):
        step()
    phases.append({"object": None, "phase": "home", "t0": t_a, "t1": now()})
    record()

    # evaluation against simulation ground truth
    pos1, quat1 = (np_(v).copy() for v in objects.get_world_poses())
    truth = []
    for j, o in enumerate(scene["objects"]):
        cls = layout.true_class(o, rule)
        want = rule["bins"][cls]
        up_z = kinematics.quat_to_matrix(quat1[j])[2, 2]
        truth.append(
            {
                "index": j,
                "shape": o["shape"],
                "color": o["color"],
                "size": o["size"],
                "class": cls,
                "expectedBin": want,
                "start": pos0[j].tolist(),
                "end": pos1[j].tolist(),
                "inExpectedBin": layout.in_bin(pos1[j], want),
                "tiltDeg": float(np.degrees(np.arccos(np.clip(abs(up_z), -1, 1)))),
            }
        )
    vision = []
    for d, j in zip(dets, truth_idx, strict=True):
        if j is None:
            vision.append({"detection": d.id, "truthIndex": None})
            continue
        o = scene["objects"][j]
        true_dims = sorted(o["size"][:2], reverse=True)
        yaw_true = np.radians(o["yaw"]) + (np.pi / 2 if o["size"][0] < o["size"][1] else 0.0)
        dyaw = None
        if o["shape"] == "box" and abs(o["size"][0] - o["size"][1]) > 0.005:
            dyaw = float(np.degrees(abs((d.yaw - yaw_true + np.pi / 2) % np.pi - np.pi / 2)))
        vision.append(
            {
                "detection": d.id,
                "truthIndex": j,
                "positionErrorMm": float(np.linalg.norm(np.array(d.center[:2]) - pos0[j, :2]) * 1000),
                "heightErrorMm": float(abs(d.size[2] - o["size"][2]) * 1000),
                "sizeErrorMm": [
                    float(abs(d.size[0] - true_dims[0]) * 1000),
                    float(abs(d.size[1] - true_dims[1]) * 1000),
                ],
                "yawErrorDeg": dyaw,
                "classCorrect": layout.true_class(o, rule) == predicted_class(d),
            }
        )

    np.savez_compressed(
        out_dir / "sim.npz",
        t=np.array(rec_t, dtype=np.float32),
        q=np.array(rec_q, dtype=np.float32),
        q_cmd=np.array(rec_cmd, dtype=np.float32),
        obj_pos=np.array(rec_pos, dtype=np.float32),
        obj_quat=np.array(rec_quat, dtype=np.float32),
    )
    result = {
        "sceneId": scene["id"],
        "dofNames": ARM + FINGERS,
        "camera": {"k": k.tolist(), "camToWorld": cam_cv.tolist(), "width": w, "height": h},
        "plane": info["plane"],
        "detections": [d.to_json() for d in dets],
        "grasps": [g.to_json() for g in grasps],
        "classes": [predicted_class(d) for d in dets],
        "order": order,
        "attempts": attempts,
        "phases": phases,
        "truth": truth,
        "vision": vision,
        "placed": int(sum(t["inExpectedBin"] for t in truth)),
        "total": len(truth),
        "worstTrackingLagRad": state["worst_lag"],
        "ownTimingSec": {"perception": t_perception, "planning": t_planning},
        "simulatedSeconds": now(),
        "physics": {
            "engine": SimulationManager.get_active_physics_engine(),
            "device": "cpu",
            "hz": layout.PHYSICS_HZ,
            "solver": "TGS",
        },
        # internal only (never published): see docs/demos/pick-and-place.md, "Numbers kept internal"
        "internal": {"wallSeconds": time.perf_counter() - wall0},
    }
    (out_dir / "sim.json").write_text(json.dumps(result, indent=1))
    return result


try:
    res = main()
    print(
        "SIM_RESULT "
        + json.dumps({key: res[key] for key in ("sceneId", "placed", "total", "simulatedSeconds", "ownTimingSec")}),
        flush=True,
    )
    code = 0
except SystemExit as e:
    code = int(e.code or 0)
except Exception:
    import traceback

    traceback.print_exc()
    code = 1
app.close()
sys.exit(code)
