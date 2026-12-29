"""First-start smoke test (child process, this folder's uv env): boot Kit headless, step
PhysX on one falling cube, report. Started only by smoke.py, which holds the GPU lock."""

from __future__ import annotations

import json
import sys

import isaac_env

isaac_env.apply()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "extra_args": isaac_env.KIT_ARGS})
out: dict = {"booted": True}
try:
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Gf, UsdGeom, UsdPhysics

    out["kit"] = omni.kit.app.get_app().get_build_version()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    cube = UsdGeom.Cube.Define(stage, "/cube")
    cube.GetSizeAttr().Set(0.1)
    xf = UsdGeom.XformCommonAPI(cube.GetPrim())
    xf.SetTranslate(Gf.Vec3d(0, 0, 1.0))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    omni.timeline.get_timeline_interface().play()
    for _ in range(30):
        app.update()
    z = UsdGeom.Xformable(cube.GetPrim()).ComputeLocalToWorldTransform(0).ExtractTranslation()[2]
    out["cubeZAfter30Updates"] = float(z)
    out["physicsMoved"] = bool(z < 0.999)
except Exception as e:  # report, do not hide
    out["error"] = repr(e)
print("SMOKE_RESULT " + json.dumps(out), flush=True)
app.close()
sys.exit(0 if out.get("physicsMoved") else 1)
