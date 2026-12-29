"""Robot RL — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

Training and evaluation are separate GPU jobs (own uv env, under the GPU lock):

    uv run python pipelines/robot-rl/run_gpu.py train      PPO in NVIDIA Isaac Sim (resumable)
    uv run python pipelines/robot-rl/run_gpu.py evaluate   every checkpoint on the same 100 starts

They leave train-log.jsonl, checkpoints and eval.npz in data/intermediate/robot-rl/runs/<run>/.
This file only exports from those (CPU, seconds): it picks the stages and episodes to replay,
encodes them compactly and writes the web assets. Nothing here starts the simulator, so the
manifest's generation.durationSec is the time of this export alone — the simulator's runtime is
never published (docs/demos/robot-rl.md, "Numbers kept internal").
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import recording
import task
import visualize
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = False  # export only; the GPU jobs are run_gpu.py train / evaluate
HERE = Path(__file__).resolve().parent
ROBOT = json.loads((HERE / "robot.json").read_text())
RAW = DATA_RAW / "robot-rl"
RUNS = REPO_ROOT / "data" / "intermediate" / "robot-rl" / "runs"
OUT_DEBUG = REPO_ROOT / "outputs" / "robot-rl"
THUMB_SOURCE = HERE / "thumb-source.webp"  # a screenshot of the web replay, if one has been saved
SAMPLES = json.loads((HERE / "samples.json").read_text())
SAMPLE_ORDER = [s["id"] for s in SAMPLES]

STAGES = 7  # checkpoints that can be replayed
GRID = 16  # arms shown together
PUBLISH_EVERY = 2  # policy steps (50 per second) → 25 published frames per second
MIN_FINAL_SUCCESS = 0.8  # a "trained" policy below this is not published as such
LITE_FACE_SCALE = 0.22  # robot-lite.glb: fraction of robot.glb's triangles, for the 16-arm view

SIMULATOR = {
    "name": "NVIDIA Isaac Sim (PhysX rigid-body and articulation physics on the GPU)",
    "role": "simulator the policy was trained and tested in — not a learned model",
    "revision": "6.2.0.0 (pip, pypi.nvidia.com)",
    "license": "NVIDIA Software License Agreement + Product Specific Terms for NVIDIA AI Products (code on GitHub: Apache-2.0)",
    "url": "https://docs.isaacsim.omniverse.nvidia.com/6.2.0/",
}
POLICY = {
    "name": "Lift-cube policy (MLP 35→256→128→64→8), trained for this demo",
    "role": "learned control policy: observations → joint position targets; trained with PPO (rsl_rl 6.1.0, BSD-3-Clause)",
    "revision": "trained locally, seed 1 — see docs/demos/robot-rl.md",
    "license": "CC0 1.0 (own weights; not published as a file)",
    "url": "https://github.com/leggedrobotics/rsl_rl",
}
MODELS = [POLICY, SIMULATOR]


def _run_dir(sample_id: str) -> Path:
    return RUNS / sample_id


def list_samples() -> list[Sample]:
    out = []
    for s in SAMPLES:
        run = _run_dir(s["id"])
        inputs = [run / "eval.npz", run / "stress.npz", run / "train-log.jsonl", run / "config.json", RAW / "fr3.urdf"]
        if THUMB_SOURCE.exists():
            inputs.append(THUMB_SOURCE)
        out.append(
            Sample(
                id=s["id"],
                title=s["title"],
                source={
                    "origin": "synthetic",
                    "description": "Simulated task authored for this demo (a cube and a table as primitives defined in pipelines/robot-rl); robot arm from the franka_description URDF.",
                    "license": "CC0 1.0 (task, recordings); robot meshes Apache-2.0",
                    "url": ROBOT["url"],
                    "author": "Franka Robotics GmbH (robot description)",
                    "licenseUrl": ROBOT["licenseUrl"],
                },
                inputs=inputs,
                config={"robotCommit": ROBOT["commit"], "stages": STAGES, "grid": GRID, "publishEvery": PUBLISH_EVERY},
                asset_license="CC0 1.0 for the recordings and numbers; robot.glb and robot-lite.glb are reduced copies of Franka Robotics' meshes under Apache-2.0 (see data.robot)",
            )
        )
    return out


def _worker(script: str, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / script), *args]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"robot-rl {script} failed ({r.returncode}):\n{(r.stdout + r.stderr)[-4000:]}")


def mlp_parameters(dims: list[int], extra: int = 0) -> int:
    return sum(a * b + b for a, b in zip(dims, dims[1:], strict=False)) + extra


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    run_dir = _run_dir(sample.id)
    ev = np.load(run_dir / "eval.npz")
    cfg = json.loads((run_dir / "config.json").read_text())
    log = [json.loads(line) for line in (run_dir / "train-log.jsonl").read_text().splitlines()]
    iterations = ev["iterations"].astype(int)
    success = ev["success"]  # [checkpoint, episode]
    n_eval = success.shape[1]
    rate = success.mean(axis=1)
    targets_all = ev["target"]
    if iterations[0] != 0 or iterations[-1] != log[-1]["iteration"]:
        raise RuntimeError(
            f"{sample.id}: evaluation covers iterations {iterations[0]}–{iterations[-1]}, training log ends at {log[-1]['iteration']}"
        )
    if rate[-1] < MIN_FINAL_SUCCESS:
        raise RuntimeError(
            f"{sample.id}: the final policy succeeds in only {int(success[-1].sum())}/{n_eval} test episodes — not published as a trained policy"
        )

    steps_per_iteration = int(cfg["stepsPerIteration"])
    stage_idx = recording.pick_stages(iterations, rate, STAGES)
    # the first test episodes in order — not hand-picked
    episodes = list(range(min(GRID, n_eval)))
    stress = np.load(run_dir / "stress.npz")

    # recording: [stage, episode, frame, channel] int16
    frames = np.unique(np.concatenate([np.arange(0, ev["q"].shape[1], PUBLISH_EVERY), [ev["q"].shape[1] - 1]]))
    q = ev["q"][stage_idx][:, frames][:, :, episodes]  # [stage, frame, episode, 9]
    cube = ev["cube"][stage_idx][:, frames][:, :, episodes].copy()  # x y z, w x y z
    for s in range(len(stage_idx)):
        cube[s, ..., 3:] = recording.continuous_quats(cube[s, ..., 3:])
    rec = recording.quantize(q, cube).transpose(0, 2, 1, 3)
    out.array(
        "recording",
        "recording.i16",
        rec,
        description="[stage, episode, frame, channel] int16; value × data.recording.scales[channel] = joint position (rad; fingers m), then cube x y z (m) and quaternion x y z w",
    )

    # one failure of the final policy, if any exists: from the 100 test episodes first, else from the stress test
    failure = None
    if not success[-1].all():
        e = int(np.nonzero(~success[-1])[0][0])
        failure = {
            "from": "test",
            "q": ev["q"][-1][:, e],
            "cube": ev["cube"][-1][:, e],
            "target": targets_all[e],
            "distance": ev["distance"][-1][:, e],
        }
    elif len(stress["fail_q"]):
        failure = {
            "from": "stress",
            "q": stress["fail_q"][0],
            "cube": stress["fail_cube"][0],
            "target": stress["fail_target"][0],
            "distance": stress["fail_distance"][0],
        }
    if failure is not None:
        f_cube = failure["cube"][frames].copy()
        f_cube[:, 3:] = recording.continuous_quats(f_cube[:, 3:])
        out.array(
            "failure",
            "failure.i16",
            recording.quantize(failure["q"][frames], f_cube),
            description="[frame, channel] int16, same channels and scales as recording.i16: one episode the final policy failed",
        )

    # robot meshes (reduced Apache-2.0 meshes) + licence
    for key, name, scale, text in (
        ("robot", "robot.glb", 1.0, "Robot arm meshes, one node per link, link frames (z up, metres), vertex colours"),
        (
            "robotLite",
            "robot-lite.glb",
            LITE_FACE_SCALE,
            "The same meshes with fewer triangles, for showing 16 arms at once",
        ),
    ):
        glb = run_dir.parent / name
        if not glb.exists():
            _worker("robot_assets.py", str(glb), str(scale))
        out.file(key, name, description=text).write_bytes(glb.read_bytes())
    src = RAW / "franka_description"
    out.file(
        "robotLicense",
        "robot-license.txt",
        description="Licence, NOTICE and change statement for robot.glb and robot-lite.glb",
    ).write_text(
        f"robot.glb, robot-lite.glb — {ROBOT['name']}\nSource: {ROBOT['url']} (commit {ROBOT['commit']})\n\n"
        "Changes made for this site: the visual meshes of the arm and hand were reduced in triangle count (two levels), their material colours "
        "were written as vertex colours, and all links were stored in one glTF binary file per level. Nothing else was altered.\n\n"
        f"----- NOTICE (upstream) -----\n{(src / 'NOTICE').read_text()}\n----- LICENSE (upstream) -----\n{(src / 'LICENSE').read_text()}"
    )

    # review renders (outputs/, not published)
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)
    chain = recording.web_chain(RAW / "fr3.urdf")
    targets = ev["target"]
    sheets, strips, labels = [], [], []
    for i in stage_idx:
        label = f"iteration {iterations[i]}: {int(success[i].sum())}/{n_eval} succeeded (all {n_eval} test episodes, end of episode)"
        sheets.append(visualize.stage_sheet(chain, ev["q"][i][[-1]], ev["cube"][i][[-1]], targets, success[i], label))
        strips.append(
            visualize.time_strip(
                chain,
                ev["q"][i][:, episodes[0]],
                ev["cube"][i][:, episodes[0]],
                targets[episodes[0]],
                bool(success[i][episodes[0]]),
            )
        )
        labels.append(
            f"iteration {iterations[i]} - test episode {episodes[0] + 1}, 0 s .. {task.EPISODE_SECONDS:.0f} s"
        )
    for i, sheet in zip(stage_idx, sheets, strict=True):
        sheet.save(OUT_DEBUG / f"{sample.id}-stage-{iterations[i]:04d}.png")
    visualize.stack(strips, labels).save(OUT_DEBUG / f"{sample.id}-stages-over-time.png")
    train_x = np.array([r["iteration"] for r in log if "trainNearTargetRate" in r])
    train_y = recording.smooth(np.array([r["trainNearTargetRate"] for r in log if "trainNearTargetRate" in r]), 9)
    visualize.curve_image(iterations, rate, stage_idx, train=(train_x, train_y)).save(
        OUT_DEBUG / f"{sample.id}-curve.png"
    )

    if THUMB_SOURCE.exists():
        thumb = Image.open(THUMB_SOURCE).convert("RGB").resize((320, 240), Image.LANCZOS)
    else:
        thumb = visualize.curve_image(iterations, rate, stage_idx, size=(320, 240))
    out.image("thumbnail", "thumb.webp", thumb, quality=80)

    final_dist = ev["distance"][:, -1] * 100  # [checkpoint, episode] cm
    total_steps = int(iterations[-1]) * steps_per_iteration
    hidden = cfg["ppo"]["actor"]["hidden_dims"]
    return Result(
        data_kind="model-output",
        inference_mode="precomputed",
        data={
            "version": 1,
            "robot": {k: ROBOT[k] for k in ("name", "url", "commit", "license", "licenseUrl", "notice")},
            "simulator": {
                "name": "NVIDIA Isaac Sim 6.2.0.0",
                "physics": "PhysX rigid-body and articulation simulation, TGS solver, GPU",
                "physicsHz": task.PHYSICS_HZ,
                "policyHz": round(1 / task.CONTROL_DT),
                "selfCollisions": bool(cfg.get("selfCollisions", False)),
            },
            "task": {
                "cubeSize": task.CUBE_SIZE,
                "successRadius": task.SUCCESS_RADIUS,
                "successHoldSeconds": task.SUCCESS_HOLD_SECONDS,
                "episodeSeconds": task.EPISODE_SECONDS,
                "table": task.TABLE,
                "cubeStart": task.CUBE_START,
                "targetRange": task.TARGET,
                "rewardWeights": task.REWARD_WEIGHTS,
                "penaltyCurriculum": task.PENALTY_CURRICULUM,
            },
            "kinematics": {"links": chain},
            "recording": {
                "fps": round(1 / (task.CONTROL_DT * PUBLISH_EVERY), 3),
                "frameCount": int(len(frames)),
                "channels": recording.CHANNELS,
                "scales": recording.CHANNEL_SCALES,
                "cubeChannel": len(recording.JOINT_CHANNELS),
                "jointChannels": recording.JOINT_CHANNELS,
            },
            "stages": [
                {
                    "iteration": int(iterations[i]),
                    "envSteps": int(iterations[i]) * steps_per_iteration,
                    "successes": int(success[i].sum()),
                    "episodes": int(n_eval),
                    "medianFinalDistanceCm": round(float(np.median(final_dist[i])), 2),
                    "shownSuccess": [bool(success[i][e]) for e in episodes],
                    "shownFinalDistanceCm": [round(float(final_dist[i][e]), 2) for e in episodes],
                }
                for i in stage_idx
            ],
            "episodes": [
                {
                    "evalIndex": int(e),
                    "cubeStart": [float(ev["start_xy"][e][0]), float(ev["start_xy"][e][1]), task.CUBE_SIZE / 2],
                    "target": [float(v) for v in targets[e]],
                }
                for e in episodes
            ],
            "grid": len(episodes),
            "failure": None
            if failure is None
            else {
                "from": failure["from"],
                "target": [float(v) for v in failure["target"]],
                "finalDistanceCm": round(float(failure["distance"][-1]) * 100, 2),
                "closestDistanceCm": round(float(failure["distance"].min()) * 100, 2),
            },
            "stress": {
                "episodes": int(len(stress["success"])),
                "successes": int(stress["success"].sum()),
                "medianFinalDistanceCm": round(float(np.median(stress["final_distance"])) * 100, 2),
            },
            "curve": {
                "iteration": [int(v) for v in iterations],
                "envSteps": [int(v) * steps_per_iteration for v in iterations],
                "successRate": [round(float(v), 4) for v in rate],
            },
            "training": {
                "algorithm": "PPO (Proximal Policy Optimization)",
                "library": "rsl_rl 6.1.0 (BSD-3-Clause)",
                "parallelEnvs": int(cfg["envs"]),
                "stepsPerIteration": steps_per_iteration,
                "iterations": int(iterations[-1]),
                "totalEnvSteps": total_steps,
                "simulatedHours": round(total_steps * task.CONTROL_DT / 3600, 1),
                "network": f"MLP {task.NUM_OBS}→{'→'.join(map(str, hidden))}→{task.NUM_ACTIONS}, ELU",
                "parameters": mlp_parameters([task.NUM_OBS, *hidden, task.NUM_ACTIONS], extra=task.NUM_ACTIONS),
                "observations": task.NUM_OBS,
                "actions": task.NUM_ACTIONS,
                "seed": int(cfg["seed"]),
                "hyperparameters": cfg["ppo"]["algorithm"] | {"num_steps_per_env": cfg["ppo"]["num_steps_per_env"]},
                "finalCheckpointSha256": hashlib.sha256((run_dir / "latest.pt").read_bytes()).hexdigest(),
            },
            "evaluation": {
                "episodes": int(n_eval),
                "successes": int(success[-1].sum()),
                "medianFinalDistanceCm": round(float(np.median(final_dist[-1])), 2),
                "protocol": "every saved policy, deterministic actions (no exploration noise), the same randomly drawn starts and targets (fixed seed)",
            },
        },
        notes={
            "world": "Right-handed, metres, z up. Origin at the robot base on the table top; x forward (away from the robot), y to the robot's left.",
            "recording": "recording.i16 is [stage, episode, frame, channel] int16, C order. Multiply by data.recording.scales[channel]: channels 0–6 arm joint angles (rad), 7–8 finger positions (m), 9–11 cube centre x y z (m), 12–15 cube orientation as a unit quaternion x y z w (three.js order). Frames are 1/fps apart, starting at the reset state.",
            "kinematics": "data.kinematics.links lists the drawn links, parents first. A link's frame = parent frame × (position, quaternion x y z w) × joint motion (revolute: rotation about `axis` by the channel value; prismatic: translation along `axis`). robot.glb / robot-lite.glb have one node per link, mesh in the link frame.",
            "stages": "data.stages[i] is a saved policy after `iteration` PPO updates; successes/episodes count all test episodes, shownSuccess the published ones (data.episodes order). The published episodes are the first of the test set in order.",
            "stress": "data.stress: the final policy alone on further random starts (other than the test episodes). data.failure / failure.i16: the first failed episode found — among the test episodes if any failed, otherwise in the stress test; null when none failed.",
            "success": "An episode succeeds when the cube centre stays within task.successRadius of the target for the whole last task.successHoldSeconds.",
            "curve": "data.curve.successRate is measured on the test episodes at every saved policy; the x axis is PPO updates (iterations) or environment steps (iterations × parallel environments × steps per update).",
            "timing": "training.simulatedHours is time inside the simulation (environment steps × 0.02 s), not time on a clock. Simulator runtime, simulation speed and simulator memory use are intentionally not published.",
        },
        license_notes=f"Robot meshes: {ROBOT['name']}, {ROBOT['url']} at commit {ROBOT['commit']}, {ROBOT['license']}. {ROBOT['notice']} "
        "The cube and table are primitives authored for this demo. No NVIDIA asset is used or shown. PPO implementation: rsl_rl (BSD-3-Clause); reward design after Isaac Lab's lift task (BSD-3-Clause), re-implemented.",
    )
