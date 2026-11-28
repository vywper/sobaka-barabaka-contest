import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

import mujoco
import numpy as np
from stable_baselines3 import PPO
import torch

from .assets import prepare_model
from .env import Go1Env


def rollout(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    frames = [(float(env.data.time), env.data.qpos.copy())]
    while True:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        frames.append((float(env.data.time), env.data.qpos.copy()))
        if terminated or truncated:
            return frames, info


def follow_robot(camera, model):
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body("trunk").id
    camera.distance = 1.55
    camera.azimuth = 110
    camera.elevation = -22


def set_frame(model, data, frame):
    data.time, pose = frame
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)


def show(model, frames):
    from mujoco import viewer

    data = mujoco.MjData(model)
    set_frame(model, data, frames[0])
    times = np.array([frame[0] for frame in frames])
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            follow_robot(window.cam, model)
        start = time.perf_counter()
        previous = None
        while window.is_running():
            # Две секунды на финальном кадре, затем повтор с начала.
            elapsed = (time.perf_counter() - start) % (times[-1] + 2.0)
            index = int(np.searchsorted(times, elapsed, side="right")) - 1
            if index != previous:
                with window.lock():
                    set_frame(model, data, frames[index])
                previous = index
            window.sync()
            time.sleep(0.008)


def save_video(model, frames, destination, fps):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for --video")
    width, height = 960, 540
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    follow_robot(camera, model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with subprocess.Popen([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
        ], stdin=subprocess.PIPE) as encoder:
            for frame in frames:
                set_frame(model, data, frame)
                renderer.update_scene(data, camera=camera)
                encoder.stdin.write(renderer.render().tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg could not write the replay")


def main():
    parser = argparse.ArgumentParser(description="Replay a Go1 PPO evaluation episode")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Evaluation seed from summary.json")
    parser.add_argument("--model-dir", type=Path, help="Directory for the original model files")
    parser.add_argument("--video", type=Path, help="Export an MP4 instead of opening the viewer")
    args = parser.parse_args()
    if args.video and args.video.exists():
        parser.error("The video path already exists")

    config = json.loads((args.run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    episodes = summary["episodes"]
    episode = (next((row for row in episodes if row["seed"] == args.seed), None)
               if args.seed is not None else next((row for row in episodes if row["success"]), episodes[0]))
    if episode is None:
        parser.error("Seed is absent from summary.json")
    seed = episode["seed"]

    model_dir = args.model_dir
    if model_dir is None and config["model_source"] != "pinned simulator revision":
        model_dir = Path(config["model_source"])
    model_dir, hashes = prepare_model(model_dir)
    if hashes != config["model_sha256"]:
        raise ValueError("Go1 model files differ from the original run")
    torch.set_num_threads(config["torch_threads"])
    policy = PPO.load(args.run_dir / summary["selected_checkpoint"], device="cpu")
    env = Go1Env(model_dir, config, evaluation=True, timeout_s=config["final_motion_s"])
    frames, info = rollout(env, policy, seed)
    print(f"Seed {seed}: forward {info['distance_m']:.3f} m in {info['motion_s']:.2f} s, "
          f"fall={info['fallen']}, success={info['success']}", flush=True)

    if args.video:
        save_video(env.model, frames, args.video, config["policy_hz"])
        print(f"Video saved to {args.video}", flush=True)
    else:
        show(env.model, frames)
    env.close()


if __name__ == "__main__":
    main()
