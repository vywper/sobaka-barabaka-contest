import argparse
import csv
from hashlib import sha256
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecCheckNan
import torch

from participant.t2_safety import MAX_STEP, valid_pose
from .assets import SIM_REF, prepare_model
from .env import ANGLE_LIMIT, FallMonitor, GOAL_M, Go1Env, JUDGE_TIMEOUT_S, WARMUP_S
from .report import plot_learning


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METRICS = ("distance_m", "lateral_m", "speed_mps", "motion_s", "fallen", "success",
           "safety_rejections", "commands")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def state_hash(policy):
    digest = sha256()
    for name, tensor in policy.state_dict().items():
        if not torch.isfinite(tensor).all().item():
            raise FloatingPointError(f"Non-finite parameters: {name}")
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, env, n_episodes, seed):
    rows = []
    for episode_seed in range(seed, seed + n_episodes):
        obs, _ = env.reset(seed=episode_seed)
        reward_sum = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            reward_sum += reward
            if terminated or truncated:
                break
        rows.append({"seed": episode_seed, "reward": reward_sum, **info})
    return rows


class ExperimentLog(BaseCallback):
    def __init__(self, directory, validation_env, config, train_csv, eval_csv):
        super().__init__()
        self.directory = directory
        self.validation_env = validation_env
        self.config = config
        self.train_csv = csv.DictWriter(train_csv, ("step", "reward", "length", *METRICS))
        self.eval_csv = csv.DictWriter(eval_csv, ("step", "split", "seed", "reward", *METRICS))
        self.train_csv.writeheader()
        self.eval_csv.writeheader()
        self.train_stream, self.eval_stream = train_csv, eval_csv
        self.last_validation = None
        self.best_score = None

    def _on_step(self):
        for info in self.locals["infos"]:
            episode = info.get("episode")
            if episode is not None:
                self.train_csv.writerow({
                    "step": self.num_timesteps, "reward": episode["r"], "length": episode["l"],
                    **{name: info[name] for name in METRICS},
                })
        return True

    def _on_rollout_start(self):
        self.train_stream.flush()
        interval = self.config["validate_every_steps"]
        if self.last_validation is None or self.num_timesteps - self.last_validation >= interval:
            self.validate()

    def validate(self):
        step = self.model.num_timesteps
        if step == self.last_validation:
            return
        rows = evaluate(self.model, self.validation_env, self.config["validation_episodes"],
                        self.config["seed"] + 10000)
        self.save_eval(rows, step, "validation")
        self.last_validation = step
        score = (
            sum(row["success"] for row in rows), -sum(row["fallen"] for row in rows),
            statistics.mean(row["distance_m"] for row in rows),
            -statistics.mean(abs(row["lateral_m"]) for row in rows),
        )
        if step > 0 and (self.best_score is None or score > self.best_score):
            self.best_score = score
            self.model.save(self.directory / "best.zip")
            save_json(self.directory / "selection.json", {"step": step, "validation_score": score})
        print(f"Validation at {step}: {score[0]}/{len(rows)} successes, "
              f"{-score[1]} falls, mean forward distance {score[2]:.3f} m", flush=True)

    def save_eval(self, rows, step, split):
        self.eval_csv.writerows({"step": step, "split": split, **row} for row in rows)
        self.eval_stream.flush()


def smoke_checks(env, seed):
    check_env(env, warn=True)
    monitor = FallMonitor(env.physics_dt)
    # порог строгий: ровно 0,5 с ещё не падение. разные нарушения не складываются.
    assert not any(monitor.update(0.15, 0, 0) for _ in range(monitor.limit))
    assert not monitor.update(0.2, ANGLE_LIMIT + 0.1, 0)
    assert not any(monitor.update(0.15, 0, 0) for _ in range(monitor.limit))
    assert monitor.update(0.15, 0, 0)
    obs, _ = env.reset(seed=seed)
    assert np.array_equal(obs, env.reset(seed=seed)[0])
    for action in (np.ones(12), -np.ones(12), np.zeros(12)):
        initial_target = env.target
        env.step(action)
        assert valid_pose(env.target)
        assert np.max(np.abs(np.asarray(initial_target) - env.target)) <= MAX_STEP
    try:
        env.step(np.full(12, np.nan))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN action was accepted")
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Train a Go1 locomotion policy with PPO")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--model-dir", type=Path, help="Existing simulator model directory")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.smoke:
        config.update(workers=2, total_steps=512, train_motion_s=1.0,
                      validate_every_steps=256, validation_motion_s=2.5, validation_episodes=2)
        config["ppo"].update(n_steps=64, batch_size=64, n_epochs=2)
    if args.workers is not None:
        config["workers"] = args.workers
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    n_envs = config["workers"]
    rollout = n_envs * config["ppo"]["n_steps"]
    batch_size = config["ppo"]["batch_size"]
    if n_envs < 1 or batch_size < 2 or rollout < batch_size or rollout % batch_size:
        parser.error("workers * n_steps must be a positive multiple of batch_size")
    if config["total_steps"] < 1:
        parser.error("total_steps must be positive")
    if not 0.1 <= config["evaluation_speed_mps"] <= 0.6:
        parser.error("evaluation_speed_mps must be within the T3 range [0.1, 0.6]")

    torch.set_num_threads(config["torch_threads"])
    model_dir, model_hashes = prepare_model(args.model_dir)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    final_timeout = config["validation_motion_s"] if args.smoke else JUDGE_TIMEOUT_S
    final_episodes = 2 if args.smoke else 10
    sources = (*HERE.glob("*.py"), HERE / "requirements.txt",
               ROOT / "participant/t2_safety.py", ROOT / "participant/t2_collision.py")
    save_json(output / "config.resolved.json", {
        **config, "algorithm": "PPO", "smoke": args.smoke, "device": args.device,
        "cuda": torch.version.cuda, "python": platform.python_version(), "platform": platform.platform(),
        "final_episodes": final_episodes, "final_motion_s": final_timeout,
        "warmup_s": WARMUP_S, "goal_m": GOAL_M, "sim_reference": SIM_REF,
        "model_source": "pinned simulator revision" if args.model_dir is None else str(model_dir),
        "model_sha256": model_hashes,
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources},
        "dependencies": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
    })

    validation_env = Go1Env(model_dir, config, evaluation=True,
                            timeout_s=config["validation_motion_s"])
    if args.smoke:
        smoke_checks(Go1Env(model_dir, config), config["seed"])
    vec = make_vec_env(
        Go1Env, n_envs=n_envs, seed=config["seed"],
        env_kwargs={"model_dir": model_dir, "config": config},
        vec_env_cls=SubprocVecEnv if n_envs > 1 else DummyVecEnv,
        vec_env_kwargs={"start_method": "spawn"} if n_envs > 1 else None,
    )
    logger = configure(str(output), ["stdout", "csv"])
    try:
        model = PPO(
            "MlpPolicy", VecCheckNan(vec, raise_exception=True), seed=config["seed"], device=args.device,
            policy_kwargs={
                "net_arch": {"pi": config["network"]["layers"], "vf": config["network"]["layers"]},
                "activation_fn": torch.nn.Tanh, "log_std_init": config["network"]["log_std_init"],
            },
            **config["ppo"],
        )
        model.set_logger(logger)
        initial_hash = state_hash(model.policy)
        initial_action_weights = model.policy.action_net.weight.detach().clone()
        with ((output / "episodes.csv").open("w", newline="", encoding="utf-8") as train_csv,
              (output / "evaluation.csv").open("w", newline="", encoding="utf-8") as eval_csv):
            experiment = ExperimentLog(output, validation_env, config, train_csv, eval_csv)
            model.learn(config["total_steps"], callback=experiment)
            # SB3 ведёт progress.csv перед очередным обновлением; дописываем последний апдейт.
            if model.logger.name_to_value:
                model.logger.record("time/total_timesteps", model.num_timesteps)
                model.logger.dump(model.num_timesteps)
            model.save(output / "final.zip")
            final_hash = state_hash(model.policy)
            experiment.validate()

            if args.smoke:
                restored = PPO.load(output / "final.zip", device=args.device)
                obs, _ = validation_env.reset(seed=config["seed"] + 20000)
                assert model.num_timesteps == math.ceil(config["total_steps"] / rollout) * rollout
                assert initial_hash != final_hash == state_hash(restored.policy)
                assert not torch.equal(initial_action_weights, model.policy.action_net.weight)
                assert np.array_equal(model.predict(obs, deterministic=True)[0],
                                      restored.predict(obs, deterministic=True)[0])

            chosen_step = json.loads((output / "selection.json").read_text(encoding="utf-8"))["step"]
            best = PPO.load(output / "best.zip", device=args.device)
            final_env = Go1Env(model_dir, config, evaluation=True, timeout_s=final_timeout)
            rows = evaluate(best, final_env, final_episodes, config["seed"] + 20000)
            experiment.save_eval(rows, chosen_step, "final")
            final_env.close()
        save_json(output / "summary.json", {
            "total_steps": model.num_timesteps, "ppo_epochs": model._n_updates, "smoke": args.smoke,
            "initial_weights_sha256": initial_hash, "final_weights_sha256": final_hash,
            "selected_checkpoint": "best.zip", "selected_step": chosen_step,
            "successful_episodes": sum(row["success"] for row in rows), "episodes": rows,
        })
        plot_learning(output, smoke=args.smoke)
        print(f"Results saved in {output}", flush=True)
    finally:
        vec.close()
        validation_env.close()
        logger.close()


if __name__ == "__main__":
    main()
