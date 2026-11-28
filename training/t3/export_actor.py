"""Экспортируем только веса actor из выбранного PPO-чекпойнта."""
import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .assets import prepare_model
from participant.t2_collision import Go1Collision
from participant.t3_policy import Actor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "config.resolved.json").read_text())
    summary = json.loads((args.run / "summary.json").read_text())
    model = PPO.load(args.run / summary["selected_checkpoint"], device="cpu")
    actor = model.policy
    layers = [actor.mlp_extractor.policy_net[0], actor.mlp_extractor.policy_net[2], actor.action_net]
    directory, hashes = prepare_model(None)
    if hashes != config["model_sha256"]:
        raise ValueError("Go1 model differs from the training run")
    weights = {"home": Go1Collision(directory).home, "scale": np.tile(config["action_scale_rad"], 4),
               "control": [config["kp"], config["kd"], config["policy_hz"]]}
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = layer.weight.detach().numpy()
        weights[f"b{i}"] = layer.bias.detach().numpy()
    np.savez(Path(__file__).resolve().parents[2] / "participant/t3_actor.npz", **weights)
    runtime = Actor()
    for obs in np.random.default_rng(31).normal(size=(256, 45)).astype(np.float32):
        np.testing.assert_allclose(runtime.predict(obs), model.predict(obs, deterministic=True)[0],
                                   rtol=0, atol=2e-6)


if __name__ == "__main__":
    main()
