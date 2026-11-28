from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


# та же ревизия, на которой построена проверка коллизий в Dockerfile.
SIM_REF = "3473f086fd8a111592b4b9d822500c79f20c811a"
SIM_URL = f"https://raw.githubusercontent.com/Urika000/go1-simulator-public/{SIM_REF}"
MODEL_URL = f"{SIM_URL}/models/mujoco/unitree_go1"
MODEL_FILES = (
    "scene.xml", "go1.xml", "t2_collision_pairs.csv", "LICENSE",
    "assets/calf.stl", "assets/hip.stl", "assets/thigh.stl",
    "assets/thigh_mirror.stl", "assets/trunk.stl",
)


def prepare_model(model_dir):
    if model_dir is None:
        model_dir = Path.home() / ".cache" / "go1-t3" / SIM_REF
        for name in MODEL_FILES:
            path = model_dir / name
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(f"{MODEL_URL}/{name}", timeout=30) as response:
                    data = response.read()
                temp = path.with_suffix(path.suffix + ".part")
                temp.write_bytes(data)
                temp.replace(path)

    model_dir = model_dir.resolve()
    fingerprints = {
        name: sha256((model_dir / name).read_bytes()).hexdigest()
        for name in MODEL_FILES
    }
    return model_dir, fingerprints
